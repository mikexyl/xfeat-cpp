#!/usr/bin/env python3
"""Export the CaseVPR CaseNet encoder (hvpr_casevpr_322) to two ONNX models.

CaseNet (thirdparty/CaseVPR, src/casevpr/models/casenet.py) runs in two stages:

1. Per image: DINOv2 ViT-B/14 with CricaVPR adapters, then L2-normalized patch
   tokens are GeM-pooled over 13 fixed regions (a 2x2 and a 3x3 grid) and
   stacked with the class token. Every image becomes 14 tokens of 768-D.
2. Per sequence: a 2-layer cross-frame transformer encoder. CaseVPR's default
   ``bs_d_c`` mode feeds the [frames, 14, 768] tensor to a sequence-first
   nn.TransformerEncoder, so attention runs across the frames of the window,
   separately for each of the 14 token positions. The frame descriptors are the
   flattened, L2-normalized 14 x 768 tokens; the sequence descriptor is the
   L2-normalized mean of the unnormalized frame descriptors.

The two stages are exported separately so a streaming C++ client encodes each
image once and only reruns the small cross-frame encoder per window (the
official Python front-end reruns the backbone on all five images for every
new frame). Both models take a dynamic frame count N (1 <= N <= seq length):

- <prefix>_backbone.onnx: images [N, 3, H, W] -> tokens [N, 14, 768]
- <prefix>_encoder.onnx:  tokens [N, 14, 768] -> frame_descriptors [N, 10752],
                                                  sequence_descriptor [1, 10752]

N = 1 reproduces CaseVPR's single-image mode, which the official pipeline uses
for the first seq_length - 1 frames of a traversal.

The script checks that the two wrappers reproduce HVPR_CaseNet.forward on real
or random input before exporting. --reference-dir additionally writes official
PyTorch outputs for a list of images, for test_tensorrt_features.

Run in the pixi casevpr environment:

    pixi run -e casevpr python python/export_casevpr_to_onnx.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOKENS_PER_FRAME = 14
TOKEN_DIM = 768
PATCH_SIZE = 14


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=Path("onnx_model/casevpr_322.pth"))
    parser.add_argument("--casevpr-root", type=Path, default=Path("thirdparty/CaseVPR"))
    parser.add_argument("--output-prefix", type=Path, default=Path("onnx_model/casevpr_322"))
    parser.add_argument("--image-size", type=positive_int, default=322)
    parser.add_argument("--seq-length", type=positive_int, default=5)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--check-images",
        type=Path,
        nargs="*",
        default=[],
        help="Images (seq-length of them) for the wrapper check; random input when omitted",
    )
    parser.add_argument(
        "--reference-images",
        type=Path,
        nargs="*",
        default=[],
        help="seq-length images whose official PyTorch outputs are written to --reference-dir",
    )
    parser.add_argument("--reference-dir", type=Path, help="Directory for images.txt and reference.bin")
    args = parser.parse_args()
    if args.image_size % PATCH_SIZE != 0:
        parser.error("--image-size must be a multiple of the 14-pixel DINOv2 patch size")
    if args.opset < 17:
        parser.error("--opset must be 17 or newer (LayerNormalization)")
    for option, images in (("--check-images", args.check_images), ("--reference-images", args.reference_images)):
        if images and len(images) != args.seq_length:
            parser.error(f"{option} needs exactly --seq-length ({args.seq_length}) images")
    if bool(args.reference_images) != bool(args.reference_dir):
        parser.error("--reference-images and --reference-dir must be given together")
    return args


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_casevpr(casevpr_root: Path):
    if not (casevpr_root / "src" / "casevpr" / "models" / "casenet.py").is_file():
        raise SystemExit(
            f"CaseVPR sources not found at {casevpr_root}; run git submodule update --init thirdparty/CaseVPR"
        )
    for path in (casevpr_root / "src", casevpr_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    from casevpr.frontend import input_transform
    from casevpr.models.hvpr_encoders import HVPR_CaseNet

    return HVPR_CaseNet, input_transform


def load_model(torch, HVPR_CaseNet, checkpoint: Path, seq_length: int, device):
    model = HVPR_CaseNet(seq_len=seq_length, encoder_type="bs_d_c")
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)
    if model.pool.encode_type != "bs_d_c" or model.pool.encoder.layers[0].self_attn.batch_first:
        raise RuntimeError("Only CaseVPR's default sequence-first bs_d_c encoder is supported")
    return model.eval().to(device)


def freeze_position_embedding(torch, model, image_size: int, device) -> None:
    """Replace DINOv2's bicubic position-embedding interpolation by its value at image_size.

    The interpolation only depends on the input size, so baking it in keeps PyTorch's
    bicubic kernel instead of relying on an exported Resize node.
    """
    encoder = model.encoder
    patches = (image_size // PATCH_SIZE) ** 2
    dummy = torch.zeros((1, patches + 1, TOKEN_DIM), device=device)
    with torch.no_grad():
        position = encoder.interpolate_pos_encoding(dummy, image_size, image_size).detach().clone()
    encoder.register_buffer("frozen_pos_embed", position, persistent=False)
    encoder.interpolate_pos_encoding = lambda x, w, h: encoder.frozen_pos_embed


def make_wrappers(torch, model, image_size: int):
    nn = torch.nn
    side = image_size // PATCH_SIZE
    functional = torch.nn.functional
    casenet = model.pool

    class CaseVprBackbone(nn.Module):
        """Per-image stage of CaseNet.forward: images -> 14 pooled tokens per image."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder = model.encoder
            # casenet.aggregation is Sequential(L2Norm(dim=1), GeM, Flatten).
            self.gem = casenet.aggregation[1]

        def aggregate(self, region):
            # GeM with a mean over the region instead of avg_pool2d(kernel=region size):
            # the same value, but a kernel size taken from the input shape is not
            # exportable with a dynamic frame count.
            region = functional.normalize(region, p=2, dim=1)
            pooled = region.clamp(min=self.gem.eps).pow(self.gem.p).mean(dim=(-2, -1)).pow(1.0 / self.gem.p)
            return pooled

        def forward(self, images):
            features = self.encoder(images, is_training=True)
            # Python ints keep every dimension except the frame count static in ONNX.
            x0 = features["x_norm_clstoken"]
            x_p = features["x_norm_patchtokens"].reshape(-1, side, side, TOKEN_DIM).permute(0, 3, 1, 2)
            agg = self.aggregate
            # Same regions, in the same order, as CaseNet.forward.
            regions = [
                agg(x_p[:, :, 0:8, 0:8]),
                agg(x_p[:, :, 0:8, 8:]),
                agg(x_p[:, :, 8:, 0:8]),
                agg(x_p[:, :, 8:, 8:]),
                agg(x_p[:, :, 0:5, 0:5]),
                agg(x_p[:, :, 0:5, 5:11]),
                agg(x_p[:, :, 0:5, 11:]),
                agg(x_p[:, :, 5:11, 0:5]),
                agg(x_p[:, :, 5:11, 5:11]),
                agg(x_p[:, :, 5:11, 11:]),
                agg(x_p[:, :, 11:, 0:5]),
                agg(x_p[:, :, 11:, 5:11]),
                agg(x_p[:, :, 11:, 11:]),
            ]
            return torch.cat([x0.unsqueeze(1)] + [region.unsqueeze(1) for region in regions], dim=1)

    class CaseVprEncoder(nn.Module):
        """Cross-frame stage of CaseNet.forward (bs_d_c): [N, 14, 768] tokens -> descriptors."""

        def __init__(self) -> None:
            super().__init__()
            self.layers = casenet.encoder.layers
            if casenet.encoder.norm is not None:
                raise RuntimeError("CaseNet's transformer encoder is not expected to have a final norm")
            for layer in self.layers:
                if layer.norm_first or layer.activation_relu_or_gelu != 2:
                    raise RuntimeError("Expected post-norm GELU transformer encoder layers")

        @staticmethod
        def attention(layer, x):
            """nn.MultiheadAttention (self-attention, no masks, eval) on batch-first input.

            Re-implemented because the exported nn.MultiheadAttention bakes the
            sequence length (the frame count) into a Reshape.
            """
            attn = layer.self_attn
            heads = attn.num_heads
            head_dim = TOKEN_DIM // heads
            q, k, v = functional.linear(x, attn.in_proj_weight, attn.in_proj_bias).split(TOKEN_DIM, dim=-1)
            q, k, v = (t.reshape(TOKENS_PER_FRAME, -1, heads, head_dim).transpose(1, 2) for t in (q, k, v))
            weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (head_dim**-0.5), dim=-1)
            out = torch.matmul(weights, v).transpose(1, 2).reshape(TOKENS_PER_FRAME, -1, TOKEN_DIM)
            return attn.out_proj(out)

        def forward(self, tokens):
            # CaseNet's nn.TransformerEncoder is sequence-first, so for [N, 14, 768] the
            # frames are the attended sequence and the 14 token positions the batch.
            # Work batch-first on [14, N, 768] so only the frame count is dynamic.
            x = tokens.transpose(0, 1)
            for layer in self.layers:
                x = layer.norm1(x + self.attention(layer, x))
                x = layer.norm2(x + layer.linear2(functional.gelu(layer.linear1(x))))
            frames = x.transpose(0, 1).reshape(-1, TOKENS_PER_FRAME * TOKEN_DIM)
            frame_descriptors = functional.normalize(frames, p=2, dim=-1)
            sequence_descriptor = functional.normalize(frames.mean(dim=0, keepdim=True), p=2, dim=-1)
            return frame_descriptors, sequence_descriptor

    return CaseVprBackbone().eval(), CaseVprEncoder().eval()


def official_transform(input_transform, image_size: int, device):
    """CaseVPR's hvpr_casevpr_322 input transform (antialiased bilinear resize, ImageNet normalization)."""
    return input_transform((image_size, image_size), device)


def load_images(paths: list[Path]):
    import cv2

    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"Failed to read image: {path}")
        # LoopDetector.__callback converts OpenCV's BGR to RGB before encoding.
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return images


def official_outputs(torch, model, batch):
    """HVPR_CaseNet in sequence mode and, per image, in single-image mode."""
    with torch.no_grad():
        frame_descriptors, sequence_descriptor = model(batch)
        singles = torch.cat([model(batch[i : i + 1], single_img=True)[0] for i in range(batch.shape[0])], dim=0)
    return frame_descriptors, sequence_descriptor, singles


def check_wrappers(torch, model, backbone, encoder, batch) -> None:
    frame_reference, sequence_reference, single_reference = official_outputs(torch, model, batch)
    with torch.no_grad():
        tokens = backbone(batch)
        frame_descriptors, sequence_descriptor = encoder(tokens)
        single = torch.cat([encoder(tokens[i : i + 1])[0] for i in range(tokens.shape[0])], dim=0)
    errors = {
        "frame descriptors": (frame_descriptors - frame_reference).abs().max().item(),
        "sequence descriptor": (sequence_descriptor - sequence_reference.reshape(1, -1)).abs().max().item(),
        "single-image descriptors": (single - single_reference).abs().max().item(),
    }
    for label, error in errors.items():
        print(f"  wrapper vs HVPR_CaseNet, {label}: max |diff| {error:.3e}")
        if error > 1e-5:
            raise RuntimeError(f"Export wrappers do not reproduce HVPR_CaseNet ({label})")


def write_reference(torch, model, batch, image_paths: list[Path], directory: Path) -> None:
    import numpy as np

    frame_descriptors, sequence_descriptor, singles = official_outputs(torch, model, batch)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "images.txt").write_text(
        "".join(f"{project_path(path).resolve()}\n" for path in image_paths), encoding="utf-8"
    )
    values = [frame_descriptors, sequence_descriptor.reshape(1, -1), singles]
    np.concatenate([value.float().cpu().numpy() for value in values], axis=0).astype("<f4").tofile(
        directory / "reference.bin"
    )
    print(
        f"Wrote official outputs to {directory}: {len(image_paths)} frame descriptors, "
        f"1 sequence descriptor, {len(image_paths)} single-image descriptors (float32, row-major)"
    )


def finalize(onnx, path: Path, output_shapes: dict[str, list[str | int]], metadata: dict[str, str]) -> None:
    """Declare the known output shapes and store provenance metadata.

    The TorchScript exporter leaves the static trailing dimensions symbolic once the
    frame count is dynamic; TensorRT infers them anyway, this keeps the ONNX readable.
    """
    model = onnx.load(str(path))
    for output in model.graph.output:
        dims = output.type.tensor_type.shape.dim
        expected = output_shapes[output.name]
        if len(dims) != len(expected):
            raise RuntimeError(f"{path.name}: output {output.name} has rank {len(dims)}, expected {len(expected)}")
        for dim, value in zip(dims, expected):
            if isinstance(value, str):
                dim.dim_param = value
            else:
                dim.dim_value = value
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, str(path))
    onnx.checker.check_model(str(path))


def describe(onnx, path: Path) -> None:
    graph = onnx.load(str(path), load_external_data=False).graph

    def shape(value_info) -> list[str | int]:
        return [dim.dim_param or dim.dim_value for dim in value_info.type.tensor_type.shape.dim]

    for value in graph.input:
        print(f"  input  {value.name} {shape(value)}")
    for value in graph.output:
        print(f"  output {value.name} {shape(value)}")


def main() -> None:
    args = parse_args()
    checkpoint = project_path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(f"CaseVPR checkpoint not found: {checkpoint}")

    import onnx
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested, but CUDA is unavailable")
    device = torch.device(args.device)
    # The fused nn.TransformerEncoderLayer fast path is not exportable.
    torch.backends.mha.set_fastpath_enabled(False)

    HVPR_CaseNet, input_transform = import_casevpr(project_path(args.casevpr_root).resolve())
    model = load_model(torch, HVPR_CaseNet, checkpoint, args.seq_length, device)
    freeze_position_embedding(torch, model, args.image_size, device)
    backbone, encoder = make_wrappers(torch, model, args.image_size)
    transform = official_transform(input_transform, args.image_size, device)

    if args.check_images:
        batch = transform(load_images([project_path(path) for path in args.check_images]))
        print(f"Checking wrappers on {len(args.check_images)} images")
    else:
        generator = torch.Generator().manual_seed(0)
        batch = torch.randn((args.seq_length, 3, args.image_size, args.image_size), generator=generator).to(device)
        print("Checking wrappers on random input")
    check_wrappers(torch, model, backbone, encoder, batch)

    if args.reference_images:
        reference_batch = transform(load_images([project_path(path) for path in args.reference_images]))
        write_reference(torch, model, reference_batch, args.reference_images, project_path(args.reference_dir))

    prefix = project_path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    backbone_path = prefix.with_name(prefix.name + "_backbone.onnx")
    encoder_path = prefix.with_name(prefix.name + "_encoder.onnx")
    with torch.no_grad():
        example_tokens = backbone(batch)
    torch.onnx.export(
        backbone,
        batch,
        str(backbone_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["tokens"],
        dynamic_axes={"images": {0: "frames"}, "tokens": {0: "frames"}},
        dynamo=False,
    )
    torch.onnx.export(
        encoder,
        example_tokens,
        str(encoder_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["tokens"],
        output_names=["frame_descriptors", "sequence_descriptor"],
        dynamic_axes={"tokens": {0: "frames"}, "frame_descriptors": {0: "frames"}},
        dynamo=False,
    )

    common = {
        "model": "CaseVPR CaseNet (hvpr_casevpr_322): DINOv2 ViT-B/14 + CricaVPR adapters, cross-frame encoder",
        "source": "https://github.com/phatli/CaseVPR (aaf7dc2)",
        "checkpoint_sha256": sha256(checkpoint),
        "seq_length": str(args.seq_length),
        "image_size": f"{args.image_size}x{args.image_size}",
    }
    descriptor_dim = TOKENS_PER_FRAME * TOKEN_DIM
    finalize(
        onnx,
        backbone_path,
        {"tokens": ["frames", TOKENS_PER_FRAME, TOKEN_DIM]},
        common
        | {
            "stage": "backbone",
            "preprocessing": (
                "RGB; antialiased bilinear resize to the input size (torch interpolate, align_corners=False) "
                "on 0-255 values; /255; ImageNet mean/std"
            ),
        },
    )
    finalize(
        onnx,
        encoder_path,
        {"frame_descriptors": ["frames", descriptor_dim], "sequence_descriptor": [1, descriptor_dim]},
        common | {"stage": "encoder"},
    )
    for path in (backbone_path, encoder_path):
        print(f"Saved {path} ({path.stat().st_size / (1024 * 1024):.1f} MiB)")
        describe(onnx, path)


if __name__ == "__main__":
    main()
