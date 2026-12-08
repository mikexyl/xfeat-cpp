#!/usr/bin/env python3
"""Export an official DINOv2 SALAD checkpoint to fixed-shape ONNX."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path


OFFICIAL_REPOSITORY = "https://github.com/serizba/salad"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("onnx_model/dino_salad_512_32_544d.onnx"),
    )
    parser.add_argument("--height", type=positive_int, default=322)
    parser.add_argument("--width", type=positive_int, default=322)
    parser.add_argument("--num-clusters", type=positive_int, default=16)
    parser.add_argument("--cluster-dim", type=positive_int, default=32)
    parser.add_argument("--token-dim", type=positive_int, default=32)
    parser.add_argument("--sinkhorn-iterations", type=positive_int, default=3)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-hub-dir", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_model(
    torch_module,
    *,
    height: int,
    width: int,
    num_clusters: int,
    cluster_dim: int,
    token_dim: int,
    sinkhorn_iterations: int,
):
    nn = torch_module.nn
    functional = torch_module.nn.functional

    if height % 14 != 0 or width % 14 != 0:
        raise ValueError("SALAD input height and width must be divisible by DINOv2's 14-pixel patch size")

    class DINOv2Backbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch_module.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vitb14",
                pretrained=False,
                trust_repo=True,
                skip_validation=True,
            )

        def forward(self, image):
            tokens = self.model.prepare_tokens_with_masks(image)
            for block in self.model.blocks:
                tokens = block(tokens)
            tokens = self.model.norm(tokens)
            global_token = tokens[:, 0]
            local_features = tokens[:, 1:].reshape(
                image.shape[0], height // 14, width // 14, 768
            )
            return local_features.permute(0, 3, 1, 2), global_token

    class SALADAggregator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token_features = nn.Sequential(
                nn.Linear(768, 512),
                nn.ReLU(),
                nn.Linear(512, token_dim),
            )
            self.cluster_features = nn.Sequential(
                nn.Conv2d(768, 512, 1),
                nn.Dropout(0.3),
                nn.ReLU(),
                nn.Conv2d(512, cluster_dim, 1),
            )
            self.score = nn.Sequential(
                nn.Conv2d(768, 512, 1),
                nn.Dropout(0.3),
                nn.ReLU(),
                nn.Conv2d(512, num_clusters, 1),
            )
            self.dust_bin = nn.Parameter(torch_module.tensor(1.0))

        def matching_probabilities(self, scores):
            batch_size, cluster_count, feature_count = scores.shape
            dustbin = self.dust_bin.expand(batch_size, 1, feature_count)
            transport = torch_module.cat((scores, dustbin), dim=1)
            normalization = -math.log(feature_count + cluster_count)
            source_regular = torch_module.full_like(scores[:, :, 0], normalization)
            source_dustbin = torch_module.full_like(
                scores[:, :1, 0], normalization + math.log(feature_count - cluster_count)
            )
            log_source = torch_module.cat((source_regular, source_dustbin), dim=1)
            log_target = torch_module.full_like(scores[:, 0, :], normalization)

            dual_source = torch_module.zeros_like(log_source)
            dual_target = torch_module.zeros_like(log_target)
            for _ in range(sinkhorn_iterations):
                dual_source = log_source - torch_module.logsumexp(
                    transport + dual_target.unsqueeze(1), dim=2
                )
                dual_target = log_target - torch_module.logsumexp(
                    transport + dual_source.unsqueeze(2), dim=1
                )
            return torch_module.exp(
                transport + dual_source.unsqueeze(2) + dual_target.unsqueeze(1) - normalization
            )[:, :-1, :]

        def forward(self, inputs):
            local_features, global_token = inputs
            clusters = self.cluster_features(local_features).flatten(2)
            probabilities = self.matching_probabilities(self.score(local_features).flatten(2))
            aggregated = (clusters.unsqueeze(2) * probabilities.unsqueeze(1)).sum(dim=-1)
            descriptor = torch_module.cat(
                (
                    functional.normalize(self.token_features(global_token), p=2, dim=-1),
                    functional.normalize(aggregated, p=2, dim=1).flatten(1),
                ),
                dim=-1,
            )
            return functional.normalize(descriptor, p=2, dim=-1)

    class SALADModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = DINOv2Backbone()
            self.aggregator = SALADAggregator()

        def forward(self, image):
            return self.aggregator(self.backbone(image))

    return SALADModel()


def inspect_onnx(onnx_module, path: Path, height: int, width: int, descriptor_dim: int) -> None:
    model = onnx_module.load(str(path))
    onnx_module.checker.check_model(model)
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise RuntimeError("SALAD ONNX graph must contain one input and one output")

    def dimensions(value_info) -> list[int]:
        return [dimension.dim_value for dimension in value_info.type.tensor_type.shape.dim]

    input_shape = dimensions(graph.input[0])
    output_shape = dimensions(graph.output[0])
    if graph.input[0].name != "image" or input_shape != [1, 3, height, width]:
        raise RuntimeError(f"unexpected ONNX input: {graph.input[0].name} {input_shape}")
    if graph.output[0].name != "descriptor" or output_shape != [1, descriptor_dim]:
        raise RuntimeError(f"unexpected ONNX output: {graph.output[0].name} {output_shape}")
    print(f"ONNX input:  {graph.input[0].name} {input_shape}")
    print(f"ONNX output: {graph.output[0].name} {output_shape}")


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    if args.opset < 17:
        raise ValueError("SALAD export requires ONNX opset 17 or newer")

    import onnx
    import torch

    if args.torch_hub_dir:
        args.torch_hub_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(args.torch_hub_dir.resolve()))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device(args.device)
    descriptor_dim = args.num_clusters * args.cluster_dim + args.token_dim
    model = make_model(
        torch,
        height=args.height,
        width=args.width,
        num_clusters=args.num_clusters,
        cluster_dim=args.cluster_dim,
        token_dim=args.token_dim,
        sinkhorn_iterations=args.sinkhorn_iterations,
    )
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)

    dummy = torch.zeros((1, 3, args.height, args.width), dtype=torch.float32, device=device)
    with torch.inference_mode():
        reference = model(dummy)
    if tuple(reference.shape) != (1, descriptor_dim):
        raise RuntimeError(f"unexpected PyTorch output shape: {tuple(reference.shape)}")
    print(f"PyTorch descriptor L2 norm: {reference.norm().item():.8f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["descriptor"],
        dynamo=False,
    )

    onnx_model = onnx.load(str(args.output))
    metadata = {
        "model": f"DINOv2-B/14 SALAD {descriptor_dim}-D",
        "source": OFFICIAL_REPOSITORY,
        "checkpoint_sha256": sha256(args.checkpoint),
        "preprocessing": f"RGB float32; ImageNet mean/std; {args.height}x{args.width} bilinear resize",
        "salad_config": (
            f"clusters={args.num_clusters}; cluster_dim={args.cluster_dim}; "
            f"token_dim={args.token_dim}; sinkhorn_iterations={args.sinkhorn_iterations}"
        ),
    }
    del onnx_model.metadata_props[:]
    for key, value in metadata.items():
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(onnx_model, str(args.output))
    inspect_onnx(onnx, args.output, args.height, args.width, descriptor_dim)
    print(f"Saved {args.output} ({args.output.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"SHA-256: {sha256(args.output)}")


if __name__ == "__main__":
    main()
