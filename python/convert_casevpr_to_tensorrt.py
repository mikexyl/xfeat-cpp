#!/usr/bin/env python3
"""Build the CaseVPR TensorRT engines used by xfeat::CaseVprTRT.

Input: the two ONNX models of python/export_casevpr_to_onnx.py.

- backbone (images [N, 3, H, W] -> tokens [N, 14, 768]): FP16 by default. The
  regional GeM pooling after the ViT is kept in FP32, because it cubes
  L2-normalized token values and FP16 loses those small values in its subnormal
  range. On GRACO this roughly triples the agreement with PyTorch at no measurable
  cost (median frame-descriptor cosine 0.9989 -> 0.9996). The pooling layers are
  found as everything downstream of the ViT's final LayerNorm.
- encoder (tokens [N, 14, 768] -> descriptors): FP32 without TF32 by default; it
  is two small transformer layers.

Both engines take a dynamic frame count: the backbone from 1 to --max-batch
images (optimized for single images, the streaming case), the encoder from 1 to
--seq-length frames (1 is CaseVPR's single-image mode).

Uses the TensorRT Python API (python3 -c "import tensorrt"); engines are specific
to the TensorRT version and GPU, so build them on the target machine:

    python3 python/convert_casevpr_to_tensorrt.py
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINAL_NORM_LAYER = "/encoder/norm/LayerNormalization"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", type=Path, default=Path("onnx_model/casevpr_322_backbone.onnx"))
    parser.add_argument("--encoder", type=Path, default=Path("onnx_model/casevpr_322_encoder.onnx"))
    parser.add_argument("--output-dir", type=Path, default=Path("onnx_model/trt"))
    parser.add_argument("--skip-backbone", action="store_true")
    parser.add_argument("--skip-encoder", action="store_true")
    parser.add_argument("--backbone-precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument(
        "--fp16-pooling",
        action="store_true",
        help="let TensorRT run the regional GeM pooling in FP16 too (less accurate)",
    )
    parser.add_argument("--encoder-precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--image-size", type=positive_int, default=322)
    parser.add_argument("--max-batch", type=positive_int, default=8, help="largest backbone image batch")
    parser.add_argument("--seq-length", type=positive_int, default=5, help="largest encoder window")
    parser.add_argument("--workspace-mib", type=positive_int, default=2048)
    parser.add_argument("--builder-optimization-level", type=int, choices=range(0, 6), default=3)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.skip_backbone and args.skip_encoder:
        parser.error("nothing to build")
    return args


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def import_tensorrt():
    try:
        import tensorrt as trt
    except ImportError as error:
        raise SystemExit(
            "The tensorrt Python package was not found; run this script with a Python that has the TensorRT "
            "bindings matching the C++ library (for example the system python3)."
        ) from error
    return trt


def parse_network(trt, builder, logger, onnx_path: Path):
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX model is not readable: {onnx_path}")
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise SystemExit(f"Failed to parse {onnx_path}:\n{errors}")
    return network


def make_config(trt, builder, args, fp16: bool, tf32: bool):
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib << 20)
    config.builder_optimization_level = args.builder_optimization_level
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)
    return config


def pin_pooling_to_fp32(trt, network) -> int:
    """Run every float layer downstream of the ViT's final LayerNorm in FP32."""
    # Per-layer precision is deprecated in favour of strongly typed networks since
    # TensorRT 10.12 but still supported; strong typing would need an FP16 ONNX.
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    downstream = set()
    pinned = 0
    found_norm = False
    # Network layers are in topological order.
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        inputs = [layer.get_input(i) for i in range(layer.num_inputs)]
        if layer.name == FINAL_NORM_LAYER:
            found_norm = True
        elif not any(tensor is not None and tensor.name in downstream for tensor in inputs):
            continue
        outputs = [layer.get_output(i) for i in range(layer.num_outputs)]
        downstream.update(tensor.name for tensor in outputs)
        if layer.name == FINAL_NORM_LAYER:
            continue
        if all(tensor.dtype == trt.float32 for tensor in outputs):
            layer.precision = trt.float32
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.float32)
            pinned += 1
    if not found_norm:
        raise SystemExit(f"Layer {FINAL_NORM_LAYER} not found; is this a python/export_casevpr_to_onnx.py backbone?")
    return pinned


def build(trt, builder, network, config, output_path: Path) -> None:
    print(f"Building {output_path}", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit(f"TensorRT failed to build {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(serialized)
    print(f"  wrote {output_path} ({output_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)


def main() -> None:
    args = parse_args()
    trt = import_tensorrt()
    logger = trt.Logger(trt.Logger.VERBOSE if args.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    output_dir = project_path(args.output_dir)
    print(f"TensorRT {trt.__version__}")

    if not args.skip_backbone:
        onnx_path = project_path(args.backbone)
        network = parse_network(trt, builder, logger, onnx_path)
        fp16 = args.backbone_precision == "fp16"
        config = make_config(trt, builder, args, fp16=fp16, tf32=True)
        if fp16 and not args.fp16_pooling:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            print(f"  pinned {pin_pooling_to_fp32(trt, network)} pooling layers to FP32")
        size = args.image_size
        profile = builder.create_optimization_profile()
        profile.set_shape("images", (1, 3, size, size), (1, 3, size, size), (args.max_batch, 3, size, size))
        config.add_optimization_profile(profile)
        build(trt, builder, network, config, output_dir / f"{onnx_path.stem}_{args.backbone_precision}.engine")

    if not args.skip_encoder:
        onnx_path = project_path(args.encoder)
        network = parse_network(trt, builder, logger, onnx_path)
        fp16 = args.encoder_precision == "fp16"
        config = make_config(trt, builder, args, fp16=fp16, tf32=False)
        profile = builder.create_optimization_profile()
        profile.set_shape("tokens", (1, 14, 768), (args.seq_length, 14, 768), (args.seq_length, 14, 768))
        config.add_optimization_profile(profile)
        build(trt, builder, network, config, output_dir / f"{onnx_path.stem}_{args.encoder_precision}.engine")


if __name__ == "__main__":
    sys.exit(main())
