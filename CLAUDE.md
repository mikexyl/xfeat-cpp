# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**xfeat-cpp** is a C++17 computer vision library providing GPU-accelerated feature detection, matching, visual place recognition (VPR), and stereo/mono depth estimation. It wraps deep learning models via ONNX Runtime and native TensorRT. All public classes live in `namespace xfeat`.

## Build System

### Environment (pixi)
The build environment is managed by `pixi.toml`. Its activation sets `ONNXRUNTIME_DIR` (ONNX Runtime GPU 1.22.0 at `../onnxruntime-linux-x64-gpu-1.22.0`), `CUDA_HOME=/usr/local/cuda-12.9`, and `LD_LIBRARY_PATH`. `CMakePresets.json` reads `$env{ONNXRUNTIME_DIR}`, `$env{CUDA_HOME}` and `$env{CONDA_PREFIX}`, so plain `cmake --preset default` only works inside the pixi environment (`pixi shell` or `pixi run`).

```bash
pixi run build     # downloads ONNX Runtime if needed, configures (Ninja, Debug), builds
pixi run test      # ctest --preset default --output-on-failure
pixi run rebuild   # clean + build
```

Faiss-GPU and yaml-cpp come from conda-forge through pixi. OpenCV, TBB, OpenMP, GTest, Boost, Eigen, PCL and TensorRT come from the system. CMake pins `CUDA::cudart` to `$CUDA_HOME` so that it does not pick up an older libcudart from the conda env.

A second pixi environment, `export`, provides PyTorch and ONNX for model export and TensorRT conversion: `pixi run -e export python python/export_*.py ...` (see also the `convert-ffs` and `convert-da3` tasks).

### Tests
**Tests are only built when `BUILD_TESTING` is on.** Nothing calls `include(CTest)`, so the default preset does not build them and `ctest` finds nothing:
```bash
cmake --preset default -DBUILD_TESTING=ON && cmake --build --preset default
./build/tests/test_tensorrt_features --gtest_filter='*MixVPR*'   # single test
```
Most tests `GTEST_SKIP` unless model artifacts are supplied through env vars:
- `test_xfeat_cv`: `XFEAT_RUN_MODEL_TESTS=1` (uses `image/sample1.jpg`, `image/sample2.jpg`)
- `test_tensorrt_features`: `XFEAT_TRT_ENGINE`, `LIGHTERGLUE_TRT_ENGINE`, `JIST_TRT_ENGINE`, `MIXVPR_TRT_ENGINE`, `MIXVPR_ONNX_MODEL`
- `test_mono_depth`: `DA3_TRT_ENGINE`, `DA3_POSE_TRT_ENGINE`, optional `DA3_TRT_IMAGE`
- `test_faiss` runs without artifacts.

### Build options and notes
- `CMAKE_CUDA_ARCHITECTURES` defaults to `native`; set it explicitly when cross-building (for example, for Jetson).
- `XFEAT_BUILD_EXAMPLES` and `XFEAT_BUILD_SCRIPTS` (both ON by default).
- Submodules under `thirdparty/`: `libsgm`, `gms`, `lightstereo`, `Fast-FoundationStereo`. Run `git submodule update --init --recursive` first. At configure time, CMake rewrites `thirdparty/libsgm/src/CMakeLists.txt` so that the target can be exported; a dirty libsgm submodule is expected.
- Install for downstream use with `cmake --install build --prefix <dir>`, then `find_package(xfeat-cpp REQUIRED)` and link `xfeat-cpp::xfeat-cpp`.
- When several GPU processes run at once, enable CUDA MPS (from README):
  ```bash
  nvidia-smi -i 0 -c EXCLUSIVE_PROCESS
  export CUDA_VISIBLE_DEVICES=0
  sudo nvidia-cuda-mps-control -d
  ```

## Architecture

`xfeat-cpp` is a single static library. The shared types are in `include/xfeat-cpp/types.h` (`DetectionResult{keypoints, scores, descriptors}`, `MatcherType`).

### TensorRT is optional, and it is guarded everywhere
CMake searches for `nvinfer`. If found, it adds the TensorRT sources, links TensorRT **PRIVATE**, and defines `HAVE_TENSORRT` **PUBLIC**. Every TensorRT header (and `skyseg_trt.cpp`, which is always compiled) wraps its whole contents in `#ifdef HAVE_TENSORRT`, so downstream code must use the same guard. TensorRT-only examples sit inside `if(TENSORRT_AVAILABLE)` in `examples/CMakeLists.txt`.

TensorRT classes share one runtime wrapper, `trt_detail::Engine` (`include/xfeat-cpp/tensorrt/detail/trt_engine.h`, pimpl). It loads a serialized engine and runs named input/output tensors, including data-dependent output shapes. New TensorRT models should be built on this wrapper, not on raw `nvinfer1` calls. Engines are specific to the TensorRT version and the GPU, so build them on the target machine with `python/convert_feature_models_to_tensorrt.py` (output goes to `onnx_model/trt/*_fp16.engine`). See `docs/TENSORRT_FEATURES.md`.

### Feature detection and matching
- `XFeatONNX` / `XFeatTRT`: 64-D local features. `XFeatTRT` runs only the network in TensorRT; heatmap decoding, NMS and descriptor interpolation run in C++.
- `XFeatCV`: an OpenCV `Feature2D` wrapper around `XFeatONNX`.
- `LighterGlueONNX` / `LighterGlueTRT` / `LighterGlueCV`: learned matcher. The TensorRT engine has an optimization profile for the keypoint count (`--min/opt/max-keypoints` at conversion), so extractor top-k must stay within it.

### Place recognition
Every VPR model derives from `PlaceRecognizer` (`place_recognition/place_recognizer.h`):
- pure virtual: `infer(std::vector<cv::Mat>)`, `get_seq_length()`, `get_descriptor_dim()`
- provided: `infer(cv::Mat)` (throws for sequence models), `infer_batch()` (loops over `infer()` by default), and the streaming API `add_frame()` / `reset_buffer()` backed by a `frame_buffer_` deque
- each model's `Params` inherits `PlaceRecognizer::Params` (`model_path`, `use_gpu`, `img_height/width`, `normalize_output`) and sets its own input size

| Model | Backends | Input | Descriptor |
|---|---|---|---|
| JIST (ResNet-18 + SeqGeM, sequence) | `JistONNX`, `JistTRT` | 5 × 288×512 | 512-D; `JistTRT::infer_with_frame_descriptors()` also returns per-frame descriptors when `has_frame_descriptors()` |
| MixVPR (ResNet-50 + MLP mixer) | `MixVPRONNX`, `MixVPRTRT` | 320×320 | out_channels × out_rows (4096 or 512) |
| SALAD (DINOv2-B/14) | `SaladTRT` | 322×322 | 544-D compact |
| PatchNetVLAD (VGG-16 + NetVLAD) | `PatchNetVLADONNX` | 480×640 | 4096-D global, plus 3-scale local patches |

`PatchNetVLADMatcher` ports Python's `compare_two_ransac()`. It finds mutual nearest neighbours on patch scales {2, 5, 8} with weights {0.45, 0.15, 0.40}, runs RANSAC homography, and returns a weighted inlier-ratio score used for re-ranking.

`FaissDatabase` (header-only, `faiss_database.h`): `IndexMode::kFlat` is an in-memory inner-product index (cosine similarity on L2-normalized descriptors). `IndexMode::kIVFFlat` loads a pre-trained index file (train one with `scripts/train_faiss_ivfflat`). Both modes can run on the GPU.

### Depth
- `StereoDepth` base: `OpenCVStereoDepth` (BM/SGBM), `LibSGMStereoDepth` (CUDA SGM), `OnnxStereoDepth` (FastACVNet and similar), and, with TensorRT only, `LightStereoDepth` and `FastFoundationStereoDepth`. The latter runs a CUDA GWC cost-volume kernel (`.cu`) between two TensorRT engines.
- `MonoDepth` base: `DepthAnythingV3TRT`, single- or multi-view, with optional pose output (`docs/MONO_DEPTH.md`).
- `SkySegTRT`: TensorRT sky segmentation used on M2DGR sequences.

## Hierarchical VPR benchmark (this branch)

The main experiment driver is `examples/jist_mixvpr_recall_example.cpp` (TensorRT only). It compares JIST sequence retrieval, with optional frame refinement, against MixVPR and SALAD baselines, and can add geometric verification (XFeat + LighterGlue + fundamental-matrix RANSAC). Usually you run it through the Python driver rather than by hand:
```bash
python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/graco --n-seq 5 10 15 30 --output-dir output/jist_mixvpr_pr
python3 python/plot_jist_mixvpr_pr.py ... --plot-only --plot-scope inter   # redraw from cached CSV
python3 python/plot_jist_mixvpr_pr.py ... --n-seq 0 --append               # framewise MixVPR reference
```
- The driver calls `build/examples/jist_mixvpr_recall_example` and caches a consolidated CSV. `--append` replaces only the requested `n_seq` rows, and `--verification` turns geometric checks on (off by default). `python/sweep_jist_mixvpr_recall.py` sweeps parameters the same way.
- Dataset layout: `<root>/<name>_images/camera_left_image_raw/*` for images and `<root>/<name>.txt` for poses in `qx,qy,qz,qw` order. `python/prepare_campus_vpr.py` converts the campus ROS1 bags into this layout.
- Sequences: keep every `n_skip`-th image, then form non-overlapping groups of `n_seq` images that never cross a dataset boundary. The JIST engine has a fixed T = 5, so groups longer than T are subsampled uniformly (first and last frames always kept). `--n-seq 0` means the per-image MixVPR reference.
- Frame refinement needs a JIST engine with a `frame_descriptors` output, built with `python/expose_jist_frame_descriptors.py` (`JIST_r18_512_seqgem_frames_fp16.engine`). Retrieval thresholds always filter on the **sequence** score. The argmax over the T×T frame similarity only picks which frame pair represents an accepted match, so refined and unrefined runs give the same detection counts.
- Evaluation scopes are `all`, `intra` (same robot, with a 30 s temporal exclusion) and `inter` (different robots). Details: `docs/JIST_FRAME_REFINEMENT.md`, `docs/CAMPUS_VPR_EVALUATION.md`.

## Models and tooling
- `onnx_model/`: the small XFeat, LighterGlue, interpolator and NetVLAD ONNX files are tracked. The large VPR/depth ONNX files and every `onnx_model/trt/*.engine` are not tracked and must be exported or built locally.
- Exporters (run in the pixi `export` env): `python/export_mixvpr_to_onnx.py`, `python/export_salad_to_onnx.py`, `python/export_depth_anything_v3_multiview_to_tensorrt.py`. Converters: `python/convert_*_to_tensorrt.py`.
- `scripts/print_onnx.py` prints ONNX inputs, outputs and shapes. `scripts/download_onnxruntime.py` fetches the ORT tarball.
- Jetson Orin benchmarks and engine builds: `docker/jetson-xfeat/` (features and VPR) and `docker/jetson-da3/` (Depth Anything v3), each with a README.

## Code Style
Format with the root `.clang-format`.
