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

A second pixi environment, `export`, provides PyTorch and ONNX for model export and TensorRT conversion: `pixi run -e export python python/export_*.py ...` (see also the `convert-ffs` and `convert-da3` tasks). A third, `casevpr`, extends `export` with the packages for the official CaseVPR Python pipeline.

### Tests
**Tests are only built when `BUILD_TESTING` is on.** Nothing calls `include(CTest)`, so the default preset does not build them and `ctest` finds nothing:
```bash
cmake --preset default -DBUILD_TESTING=ON && cmake --build --preset default
./build/tests/test_tensorrt_features --gtest_filter='*MixVPR*'   # single test
```
Most tests `GTEST_SKIP` unless model artifacts are supplied through env vars:
- `test_xfeat_cv`: `XFEAT_RUN_MODEL_TESTS=1` (uses `image/sample1.jpg`, `image/sample2.jpg`)
- `test_tensorrt_features`: `XFEAT_TRT_ENGINE`, `LIGHTERGLUE_TRT_ENGINE`, `JIST_TRT_ENGINE`, `MIXVPR_TRT_ENGINE`, `MIXVPR_ONNX_MODEL`, `CASEVPR_TRT_BACKBONE_ENGINE` + `CASEVPR_TRT_ENCODER_ENGINE` (optional `CASEVPR_TRT_REFERENCE_DIR` from `export_casevpr_to_onnx.py --reference-dir`)
- `test_mono_depth`: `DA3_TRT_ENGINE`, `DA3_POSE_TRT_ENGINE`, optional `DA3_TRT_IMAGE`
- `test_faiss` and `test_casevpr_backend` run without artifacts.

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
| CaseVPR / CaseNet (DINOv2-B/14 + adapters, cross-frame transformer) | `CaseVprTRT` (two engines: per-image backbone, encoder over 1–5 frames) | 5 × 322×322 | 10752-D sequence and per-frame descriptors; `process_frame()` streams |
| PatchNetVLAD (VGG-16 + NetVLAD) | `PatchNetVLADONNX` | 480×640 | 4096-D global, plus 3-scale local patches |

`CaseVprBackend` (`casevpr_backend.h`, no TensorRT dependency) ports CaseVPR's seq2frame back-end: sequence retrieval followed by AdaptSeq-V2 over the cosine-distance matrix, either against a reference traversal (`set_reference()`) or online with a time exclusion. Preprocessing reimplements PyTorch's antialiased bilinear resize (`place_recognition/detail/antialias_resize.h`).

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
- The driver calls `build/examples/jist_mixvpr_recall_example` and caches a consolidated CSV. `--append` replaces only the curves produced for the requested `n_seq`, and `--verification` turns geometric checks on (off by default). `python/sweep_jist_mixvpr_recall.py` sweeps parameters the same way.
- Dataset layout: `<root>/<name>_images/camera_left_image_raw/*` for images and `<root>/<name>.txt` for poses in `qx,qy,qz,qw` order. `python/prepare_campus_vpr.py` converts the campus ROS1 bags into this layout, and `python/prepare_graco_vpr.py` extracts the GRACO ground bags (left camera, lossless PNG; the dataset's own `<name>.txt` poses are used as they are).
- Sequences: keep every `n_skip`-th image, then form non-overlapping groups of `n_seq` images that never cross a dataset boundary. The JIST engine has a fixed T = 5, so groups longer than T are subsampled uniformly (first and last frames always kept). `--n-seq 0` means the per-image MixVPR reference.
- Frame refinement needs a JIST engine with a `frame_descriptors` output, built with `python/expose_jist_frame_descriptors.py` (`JIST_r18_512_seqgem_frames_fp16.engine`). Retrieval thresholds always filter on the **sequence** score. The refinements only pick which frame pair represents an accepted match, so refined and unrefined runs give the same detection counts: `frame-argmax` takes the argmax over the T×T frame similarity, and `adaptseq-v2` ports CaseVPR's AdaptSeq-V2 alignment (starts at that argmax pair, walks forward with a `--adaptseq-kk` window over the reference dataset's JIST frames, and reports the query's last frame).
- Evaluation scopes are `all`, `intra` (same robot, with a 30 s temporal exclusion) and `inter` (different robots). `--best-match-per-robot` (plotter) / `--pr-best-match-per-robot` (benchmark) switches candidates to the SLAM rule, the best match per query and robot; add `--causal` / `--pr-causal` to also compare each inter-robot pair once, by its later group, as SB-SLAM does (without it candidates, and megabytes, are about twice the SLAM's). `python/plot_recall_vs_communication.py` counts descriptor bytes with SB-SLAM's lower-id routing (robot k's descriptors reach the k lower-id robots) and turns such sweeps into recall-vs-communication curves with the per-message sizes measured in the paper's Table III runs (`--verified` adds a `--verification` sweep for recall after the benchmark's 2D check, which unlike the SLAM has no PnP stage). `python/plot_verification_vs_sequence_length.py` plots communication, true-loop frame pairs and recall against `n_seq` at the Table III thresholds. A detection credits GT loops within `--recall-tolerance` seconds (default `--gt-sample-period`, 1 s); the paper's SLAM evaluation uses 5 s, so its figures come from sweeps with `--recall-tolerance 5` (`output/comm_*_t5`). SB-SLAM's own PnP verification can be replayed offline from its `lcd_dataset.rrd` recordings (`record_lcd_dataset:=true`): `python/export_lcd_dataset_frames.py` (Rerun 0.45 env) -> `examples/lcd_pnp_verification_example` (OpenGV optional via `-Dopengv_DIR`; OpenGV's EPnP `qr_solve` buffers must be built `thread_local` for its RANSAC thread pool, else use `--threads 1`) -> `python/eval_lcd_pnp_verification.py`. `python/plot_yaw_threshold.py` checks both 30 deg thresholds (the ground truth's heading cutoff, the inlier rotation error) on the same replay. Campus results on every VIO keyframe (`n_seq` in VIO keyframes; the SLAM sends one in 13 to loop closure; with CaseVPR, CaseNet + AdaptSeq-V2 at `--casevpr-threshold 0.67`, its messages scaled to 10752-D in `PAYLOADS`; SALAD on the last keyframe at `--salad-threshold 0.531355932`, 544-D) are in `output/lcd_pnp_verification_all_keyframes`, and on the loop-closure keyframes only in `output/lcd_pnp_verification`. Details: `docs/JIST_FRAME_REFINEMENT.md`, `docs/CAMPUS_VPR_EVALUATION.md`.
- CaseVPR baseline (`docs/CASEVPR_BASELINE.md`): `python/eval_casevpr_seq2frame.py` runs the official Python CaseVPR seq2frame pipeline (`thirdparty/CaseVPR`, pinned to `aaf7dc2` because later commits break the published weights) in the pixi `casevpr` env. It scores the matches with `jist_mixvpr_recall_example --external-detections-csv`, which loads no engine and returns early, and merges them as `CaseVPR,seq2frame` rows at `n_seq=0` (`--merge-into <consolidated CSV>`). `--implementation tensorrt` runs the C++ port instead (`examples/casevpr_seq2frame_example.cpp`, `CaseVprTRT` + `CaseVprBackend`) with the same frame selection, scoring and method name. With `--n-seq N` (TensorRT only), CaseNet's 5-frame window is spread over N images using JIST's offsets. Those rows are stored at `n_seq=N`, and the plotter draws them in that panel instead of the `n_seq=0` curve. Adding `--group-queries` runs CaseNet once per non-overlapping group of N (on the 5 images at JIST's offsets, groups as JIST forms them), builds the database from those groups, and queries once per group. These rows are stored as `CaseVPR,seq2frame-group` next to the every-image rows. `--network jist` runs the same per-group back-end on JIST descriptors (`JIST,seq2frame-group`), and `jist_mixvpr_recall_example --casevpr-backbone-engine/--casevpr-encoder-engine` (also accepted by the plotter) puts CaseNet through JIST's retrieval and refinements (`CaseVPR,last-frame/frame-argmax/adaptseq-v2`); the plotter draws these four network x strategy cells in `pr_curves_strategies*.png`. `--decision-variants` (with `--group-queries`) scores seq2frame's reported or all 5 candidates, ranked by the path score or the sequence similarity, from one `--all-candidates` run, without merging. Grouped panels show only methods that run once per group, so the per-image MixVPR and CaseVPR references appear only in an `n_seq=0` panel.

## Models and tooling
- `onnx_model/`: the small XFeat, LighterGlue, interpolator and NetVLAD ONNX files are tracked. The large VPR/depth ONNX files and every `onnx_model/trt/*.engine` are not tracked and must be exported or built locally.
- Exporters (run in the pixi `export` env): `python/export_mixvpr_to_onnx.py`, `python/export_salad_to_onnx.py`, `python/export_depth_anything_v3_multiview_to_tensorrt.py`. Converters: `python/convert_*_to_tensorrt.py`. CaseVPR is the exception: `python/export_casevpr_to_onnx.py` runs in the `casevpr` env, and `python/convert_casevpr_to_tensorrt.py` uses the TensorRT Python API (system `python3`) so that it can keep the backbone's GeM pooling in FP32.
- `scripts/print_onnx.py` prints ONNX inputs, outputs and shapes. `scripts/download_onnxruntime.py` fetches the ORT tarball.
- Jetson Orin benchmarks and engine builds: `docker/jetson-xfeat/` (features and VPR) and `docker/jetson-da3/` (Depth Anything v3), each with a README.

## Code Style
Format with the root `.clang-format`.
