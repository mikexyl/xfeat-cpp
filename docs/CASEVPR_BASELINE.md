# CaseVPR Sequence-to-Frame Baseline

[CaseVPR](https://github.com/phatli/CaseVPR) (RA-L 2025) is a hierarchical
sequence-to-frame VPR pipeline, like refined JIST. It is evaluated here through
its **official Python implementation**, with its default pipeline. A TensorRT +
C++ port of the same pipeline is also available (see
[TensorRT + C++ port](#tensorrt--c-port)). Its detections are scored by the same C++ evaluator
as the JIST, MixVPR and SALAD curves, so GT, pose lookup, precision and recall
rules are identical (see [JIST_FRAME_REFINEMENT.md](JIST_FRAME_REFINEMENT.md)).

## What runs

The default pipeline of CaseVPR's `scripts/configs/batch_tests.json`:

| Stage | CaseVPR component | Default |
| --- | --- | --- |
| Encoder | `hvpr_casevpr_322` (CaseNet: DINOv2 ViT-B/14 with adapters, cross-frame transformer) | 322x322 input; per-frame descriptor 14 x 768 = 10752-D; sequence descriptor = normalized mean over the window |
| Sequence retrieval | `LoopDetector` sliding window plus faiss kNN over sequence descriptors | `ds=5` frames, `matching_K=5` candidates |
| Frame matching | `seq_desc_adaptseq_v2` (AdaptSeq-V2 path search over the cosine-distance matrix) | `matching_KK=4`, `stp_gap=14`, `thresh_out=100`, `search_nonkeyframe=True` |

For every retained image, CaseVPR returns at most one reference image and a
`tf_value`: the summed cosine distance along the best path over the `ds` query
frames. Lower is better. The benchmark score is `1 - tf_value / ds`, so higher
is better, and the PR sweep thresholds it. Because the output is one image pair
per retained image, the rows are stored with `n_seq=0` and method/mode
`CaseVPR,seq2frame`, next to the framewise `MixVPR,every-frame` reference.

### Databases

- **inter**: for each dataset pair `i < j`, dataset `i` is the reference
  traversal and `j` the query traversal. This is the unmodified CaseVPR
  `scripts/eval.py` flow: a first loop that only logs reference vectors and
  saves a checkpoint, then a second loop with `seperate_ds=True` over the query.
- **intra**: each dataset runs once through `LoopDetector`'s online
  single-traversal mode, with the exclusion window as the only change. CaseVPR
  excludes only the latest `3*ds` sequences, while the benchmark requires
  same-run references to be at least `--min-time-separation` (30 s) old. Both
  the faiss sequence search and the AdaptSeq-V2 search are restricted to images
  that old. A query is skipped until enough eligible rows exist for the
  official search window (`stp_gap*K + 2*ds + 14` rows). The eligible-row
  limit is passed to AdaptSeq-V2 as `search_range`. The unmodified online mode
  cannot run this back-end at all: it leaves `search_range` at `None`, and
  `seqBackEnd.__getMatches` then returns `None`, so the first search raises a
  `TypeError`. CaseVPR's own evaluation only uses the two-traversal flow.

Frames are selected exactly as `jist_mixvpr_recall_example` selects them:
images sorted by name, optional `--skip-unposed-images`, then every
`--n-skip`-th image. CaseVPR therefore sees the same retained images as every
other method.

### Pinned version

`thirdparty/CaseVPR` is pinned to `aaf7dc2`. The later upstream commit
`b226191` renamed `HVPR_CaseNet.pool` to `pooling`, so the published
`casevpr_*.pth` checkpoints no longer load there. The inference code
(back-end, front-end and CaseNet) is otherwise unchanged between the two
commits. The driver also checks that the checkpoint weights actually loaded,
because CaseVPR silently keeps random weights when the checkpoint path is wrong.

## Setup

```bash
git submodule update --init thirdparty/CaseVPR
pixi install -e casevpr
```

Download `casevpr_322.pth` from the weights link in the
[CaseVPR README](https://github.com/phatli/CaseVPR#datasets-and-weights) to
`onnx_model/casevpr_322.pth` (427 MB; SHA-256
`87e75e324f91c55c26592617eeb8b2faa81c1657081bf6ae851266b679ef24fd`).
The scorer is `build/examples/jist_mixvpr_recall_example`, so build the project
first. That example is only built when TensorRT is found, but scoring external
detections loads no engine.

## Run

Use the same dataset, `--n-skip`, pose and GT options as the consolidated sweep
the curve will be merged into:

```bash
pixi run -e casevpr python python/eval_casevpr_seq2frame.py \
  --dataset-root /data/graco \
  --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv

python3 python/plot_jist_mixvpr_pr.py --plot-only --plot-scope inter
```

Outputs in `--output-dir` (default `output/casevpr_seq2frame`):

| File | Content |
| --- | --- |
| `casevpr_detections.csv` | One row per CaseVPR match: `database`, dataset and image paths, `tf_value`, `score` |
| `pr_casevpr_seq2frame.csv` | PR rows in the consolidated sweep format, for `all`, `intra` and `inter` |
| `pr_casevpr_seq2frame.log` | Scorer output, including how many detections pass the pose/temporal rules |
| `ground_truth_loops.csv` | GT loops used for scoring |

`--merge-into` writes a `.bak` copy, then replaces any earlier CaseVPR rows. It
refuses to merge when the column set differs, or when the GT loops differ from
the sweep's `ground_truth_loops.csv` in the same directory. The plotter draws
`CaseVPR (seq2frame)` as a dash-dot reference curve in every panel. A later
`plot_jist_mixvpr_pr.py --n-seq 0 --append` replaces only the MixVPR reference
and keeps the CaseVPR rows.

`--score-only` reuses `casevpr_detections.csv` and only reruns scoring and
merging, for example after changing GT options. CaseVPR's own caches (feature
cache, reference checkpoints and logs) are under `thirdparty/CaseVPR/output`,
which the submodule ignores. Their names include a hash of the selected frame
paths, so a different frame selection never reuses them. Use
`--recompute-reference` to rerun the reference loops anyway.

`--pr-external-threshold-min/max` are not exposed by the driver: the score range
of the detections sets the threshold sweep, using `--threshold-count` points
(40, which matches the plotter's default).

## TensorRT + C++ port

The same pipeline without PyTorch or the CaseVPR checkout at run time:

| Piece | File |
| --- | --- |
| CaseNet export to two ONNX models | `python/export_casevpr_to_onnx.py` (pixi `casevpr` env) |
| TensorRT engine build | `python/convert_casevpr_to_tensorrt.py` (system `python3` with the TensorRT bindings) |
| Encoder (front-end) | `xfeat::CaseVprTRT`, `include/xfeat-cpp/place_recognition/casevpr_trt.h` |
| Back-end (sequence retrieval + AdaptSeq-V2) | `xfeat::CaseVprBackend`, `include/xfeat-cpp/place_recognition/casevpr_backend.h` (no TensorRT dependency) |
| Benchmark driver | `examples/casevpr_seq2frame_example.cpp`, or `eval_casevpr_seq2frame.py --implementation tensorrt` |

### Build the engines

```bash
pixi run -e casevpr python python/export_casevpr_to_onnx.py \
  --checkpoint onnx_model/casevpr_322.pth
python3 python/convert_casevpr_to_tensorrt.py
```

The export bakes the position embedding for 322x322 and splits CaseNet in two:

- **backbone**: `images [N, 3, 322, 322]` -> `tokens [N, 14, 768]`. DINOv2 with
  the adapters, then L2 normalization and GeM over the 13 regions, plus the
  cls token. It is per image, so the stream runs it once per frame (Python
  reruns all 5 frames of the window for every frame).
- **encoder**: `tokens [N, 14, 768]` -> `frame_descriptors [N, 10752]` and
  `sequence_descriptor [1, 10752]`, N from 1 to 5. This is the 2-layer
  cross-frame transformer. N = 1 is CaseVPR's single-image mode, used for the
  first 4 frames of a traversal. Attention is written out explicitly, because
  the exported `nn.MultiheadAttention` fixes the frame count in a `Reshape`.

Before writing, the export checks both models against `HVPR_CaseNet` in
sequence mode and in single-image mode (tolerance 1e-5). With
`--check-images` (5 images) and `--reference-dir`, it also writes the PyTorch
descriptors that `test_tensorrt_features` compares against.

The converter writes `onnx_model/trt/casevpr_322_backbone_fp16.engine`
(images 1..8, optimized for 1) and `casevpr_322_encoder_fp32.engine`. The
backbone runs in FP16, except the regional GeM pooling after the ViT, which
stays in FP32: it cubes L2-normalized token values, and FP16 loses those small
values. Pinning it to FP32 raises the median frame-descriptor cosine against
PyTorch from 0.9989 to 0.9996, at no measurable cost. The encoder runs in FP32
without TF32. `--backbone-precision fp32` builds an FP32 backbone.

### Use from C++

```cpp
#include "xfeat-cpp/place_recognition/casevpr_backend.h"
#include "xfeat-cpp/place_recognition/casevpr_trt.h"  // inside #ifdef HAVE_TENSORRT

xfeat::CaseVprTRT::Params params;
params.model_path = "onnx_model/trt/casevpr_322_backbone_fp16.engine";
params.encoder_model_path = "onnx_model/trt/casevpr_322_encoder_fp32.engine";
xfeat::CaseVprTRT encoder(params);
xfeat::CaseVprBackend backend;  // ds 5, K 5, KK 4, stp_gap 14

for (const auto& [image, stamp] : frames) {
  // frame_descriptor always; sequence_descriptor once 5 frames are in.
  const auto descriptors = encoder.process_frame(image);
  if (auto match = backend.add_frame(descriptors.frame_descriptor, descriptors.sequence_descriptor, stamp)) {
    // match->reference_index, match->tf_value, backend.score(*match)
  }
}
```

Without `set_reference()`, the back-end runs online and only matches frames
at least `Params::min_time_separation` seconds older, like the intra database.
With `set_reference(frame_descriptors, sequence_descriptors)`, it searches a
reference traversal, like CaseVPR's `scripts/eval.py`. `CaseVprTRT` also
provides `infer(window)` (5 images to sequence descriptor), `infer(image)`
(single-image descriptor), `infer_with_frame_descriptors`, and the two stages
separately (`extract_tokens`, `encode`, `process_frame_tokens`).

### Run the benchmark

```bash
pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt \
  --dataset-root /data/graco
```

This runs `build/examples/casevpr_seq2frame_example`, then the same scoring
and `--merge-into` as the Python implementation. The rows keep the method
name `CaseVPR`. Outputs go to `output/casevpr_seq2frame_trt` by default. The
descriptors of each dataset are cached in `descriptors/<dataset>.casevpr`. The
cache is keyed on the selected image paths and on the engine file names and
sizes, so a rerun with the same engines only repeats the matching.

### Parity with the official implementation (GRACO ground-01..06, n_skip 5)

- **Back-end**: given the Python descriptors (converted from CaseVPR's feature
  caches), `CaseVprBackend` reproduces all 29,762 Python detections with the
  same reference frame. `tf_value` differs by at most 1e-6 (float32 summation
  order), and the PR rows are identical.
- **Encoder**: C++ preprocessing (PyTorch's antialiased bilinear resize,
  reimplemented) with FP32 engines reaches a median frame-descriptor cosine of
  0.999997 against PyTorch. With the FP16 backbone, the median cosine is 0.9996.
- **End to end** (images to PR curve):

| Implementation | all max F1 | all max recall | all recall@P>=0.95 | inter max F1 |
| --- | --- | --- | --- | --- |
| Official Python | 0.717 | 0.892 | 0.426 | 0.755 |
| TensorRT, FP16 backbone | 0.713 | 0.887 | 0.426 | 0.752 |
| TensorRT, FP32 backbone | 0.717 | 0.892 | 0.421 | 0.755 |

The same reference frame as Python is picked by 99.2% of the detections with
the FP32 backbone, and by 91% with the FP16 backbone. Most of the others pick a
neighbouring frame in low-score matches. The FP16 backbone is the default
because it encodes almost twice as fast.

Speed (RTX 4070 Laptop GPU, Debug build): encoding, including PNG decoding, runs
at about 53 frames/s with the FP16 backbone and 30 frames/s with the FP32
backbone. The official pipeline runs at about 7.6 frames/s. Matching
all 21 inter/intra runs takes about 90 s.

### Tests

```bash
cmake --preset default -DBUILD_TESTING=ON && cmake --build --preset default
./build/tests/test_casevpr_backend   # resize and back-end, no artifacts needed
CASEVPR_TRT_BACKBONE_ENGINE=onnx_model/trt/casevpr_322_backbone_fp16.engine \
CASEVPR_TRT_ENCODER_ENGINE=onnx_model/trt/casevpr_322_encoder_fp32.engine \
CASEVPR_TRT_REFERENCE_DIR=<export --reference-dir> \
  ./build/tests/test_tensorrt_features --gtest_filter='*CaseVpr*'
```
