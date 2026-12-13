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

`--recall-tolerance S` scores with a recall window of +/-S s at both loop
endpoints (default 0 = `--gt-sample-period`, as in the benchmark; the paper's
SLAM evaluation uses 5). With `--score-only` it rescores existing detections,
for example the 5 s runs of `docs/JIST_FRAME_REFINEMENT.md`.

`--merge-into` writes a `.bak` copy, then replaces any earlier CaseVPR rows at the
same `n_seq`. It
refuses to merge when the column set differs, or when the GT loops differ from
the sweep's `ground_truth_loops.csv` in the same directory. The grouped
(`n_seq > 0`) panels of `plot_jist_mixvpr_pr.py` show only methods that run
once per group. This per-image curve, like the framewise MixVPR reference, is
drawn only in an `n_seq=0` panel, which appears when the CSV has no grouped
rows; the per-group CaseVPR curve comes from `--group-queries` below. A later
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

### Windows matched to n_seq (`--n-seq`)

By default CaseVPR sees 5 consecutive retained images, the span of the grouped
methods at `n_seq=5`, and its rows sit at `n_seq=0`. With `--n-seq N`
(TensorRT only), CaseVPR instead sees the time span of the grouped methods at
`n_seq=N`:

```bash
for n in 5 10 15 30; do
  pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt \
    --dataset-root /data/graco --n-seq $n \
    --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv
done
```

- **Front-end**: CaseNet's 5-frame window is spread over the last `N` retained
  images, using the JIST frame offsets of `jist_mixvpr_recall_example`
  (`llround(k * (N - 1) / 4)`; for example, `N=10` gives offsets 0 2 5 7 9).
  Each image's frame descriptor is the newest frame of its own window. Its
  sequence descriptor is the window's. Images before the first full window get
  their single-image descriptor and no sequence descriptor.
- **Queries**: every retained image with a full window is still a query, as
  in CaseVPR. Only the input span changes. The grouped methods make one
  decision per group of `N` images.
- **Back-end** (`WindowedSeq2Frame` in `casevpr_seq2frame_example.cpp`):
  - Retrieval and the database limits are those of `CaseVprBackend`. Inter
    searches the whole reference traversal. Intra searches only frames at least
    `--min-time-separation` older than the query, outside its window, and
    outside CaseVPR's 3·ds-sequence exclusion.
  - The AdaptSeq-V2 query columns are the frames of the query's window.
  - The start cell is the cheapest cell between the `N` database frames that the
    retrieved sequence spans and those columns.
  - Between two columns `d` query frames apart, the path may advance up to
    `(matching_kk - 1) * d` database rows. This is the upstream neighbourhood
    scaled by the column spacing.
  - Distances are computed per query rather than from the incremental
    difference matrix, so queries run in parallel.
- **Outputs**: `casevpr_detections_nseqN.csv` and
  `pr_casevpr_seq2frame_nseqN.csv` / `.log`, with rows at `n_seq=N`.
  `--merge-into` replaces only the CaseVPR `seq2frame` rows at that `n_seq`.
  These rows still run CaseNet at every image, so `plot_jist_mixvpr_pr.py`
  keeps them in the CSV but does not draw them in the grouped panels.
- **Caches**: backbone tokens are cached in `descriptors/<dataset>.tokens`
  (14 x 768 float32 per image, about 375 MB for GRACO), so each `--n-seq` run
  reruns only the encoder.

The published CaseNet was trained on consecutive frames, so for `N > 5` it
runs on input spacing it was not trained on.

At `--n-seq 5` the windowed front-end and back-end reproduce the default
(`--n-seq 0`) run on GRACO exactly: all 29,762 detections, with the same
reference frames and `tf_value`. GRACO ground-01..06, n_skip 5, FP16 backbone,
`all` scope (best F1 / recall at P >= 95% / max recall):

| `--n-seq` | 5 | 10 | 15 | 30 |
| --- | --- | --- | --- | --- |
| CaseVPR | 0.713 / 0.426 / 0.887 | 0.696 / 0.359 / 0.877 | 0.696 / 0.354 / 0.841 | 0.643 / 0.344 / 0.810 |

#### One network run and one query per group (`--group-queries`)

With `--n-seq N` alone, CaseNet still runs at every retained image, and each
run's window reaches up to `N - 1` images back. The grouped methods run once
per group of `N`: JIST on 5 images inside the group, MixVPR and SALAD on its
last image. `--group-queries` runs CaseVPR the same way:

```bash
pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt \
  --dataset-root /data/graco --n-seq $n --group-queries \
  --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv
```

- **Front-end** (`encodeGroups()`): the groups are those of
  `jist_mixvpr_recall_example`, frames `[k * N, (k + 1) * N)` of each dataset,
  with a trailing partial group dropped. CaseNet (backbone and encoder) runs
  once per group, on the 5 images at the JIST offsets inside it. This gives 5
  frame descriptors and one sequence descriptor. No other image is read, and no
  cache is used.
- **Database**: the back-end works in row space, 5 rows per group in time
  order. Every row is a frame descriptor from its group's run. The group's
  last row also holds the sequence descriptor, so retrieval sees one sequence
  per group, as JIST does.
- **Back-end**: `WindowedSeq2Frame` with consecutive offsets over those rows.
  Each group is one query, and its 5 rows are the AdaptSeq-V2 columns. A
  retrieved group's 5 rows are the start block. The neighbourhood is
  upstream's `matching_kk` rows, because rows and columns are subsampled
  alike. The reported query frame is the group's last image, as for JIST
  `last-frame` and `adaptseq-v2`. CaseVPR's database limits (minimum size,
  latest `3 * ds` sequences, intra time exclusion) are counted in rows.
- **Check**: on GRACO, the number of CaseNet runs per dataset equals JIST's
  group count for every `N` (1,740 / 868 / 578 / 287 runs for 8,708 retained
  frames). An `strace` of a reduced run (2 datasets, `N=10`) shows that
  exactly the images at offsets 0 2 5 7 9 of each group are opened, and no
  image of the trailing partial group.
- **Outputs**: evaluation mode `seq2frame-group`, files
  `*_nseqN_group.csv`. `--merge-into` replaces only the CaseVPR rows of the
  run's mode and `n_seq`. The plotter draws them as "CaseVPR (per group)" in
  the `n_seq=N` panel.

Recall counts a GT loop only if a detection lands within `--gt-sample-period`
of it, so one query per group caps recall here exactly as it does for the
grouped methods. Same setup and metrics as above:

| `all` scope | 5 | 10 | 15 | 30 |
| --- | --- | --- | --- | --- |
| CaseVPR, every image | 0.713 / 0.426 / 0.887 | 0.696 / 0.359 / 0.877 | 0.696 / 0.354 / 0.841 | 0.643 / 0.344 / 0.810 |
| CaseVPR, per group | 0.734 / 0.390 / 0.897 | 0.576 / 0.195 / 0.636 | 0.434 / 0.082 / 0.415 | 0.286 / 0.031 / 0.210 |
| JIST `last-frame` | 0.766 / 0.533 / 0.979 | 0.618 / 0.338 / 0.749 | 0.463 / 0.267 / 0.456 | 0.214 / 0.082 / 0.190 |
| JIST `frame-argmax` | 0.769 / 0.513 / 0.985 | 0.701 / 0.446 / 0.933 | 0.629 / 0.410 / 0.790 | 0.383 / 0.144 / 0.451 |

### Network x matching strategy

The grouped benchmark and CaseVPR differ both in the network (JIST vs CaseNet)
and in how a match is decided:

| | benchmark (`frame-argmax`) | CaseVPR seq2frame (`--group-queries`) |
| --- | --- | --- |
| candidates | every pair of groups whose sequence similarity reaches the threshold | top 5 reference groups per query; only the best becomes a detection |
| frame match | argmax over the pair's 5 x 5 frame similarities | AdaptSeq-V2 path that starts in the pair and walks through the reference rows |
| thresholded score | sequence cosine similarity | path score `1 - tf/5` |

Both networks run once per group on the same 5 images, and both return a
sequence descriptor and 5 frame descriptors, so each can run under either
strategy:

```bash
# JIST under CaseVPR's per-group back-end: JIST,seq2frame-group rows
pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt \
  --dataset-root /data/graco --n-seq $n --group-queries --network jist \
  --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv

# CaseNet in the benchmark's pipeline: CaseVPR,last-frame / frame-argmax / adaptseq-v2 rows
pixi run -e casevpr python python/plot_jist_mixvpr_pr.py --dataset-root /data/graco \
  --n-seq 5 10 15 30 --append --output-dir output/jist_mixvpr_pr \
  --casevpr-backbone-engine onnx_model/trt/casevpr_322_backbone_fp16.engine \
  --casevpr-encoder-engine onnx_model/trt/casevpr_322_encoder_fp32.engine
```

- `--network jist` loads `JIST_r18_512_seqgem_frames_fp16.engine` in
  `casevpr_seq2frame_example` in place of CaseNet. Everything after
  `encodeGroups()` is unchanged.
- `jist_mixvpr_recall_example --casevpr-backbone-engine ... --casevpr-encoder-engine ...`
  runs CaseNet once per group on JIST's images and passes its descriptors through
  the same `retrieveMethod`, `retrieveFrameRefinedJist` and
  `retrieveAdaptSeqRefinedJist` as JIST. The sequence-score sweep defaults to
  0.4-0.99 (`--pr-casevpr-threshold-min/max`), as for JIST. On GRACO,
  precision is 1 above about 0.88, and recall stops growing below about 0.4.
  This is PR-sweep only (`--pr-curve-csv`, `n_seq > 0`), with geometric
  verification when the sweep enables it.
- `plot_jist_mixvpr_pr.py` also writes `pr_curves_strategies[_<scope>].png/.pdf`
  with the four cells (colour = network, dashed = seq2frame) whenever their rows
  are in the CSV. In the rerun sweep, the JIST, MixVPR and SALAD rows were
  identical to the previous run.

GRACO ground-01..06, n_skip 5, `all` scope (best F1 / recall at P >= 95% /
max recall):

| network, strategy | 5 | 10 | 15 | 30 |
| --- | --- | --- | --- | --- |
| JIST, frame-argmax | 0.769 / 0.513 / 0.985 | 0.701 / 0.446 / 0.933 | 0.629 / 0.410 / 0.790 | 0.383 / 0.144 / 0.451 |
| JIST, seq2frame | 0.763 / 0.446 / 0.892 | 0.660 / 0.338 / 0.697 | 0.491 / 0.256 / 0.441 | 0.271 / 0.113 / 0.210 |
| CaseVPR, frame-argmax | 0.727 / 0.554 / 0.979 | 0.653 / 0.410 / 0.923 | 0.576 / 0.349 / 0.769 | 0.404 / 0.185 / 0.446 |
| CaseVPR, seq2frame | 0.734 / 0.390 / 0.897 | 0.576 / 0.195 / 0.636 | 0.434 / 0.082 / 0.415 | 0.286 / 0.031 / 0.210 |

For each network, the benchmark's strategy is ahead at every `n_seq`, mostly
on recall, and the gap grows with `n_seq`. The next section explains the gap.
With the strategy fixed, the network matters less, and its effect is mixed:
JIST has the higher best F1 at `n_seq` <= 15, while CaseNet has the higher
recall at 95% precision at `n_seq` 5 and 30.

#### Why seq2frame scores lower: the decision rule, not the frames

seq2frame does not look through the database for a better frame match than the
pair. Its AdaptSeq-V2 path starts at the cheapest cell of the retrieved group x
query block, which is the `frame-argmax` cell. The path then walks forward
through the reference rows, at most `matching_kk` = 4 rows per query frame, and
reports the row it reaches at the query's last frame. Rows outside the pair are
reached only by that walk. The benchmark's `adaptseq-v2` makes the same walk
from the same cell. What differs is the decision rule: seq2frame keeps one
candidate per query and thresholds the path score `1 - tf/5`, while the
benchmark keeps every pair whose sequence similarity is above the threshold.

`--decision-variants` (with `--group-queries`) splits that rule.
`casevpr_seq2frame_example --all-candidates` writes all `matching_k` = 5
candidates of each query, with their frames, path score, sequence similarity
and the reported one (`casevpr_candidates*.csv`). The driver scores four
selections from that one run, without merging: the reported candidate or all 5,
each ranked by the path score or by the sequence similarity. Each candidate keeps
its frames.

```bash
pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt \
  --dataset-root /data/graco --n-seq $n --group-queries --network jist --decision-variants
```

- The reported candidate ranked by the path score reproduces
  `seq2frame-group` exactly.
- Frame check at `n_seq` 10: `jist_mixvpr_recall_example --pr-detections-csv`
  writes the benchmark's detections at its lowest threshold, with the last
  images of both groups. All 14,615 JIST candidates and the 5,576 CaseNet
  candidates with sequence similarity >= 0.4 (the rest are below the
  benchmark's lowest threshold) report the same reference and query frames as
  the benchmark's `adaptseq-v2` for that pair. About 20% of those reference
  frames lie after the retrieved group.

`all` scope (best F1 / recall at P >= 95% / max recall):

| network | candidates, score | 5 | 10 | 15 | 30 |
| --- | --- | --- | --- | --- | --- |
| JIST | reported, path (`seq2frame-group`) | 0.763 / 0.446 / 0.892 | 0.660 / 0.338 / 0.697 | 0.491 / 0.256 / 0.441 | 0.271 / 0.113 / 0.210 |
| JIST | reported, sequence | 0.770 / 0.544 / 0.892 | 0.656 / 0.492 / 0.697 | 0.463 / 0.236 / 0.441 | 0.268 / 0.082 / 0.210 |
| JIST | all 5, path | 0.753 / 0.462 / 0.944 | 0.639 / 0.349 / 0.744 | 0.496 / 0.205 / 0.467 | 0.280 / 0.082 / 0.226 |
| JIST | all 5, sequence | 0.784 / 0.574 / 0.944 | 0.671 / 0.462 / 0.744 | 0.487 / 0.297 / 0.467 | 0.281 / 0.103 / 0.226 |
| JIST | benchmark `adaptseq-v2` | 0.774 / 0.533 / 0.979 | 0.661 / 0.503 / 0.754 | 0.496 / 0.318 / 0.487 | 0.258 / 0.082 / 0.226 |
| JIST | benchmark `frame-argmax` | 0.769 / 0.513 / 0.985 | 0.701 / 0.446 / 0.933 | 0.629 / 0.410 / 0.790 | 0.383 / 0.144 / 0.451 |
| CaseNet | reported, path (`seq2frame-group`) | 0.734 / 0.390 / 0.897 | 0.576 / 0.195 / 0.636 | 0.434 / 0.082 / 0.415 | 0.286 / 0.031 / 0.210 |
| CaseNet | reported, sequence | 0.771 / 0.472 / 0.897 | 0.624 / 0.318 / 0.636 | 0.464 / 0.205 / 0.415 | 0.290 / 0.010 / 0.210 |
| CaseNet | all 5, path | 0.711 / 0.415 / 0.954 | 0.584 / 0.195 / 0.718 | 0.458 / 0.092 / 0.477 | 0.287 / 0.031 / 0.226 |
| CaseNet | all 5, sequence | 0.748 / 0.503 / 0.954 | 0.616 / 0.338 / 0.718 | 0.472 / 0.267 / 0.477 | 0.294 / 0.010 / 0.226 |
| CaseNet | benchmark `adaptseq-v2` | 0.732 / 0.574 / 0.974 | 0.603 / 0.379 / 0.728 | 0.471 / 0.267 / 0.482 | 0.291 / 0.062 / 0.231 |
| CaseNet | benchmark `frame-argmax` | 0.727 / 0.554 / 0.979 | 0.653 / 0.410 / 0.923 | 0.576 / 0.349 / 0.769 | 0.404 / 0.185 / 0.446 |

- **Score:** ranking by sequence similarity instead of the path score raises
  recall at 95% precision at `n_seq` 5-15 (JIST at 10: 0.338 to 0.492; CaseNet:
  0.195 to 0.318). The detections are the same, so max recall does not change.
  At `n_seq` 30, recall at 95% precision rests on a few loops and moves both ways.
- **One candidate per query:** keeping all 5 raises max recall (JIST at 10:
  0.697 to 0.744; CaseNet: 0.636 to 0.718). When the path score picks a wrong
  candidate, the right one can still count.
- **Both changes:** with both, seq2frame is within the noise of the
  benchmark's `adaptseq-v2`, the same frames under the benchmark's rule. The
  only remaining difference is the top-5 limit against every pair above the
  threshold.
- **Reported frame:** the rest of the gap to `frame-argmax`, mostly max recall
  at larger `n_seq`, comes from reporting the walk's end at the query's last
  image. `frame-argmax` reports the best-matching query frame anywhere in the
  group, and a ground-truth loop counts only when a detection lands within 1 s
  of it.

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
