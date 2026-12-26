# JIST Frame Refinement and VPR Evaluation

For the current inter-robot figures and the ±5 s scoring rule, see
[pose-pair recall](PAIR_RECALL.md). The experiments below document
the earlier protocols and the replay inputs used for rescoring.

This note describes the frame-selection refinements used by
`jist_mixvpr_recall_example` (`frame-argmax` and `adaptseq-v2`), how they
differ from the other benchmark variants, and how they are scored. Both
refinements deliberately report exactly one image pair for each matched pair of
sequences.

## Sequence construction

For each dataset, the benchmark first keeps every `n_skip`-th image. It then
forms non-overlapping logical groups of `n_seq` retained images. Groups never
cross dataset boundaries.

The JIST TensorRT engine has a fixed input length, `T` (currently 5). When a
logical group contains more than `T` images, the benchmark selects `T` uniformly
spaced offsets:

```text
offset(t) = round(t * (n_seq - 1) / (T - 1)),  t = 0, ..., T - 1
```

This always includes the first and last image. JIST processes those images once
and returns:

- one L2-normalized 512-D sequence descriptor, and
- `T` L2-normalized 512-D per-image descriptors from the model's internal
  image branch.

MixVPR uses its ResNet-50, 512-D descriptor on the final image of each logical
group for the grouped baseline. SALAD likewise processes the final image, using
its DINOv2-B/14 compact 544-D descriptor.

## Retrieval and argmax refinement

JIST retrieval is still controlled by the sequence descriptor. For a pair of
logical sequences `A` and `B`, the retrieval score is cosine similarity:

```text
sequence_score(A, B) = dot(sequence_descriptor(A), sequence_descriptor(B))
```

The pair is discarded when this score is below the active JIST threshold. For
every retained pair, frame refinement constructs the complete `T x T`
similarity matrix from the per-image descriptors:

```text
frame_score(i, j) = dot(frame_descriptor(A, i), frame_descriptor(B, j))
(i*, j*) = argmax frame_score(i, j)
```

The detection is then assigned to image `i*` in sequence `A` and image `j*` in
sequence `B`. Their timestamps, poses, and file paths replace the two sequence
endpoints for evaluation and optional geometric verification.

The frame score does **not** replace or modify the sequence retrieval score.
Threshold sweeps continue to filter on `sequence_score`; argmax only chooses
which single frame pair represents an accepted sequence match. Consequently,
the unrefined and refined JIST variants have the same number of retrieval
detections at a given threshold, but their correctness and geometric-
verification outcomes can differ.

The implementation is intentionally simple and deterministic:

- it evaluates all `T^2` frame pairs;
- it chooses one global maximum, with the first maximum winning ties;
- it does not enforce diagonal motion, monotonic alignment, or a temporal
  offset shared with neighboring sequence matches; and
- it never returns multiple frames from either sequence.

This makes `frame-argmax` an isolated test of whether JIST's per-image
descriptors can recover a better representative frame without changing the
sequence-level retriever.

## AdaptSeq-V2 alignment refinement

`adaptseq-v2` ports the sequence-to-frame matcher of CaseVPR
(`seq_desc_adaptseq_v2` in `thirdparty/CaseVPR/src/casevpr/backend.py`) to
JIST. JIST's per-image descriptors come from its image branch before sequence
pooling, so frames of different groups can be compared directly.

For an accepted pair, the later sequence `B` is the query and the earlier
sequence `A` the reference. The query's `T` JIST frames are the columns. The
rows are the JIST frames of `A`'s whole dataset in time order, so the
alignment can continue into the groups before and after `A`. With
`D = 1 - frame_score`:

1. Start at the minimum of `D` over `A`'s `T` rows and all `T` columns. This is
   the `frame-argmax` pair.
2. Walk to later columns. At column `j + 1`, take the row with the smallest
   `D` among `aligned(j), ..., aligned(j) + KK - 1`, so the reference frame
   stays or moves forward by up to `KK - 1` frames per query frame. `KK` is
   `--adaptseq-kk` (4, CaseVPR's default `matching_KK`).
3. Report the query's last frame and the reference frame aligned to it, as
   CaseVPR reports the database frame matched to the current frame.

Rows are limited to `A`'s dataset and, for same-dataset pairs, to frames at
least `--min-time-separation` older than the query's last frame, so the
reported pair always satisfies the temporal exclusion.

Differences from CaseVPR:

- CaseVPR re-ranks its top-K (5) sequence candidates by the summed `D` along
  the whole path and thresholds on that sum. Here every pair above the
  sequence-score threshold is a detection, as for the other JIST variants, so
  detection counts equal those of `frame-argmax`. The path only chooses the
  reported pair, and the backward half of CaseVPR's path, which cannot change
  the last column, is not computed.
- CaseVPR's rows and columns are consecutive frames. Here they are JIST's `T`
  input frames per group, uniformly subsampled when `n_seq > T`, and the
  spacing shrinks to one retained image between the last frame of a group and
  the first of the next.

Unlike `frame-argmax`, which can report any of the query's `T` frames,
`adaptseq-v2` always reports the query's last frame, as `last-frame` does. It
differs from `last-frame` only in which reference frame it reports.

## Benchmark variants

| CSV mode | Retrieval descriptor | Reported image pair |
| --- | --- | --- |
| `JIST,last-frame` | JIST sequence descriptor | Last image in each logical group |
| `JIST,frame-argmax` | JIST sequence descriptor | Highest-similarity pair among JIST's `T x T` per-image descriptors |
| `JIST,adaptseq-v2` | JIST sequence descriptor | Last query image and the reference image AdaptSeq-V2 aligns to it |
| `MixVPR,last-frame` | MixVPR descriptor | Last image in each logical group |
| `SALAD,last-frame` | SALAD descriptor | Last image in each logical group |
| `MixVPR,every-frame` | MixVPR descriptor | Every retained `n_skip` image independently (`n_seq=0`) |
| `CaseVPR,seq2frame` | CaseVPR sequence descriptor (official Python pipeline) | AdaptSeq-V2 frame match for every retained image (`n_seq=0`) |

`n_seq=0` holds per-image references. `MixVPR,every-frame` does not construct
JIST sequences or load the JIST engine. It measures the best-case framewise
coverage available at the chosen `n_skip`, at substantially higher pair-search
and optional verification cost. `CaseVPR,seq2frame` is CaseVPR's own
hierarchical sequence-to-frame retrieval, run in Python and merged into the
consolidated CSV. It has no verification stage. See
[CASEVPR_BASELINE.md](CASEVPR_BASELINE.md).

## Ground truth and metrics

Ground-truth loops are extracted from trajectories before any VPR model runs.
The default ground-sequence configuration samples the trajectories every 1 s
and creates a loop query when an earlier pose is within 5 m and 30 degrees of
yaw. Same-run references must be at least 30 s old; cross-run references do not
need that exclusion. Thus the GT loop inventory is identical across JIST,
both refined JIST variants, MixVPR, SALAD, and all values of `n_seq`.

For precision, a selected detection is correct when its two selected poses pass
the same translation, yaw, and same-run temporal-separation rules. For recall,
each method-independent GT loop is detected when a predicted pair with matching
dataset endpoints is assigned close enough in time to one of its valid
query/reference pairs. In the PR sweep, the assignment tolerance is the GT
sample period (1 s by default).

The fixed-threshold report also contains `JIST,temporal-any`. That is a separate
evaluation rule: it credits an unrefined JIST detection when its sequence
endpoints lie within `--temporal-match-tolerance` (5 s by default) of a GT loop.
It does not select a concrete image pair and is not the argmax refinement used
in the PR curves.

Scope-aware PR CSVs contain pooled (`all`), same-dataset (`intra`), and
cross-dataset (`inter`) rows. Intra-dataset GT applies the configured temporal
exclusion. Inter-dataset GT does not compare wall-clock timestamps between
datasets; dataset ordering is used only to represent each cross-dataset pair
once.

## Optional geometric verification

With `--verification`, the selected image pair from each variant is passed to:

1. XFeat local feature extraction,
2. LightGlue matching, and
3. fundamental-matrix RANSAC filtering.

This stage can only remove retrieval detections. For `frame-argmax` and
`adaptseq-v2`, it verifies the two selected images rather than the
sequence-ending images. Without
`--verification`, none of the XFeat, LightGlue, or RANSAC engines are loaded.

## Running the curves

Run the grouped, verification-off sweep:

```bash
python3 python/plot_jist_mixvpr_pr.py
```

The default PR ranges are 0.4-0.99 for JIST, 0.4-0.9 for MixVPR, and 0.0-0.95
for SALAD. The lower bounds are intentionally below the useful operating
regions so each curve includes its low-precision tail.

Append the framewise MixVPR reference without geometric verification:

```bash
python3 python/plot_jist_mixvpr_pr.py --n-seq 0 --jobs 1 --append
```

Add the CaseVPR sequence-to-frame reference (pixi `casevpr` environment):

```bash
pixi run -e casevpr python python/eval_casevpr_seq2frame.py \
  --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv
```

The grouped panels show only methods that run once per group, so these two
per-image references are drawn only in an `n_seq=0` panel. For a per-group
CaseVPR curve and the network x matching-strategy comparison, see
`docs/CASEVPR_BASELINE.md` (`--group-queries`, `--network jist`, and
`--casevpr-backbone-engine` / `--casevpr-encoder-engine` here, which put CaseNet
through the same retrieval and refinements as JIST).

Regenerate and display the consolidated figure without rerunning inference:

```bash
python3 python/plot_jist_mixvpr_pr.py --plot-only --show
```

For a server-side verified framewise run, use a separate verified output set:

```bash
python3 python/plot_jist_mixvpr_pr.py --verification
python3 python/plot_jist_mixvpr_pr.py --verification --n-seq 0 --jobs 1 --append
```

The framewise verified run may be very expensive because every detection above
the minimum MixVPR threshold is sent to geometric verification.

## Recall against communication

`plot_recall_vs_communication.py` plots inter-robot recall against loop-closure
communication over the retrieval threshold. It needs sweeps with
`--best-match-per-robot`, which applies the SLAM loop-closure module's
candidate rule. Every query (a group, or an image at `n_seq = 0`) is searched
in each robot's database, and only its best match there becomes a
verification candidate, if it reaches the threshold. `predicted_positives`
then counts verification requests. `--threshold-count 60` puts 0.8 on the JIST
threshold grid.

```bash
for root in campus graco; do  # add the Campus flags from CAMPUS_VPR_EVALUATION.md
  python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/$root --n-seq 5 10 15 \
    --best-match-per-robot --threshold-count 60 --output-dir output/comm_$root
  python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/$root --n-seq 0 --append \
    --best-match-per-robot --threshold-count 60 --output-dir output/comm_$root
done
python3 python/plot_recall_vs_communication.py --dataset Campus=output/comm_campus \
  --dataset GrAco=output/comm_graco --output output/recall_vs_communication/recall_vs_communication_campus_graco
```

Communication is the bytes received by all robots, as in Table III of the
paper:

- **Descriptors:** each query descriptor (8 + 4 x 512 bytes) is received by
  the robots with a lower id. SB-SLAM's `DistributedLoopClosure` subscribes
  only to the descriptors of higher-id robots, and the lower-id robot of a pair
  searches in both directions, so a descriptor of robot k is received k times,
  about (R - 1) / 2 on average, not R - 1.
- **Verification:** one VLC frame per inter-robot candidate.
- **Refinement (Ours only):** one frame-descriptor bundle per candidate.

The SLAM also searches each keyframe once, when it arrives, against what the
other robots have sent so far (the MAES runner starts all bags together). An
inter-robot pair is therefore compared once, by its later group. Without
`--causal` (benchmark `--pr-causal`), the sweep searches every query against
the other robot's whole database, so a revisit is a candidate from both sides
and the candidate count is about twice the SLAM's. On the SB-SLAM Campus
recordings (see the PnP section below), the causal sweep of per-keyframe
MixVPR at 0.4 counts 627 candidates and 26.7 MB. The SLAM's own `lcd_log.csv`
counts 695 and 28.6 MB (7.15 MB descriptors, 21.4 MB VLC frames). The old
count (R - 1 receivers, both sides) gave 55 MB. **The image-level figures and
tables in this section and the next predate this and use the old count: their
megabytes are about twice the SLAM's, and need sweeps rerun with
`--causal`.** The recall changes little (81.5 against 83.8 % in that test),
because a revisit is still found from its later side.

The per-candidate payloads are the means measured in the Campus SLAM runs
behind Table III (`lcd_log.csv`), whose summed bytes reproduce the table.
These are VLC frames of 31.4 KB for MixVPR, 34.9 KB for JIST and 37.8 KB for
Ours, plus an 8.3 KB refinement bundle for Ours. Intra-robot candidates cost
nothing and are left out, for recall as well.

Recall is unverified unless `--verified NAME=DIR` names a sweep of the same
dataset run with `--verification` as well. Recall is then the recall after
geometric verification, while the communication still comes from the
unverified sweep, because every candidate is sent before it is verified (a
verified CSV's `predicted_positives` counts only the accepted ones).

```bash
python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/$root --n-seq 5 10 15 \
  --best-match-per-robot --threshold-count 60 --verification --output-dir output/comm_${root}_verified
python3 python/plot_recall_vs_communication.py --dataset Campus=output/comm_campus \
  --dataset GrAco=output/comm_graco --verified Campus=output/comm_campus_verified \
  --verified GrAco=output/comm_graco_verified \
  --output output/recall_vs_communication/recall_vs_communication_verified_campus_graco
```

The benchmark keeps every 5th image, about 3.5 times as many queries as the
SLAM keyframe sequences. The megabyte values are therefore higher than in
Table III; the ratios between methods are what carry over.

### What the 2D verification does and does not show

The benchmark's verification is 2D only: LighterGlue matches and a
fundamental-matrix RANSAC (at least 20 matches, 15 inliers within 2 px and an
inlier ratio of 0.25). The SLAM (Kimera-Multi-LCD, Campus config) runs a
5-point RANSAC that hardly filters (`ransac_inlier_percentage_mono: 0.01`) and
then EPnP RANSAC against the VIO landmarks in both directions, each with at
least 10 inliers. The PnP stage needs depth, so the benchmark has no
equivalent of it.

On the best-match-per-robot sweeps at the Table III thresholds, the 2D check
keeps 88-100 % of the candidates whose frame pair is a ground-truth loop, for
every method and `n_seq`. Verified recall is therefore within 1.5 points of
the unverified recall on Campus and within 3.6 points on GrAco. The check also
keeps 57-92 % of the wrong pairs on Campus, whose lower image half is paving
seen from the same height, against 12-52 % on GrAco. GV/PR is 83-99 % on
Campus, against 42-55 % in the SLAM runs of Table III, so the verified recall
of this benchmark does not reproduce the verification benefit of Table III.

### Frame pairs against sequence length

`plot_verification_vs_sequence_length.py` reads the same sweeps (unverified and
verified, `n_seq` 5, 10, 15, 20 and 30) and plots, at the Table III
thresholds, the communication, the share of candidates whose frame pair is a
ground-truth loop (the unverified precision of the reported pair) and the
recall after 2D verification. JIST and Ours share the candidates, so the
middle panel isolates the frame selection and does not depend on the verifier.

```bash
python3 python/plot_verification_vs_sequence_length.py \
  --dataset Campus=output/comm_campus --dataset GrAco=output/comm_graco \
  --verified Campus=output/comm_campus_verified --verified GrAco=output/comm_graco_verified
```

Share of candidates whose frame pair is a ground-truth loop (inter-robot, JIST
and Ours at 0.8; MixVPR at 0.4 for reference):

| `n_seq` | Campus JIST | Campus Ours | Campus MixVPR | GrAco JIST | GrAco Ours | GrAco MixVPR |
|---|---|---|---|---|---|---|
| 5  | 84.7 | 85.4 | 69.3 | 61.2 | 61.6 | 10.5 |
| 10 | 81.1 | 84.3 | 69.8 | 49.8 | 55.2 | 11.3 |
| 15 | 76.5 | 82.6 | 71.5 | 41.6 | 51.1 | 11.2 |
| 20 | 69.9 | 82.1 | 72.8 | 30.8 | 45.1 | 12.0 |
| 30 | 65.0 | 79.2 | 72.4 | 19.5 | 36.1 | 12.1 |

At `n_seq = 5` the last frames are as good as the refined pair. From
`n_seq = 10` JIST's last-frame pairs degrade, by 3-5 points at 10 and by 14-17
points at 30, while the refined pairs lose 6 (Campus) and 26 (GrAco) points
over the whole range. MixVPR retrieves the frame it verifies and stays flat.
Recall after 2D verification follows: Ours is above JIST from `n_seq = 15` on
Campus (66.2 / 62.9 % at 15, 41.7 / 31.3 % at 30) and from 10 on GrAco
(53.9 / 39.4 % at 15, 33.7 / 16.1 % at 30).

### Recall window: +/-1 s against the paper's 5 s rule

Ground-truth loops are sampled every `--gt-sample-period` (1 s) along each
trajectory, independently of the groups. A correct detection credits the
loops within `--recall-tolerance` seconds of its reported frames, at both
ends. The default is the sample period, so each detection credits about two
seconds of ground truth. Recall then mostly measures how densely the queries
are spread in time. It falls steeply with `n_seq` for every method (Campus
MixVPR from 92.7 % at `n_seq = 5` to 32.1 % at 30), and it depends on where
the reported frames lie. JIST's last frames are evenly spaced, while refined
frames of neighbouring groups can fall side by side and credit the same
seconds. Ours can therefore have more correct pairs and a lower recall
(Campus `n_seq = 10`: 1913 against 1841 correct, 79.9 % against 82.6 %).

The SLAM evaluation of the paper credits a loop detected within 5 s, so the
figures for the paper use `--recall-tolerance 5`:

```bash
python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/$root --n-seq 5 10 15 20 30 \
  --best-match-per-robot --threshold-count 60 --recall-tolerance 5 --output-dir output/comm_${root}_t5
python3 python/plot_jist_mixvpr_pr.py --dataset-root /data/$root --n-seq 0 --append \
  --best-match-per-robot --threshold-count 60 --recall-tolerance 5 --output-dir output/comm_${root}_t5
python3 python/plot_recall_vs_communication.py --dataset Campus=output/comm_campus_t5 \
  --dataset GrAco=output/comm_graco_t5 --recall-min auto \
  --output output/recall_vs_communication/recall_vs_communication_5s_campus_graco
python3 python/plot_verification_vs_sequence_length.py --dataset Campus=output/comm_campus_t5 \
  --dataset GrAco=output/comm_graco_t5 --recall-min auto --output output/recall_vs_communication/sequence_length_5s
python3 python/plot_pr_grid.py --dataset Campus=output/comm_campus_t5_case --dataset GrAco=output/comm_graco_t5_case \
  --n-seq 5 10 15 20 30 --output output/pr_curves_5s/pr_curves_5s
python3 python/plot_pr_grid.py --dataset Campus=output/comm_campus_t1_case --dataset GrAco=output/comm_graco_t1_case \
  --n-seq 5 10 15 20 30 --recall-min 0 --output output/pr_curves_1s/pr_curves_1s
```

`plot_pr_grid.py` draws the standalone precision–recall plots for intra- and
inter-robot loops. Dots mark the operating thresholds, including 0.67 for
CaseVPR (CaseNet + AdaptSeq-V2). Guides mark 90% recall and 50% precision.
The 5 s plots use `--recall-min auto` per dataset row and the 1 s plots
keep the full 0–100% range. The `*_t5_case` and `*_t1_case` sweeps repeat the
`comm_*_t5` and `comm_*` sweeps above with `--casevpr-backbone-engine
onnx_model/trt/casevpr_322_backbone_fp16.engine --casevpr-encoder-engine
onnx_model/trt/casevpr_322_encoder_fp32.engine` and `--recall-tolerance 5` or
`1`; every other curve is identical to those sweeps, and `n_seq = 0` is copied
from them. MixVPR's curves end at its operating point because 0.4 is the lowest
MixVPR threshold of these sweeps.

The top row of the paper's Fig. 3 keeps every pair above the threshold (no
`--pr-best-match-per-robot`). `output/pr_all_{campus,graco}_t{1,5}` repeat the
`*_case` sweeps with that rule (and `n_seq = 0` without the CaseVPR engines);
the 1 s run reproduces `campus_pr` and `jist_mixvpr_pr` at every shared
threshold. Draw them with `--recall-min 0`:

```bash
python3 python/plot_pr_grid.py --dataset Campus=output/pr_all_campus_t1 --dataset GrAco=output/pr_all_graco_t1 \
  --n-seq 5 10 15 20 30 --recall-min 0 --output output/pr_curves_all_1s/pr_curves_all_1s
```

The rule decides how much recall the refinement gains. JIST and Ours share
every candidate; only the reported frame pair differs. With every pair kept,
a query sequence matches several consecutive sequences of the other robot:
JIST reports the same (last) query frame for all of them, while Ours reports
the argmax frame of each, which spreads over the query sequence and credits
more 1 s ground-truth samples once a sequence spans more than the window
(GrAco `n_seq = 15`: Ours 71.3 % against 41-45 %). With one candidate per
query and robot (the SLAM's rule) that spread is gone (55.4 % against
38-41 %), and a 5 s window lets every method's single frame cover most of a
short sequence (every pair, 5 s: 97.9 % against 91-98 %). Ours keeps a higher
precision than JIST under every rule.

The CaseVPR curve of these sweeps is CaseNet in the benchmark's pipeline
(`CaseVPR,adaptseq-v2`), not CaseVPR's own decision rule. The official
seq2frame rule (top 5 sequences, keep the one with the best AdaptSeq-V2 path
score, threshold that score; one detection per query and reference robot,
each dataset pair once) is run separately with `eval_casevpr_seq2frame.py`
(`docs/CASEVPR_BASELINE.md`), scored at both windows with its
`--recall-tolerance`:

- `output/casevpr_group_{campus,graco}_t{1,5}`: one CaseNet run and one query
  per group (`--implementation tensorrt --n-seq N --group-queries`, the C++
  port; the Python code has no per-group mode). The 5 s directories rescore
  the 1 s detections with `--score-only --recall-tolerance 5`.
- `output/casevpr_image_{campus,graco}_t{1,5}`: CaseVPR's native mode, every
  image a query. GrAco rescores the official Python detections of
  `output/graco_casevpr`; Campus runs the C++ port with the FP32 backbone
  (`onnx_model/trt/casevpr_322_backbone_fp32.engine`, which reproduces the
  Python PR rows on GrAco), since the Python feature caches would need about
  8 GB.

The ground-truth loops of all four are identical to the `pr_all_*` sweeps.
`plot_pr_grid.py --casevpr-group-dir/--casevpr-image-dir NAME=DIR` adds them;
with `--hide-casevpr-pipeline` the per-group seq2frame curve becomes the solid
CaseVPR curve and the per-image run (if given) a dashed reference.

These official curves do not share the other methods' candidate rule:
seq2frame keeps at most one match per query group and reference robot, and its
inter search runs one way (dataset `j` queries dataset `i < j`), while the
other methods keep every pair above the threshold (`pr_all_*`) or the best
match from both robots' queries (`comm_*_case`, no `--pr-causal`). The
rebuttal's PR figures therefore use CaseNet + AdaptSeq-V2 in the benchmark's
pipeline (`CaseVPR,adaptseq-v2`), which follows each figure's rule:
`ral-round1/figures/pr_curves_1s.pdf` is `output/pr_curves_all_1s/pr_curves_all_1s_noref_10to30`
(the same plot with `--hide-reference`, which drops the per-image MixVPR curve, and
`--n-seq 10 15 20 30`) and `pr_curves_5s.pdf` is `output/pr_curves_5s/pr_curves_5s` (commands above).
The official versions are kept for reference:

```bash
for t in 1 5; do
  python3 python/plot_pr_grid.py --dataset Campus=output/pr_all_campus_t$t --dataset GrAco=output/pr_all_graco_t$t \
    --casevpr-group-dir Campus=output/casevpr_group_campus_t$t --casevpr-group-dir GrAco=output/casevpr_group_graco_t$t \
    --hide-casevpr-pipeline --recall-min 0 --output output/pr_curves_all_${t}s/pr_curves_all_${t}s_seq2frame
done
python3 python/plot_pr_grid.py --dataset Campus=output/comm_campus_t5_case --dataset GrAco=output/comm_graco_t5_case \
  --casevpr-group-dir Campus=output/casevpr_group_campus_t5 --casevpr-group-dir GrAco=output/casevpr_group_graco_t5 \
  --hide-casevpr-pipeline --output output/pr_curves_5s/pr_curves_5s_seq2frame
```

seq2frame reaches a lower maximum recall than CaseNet in the benchmark's
pipeline at every `n_seq`, so the `adaptseq-v2` curve favours CaseVPR. Max recall (%), every pair:

| Window | Dataset | `n_seq` | Ours | JIST | CaseNet + AdaptSeq-V2 | CaseVPR seq2frame | CaseVPR, every image |
|---|---|---|---|---|---|---|---|
| 1 s | Campus | 15 | 89.6 | 74.2 | 74.2 | 66.1 | 93.0 |
| 1 s | Campus | 30 | 63.4 | 36.1 | 37.2 | 33.6 | 93.0 |
| 1 s | GrAco | 15 | 79.0 | 45.6 | 48.2 | 41.5 | 89.2 |
| 1 s | GrAco | 30 | 45.1 | 19.0 | 23.1 | 21.0 | 89.2 |
| 5 s | Campus | 15 | 99.4 | 98.8 | 98.6 | 93.1 | 96.4 |
| 5 s | GrAco | 15 | 98.5 | 94.9 | 99.0 | 91.3 | 95.4 |
| 5 s | GrAco | 30 | 88.7 | 75.9 | 90.3 | 83.1 | 95.4 |

AdaptSeq-V2 itself picks frame pairs about as well as the argmax. In the
benchmark's pipeline (same candidates, sequence threshold), the precision at
the operating threshold only depends on the reported pair, and AdaptSeq-V2 and
the argmax are within 2 points for both networks (JIST at 0.8, Campus
`n_seq = 30`: last frame 41 %, AdaptSeq-V2 61 %, argmax 62 %; GrAco
`n_seq = 15`: 12, 22 and 22 %). Its 1 s recall stays near the last frame's
because its path always ends at the query's last frame, so only the reference
frame moves; under 5 s the two refinements are close (every pair, `n_seq = 30`,
area under the curve: Campus 89 against 84 %, GrAco 68 against 72 %, JIST).
In the official per-group seq2frame detections (`casevpr_group_*_t1`, every
threshold), the query frame is the group's last image every time, while the
reference frame is another image in 79-85 % of the detections, spread over all
five positions. In the best-match dumps (`comm_*_t1_case/detections_nseq_*.csv`)
at the operating thresholds, CaseNet + AdaptSeq-V2 reports a reference frame
other than the last in 70-86 % and one after the retrieved group in 18-29 %;
Ours moves both frames (77-84 % not last on each side) and never leaves the
retrieved pair.

`--report-pair path-best` (`eval_casevpr_seq2frame.py` and
`casevpr_seq2frame_example`, with `--n-seq`) lets CaseVPR move both ends: it
keeps seq2frame's candidates, winning path and score, and reports the pair on
the path with the smallest cosine distance instead of the pair at the query's
last frame (intra pairs must still be `--min-time-separation` apart). Runs:
`output/casevpr_group_pathbest_{campus,graco}_t{1,5}` (mode
`seq2frame-group-path-best`), drawn with `plot_pr_grid.py
--casevpr-path-best-dir NAME=DIR` in `output/pr_curves_all_{1,5}s/*_pathbest`.
It reports a few more true-loop pairs (Campus `n_seq = 30`: 465 against 429),
but 1 s max recall moves by -6 to +6 points (Campus 86.3 -> 79.8 % at
`n_seq = 10`, 33.6 -> 37.0 % at 30; GrAco 41.5 -> 47.2 % at 15) and stays far
below Ours (GrAco `n_seq = 15`, best match per robot: 60.5 %). seq2frame makes
one decision per query group and reference robot, so moving its query frame
only shifts which ground-truth samples that one detection can credit. Where a
group spans less than the 2 s window (Campus `n_seq` 10 and 15: 1.7 and 2.5 s,
retained images 0.166 s apart; GrAco 0.25 s apart), the last frames already tile
the query trajectory evenly and moving them opens gaps.

Both plotters read the window from the run logs and put it in the axis
labels. Under the 5 s rule every method sits between about 88 and 100 % at
these thresholds, so `--recall-min auto` starts each dataset row's recall axis
5 points under its lowest operating point or plateau, rounded down to 10 (80 %
for Campus, 80 or 60 % for GrAco depending on the `n_seq` range), and the
recall-vs-communication plot starts its x axis just before the first point
above that floor. Under the 5 s rule, at the Table III thresholds (MB / inter recall):

| Dataset | `n_seq` | MixVPR | JIST | Ours |
|---|---|---|---|---|
| Campus | 5  | 261 / 96.2 | 216 / 93.7 | 264 / 94.1 |
| Campus | 10 | 126 / 95.3 | 112 / 92.2 | 138 / 93.3 |
| Campus | 15 | 81 / 95.1  | 77 / 92.0  | 95 / 93.0  |
| Campus | 20 | 58 / 93.2  | 60 / 90.3  | 74 / 93.2  |
| Campus | 30 | 38 / 89.3  | 43 / 87.8  | 53 / 91.7  |
| GrAco  | 5  | 110 / 97.9 | 36 / 97.4  | 41 / 97.4  |
| GrAco  | 10 | 50 / 98.4  | 19 / 96.4  | 23 / 96.4  |
| GrAco  | 15 | 31 / 90.7  | 14 / 92.7  | 17 / 96.9  |
| GrAco  | 20 | 21 / 89.1  | 11 / 82.4  | 13 / 91.7  |
| GrAco  | 30 | 13 / 71.0  | 9 / 66.8   | 11 / 82.9  |

MixVPR on every image reaches 98.0 % (Campus, 1364 MB) and 100 % (GrAco,
657 MB). On the same candidates Ours never falls below JIST, and the gap grows
with `n_seq`. JIST alone stays below MixVPR on Campus at every length. Ours
matches or passes MixVPR from `n_seq = 15` on GrAco and from 20 on Campus. The
inter-robot ground truth is small: about 54 revisit events on Campus and 12 on
GrAco.

## PnP verification replayed from SB-SLAM recordings

The benchmark's `--verification` is a 2D check. SB-SLAM's loop closure goes
further: LighterGlue matching, then 5-point mono RANSAC on the bearing vectors,
then EPnP RANSAC that needs at least 10 inliers (Kimera-Multi-LCD,
`stereo_verification_method: opengv_pnp`, `visual_loopclosure_Campus.yaml`:
3 px at `avg_focal_length` 617). Launched with `record_lcd_dataset:=true`,
every SB-SLAM VIO node writes `<log_output_path>/<robot>/vio/lcd_dataset.rrd`
(Kimera-VIO-ROS2's `LcdDatasetRecorder`): each LCD keyframe exactly as the
loop-closure node receives it (XFeat keypoints, fp16 descriptors, bearing
vectors, stereo depths, `T_base_cam`), plus its image, odometry pose and MixVPR
descriptor. Three tools replay the SLAM's check offline on any candidate:

- `python/export_lcd_dataset_frames.py` (Rerun 0.45 Python and Kimera-VIO-ROS2's
  `scripts/lcd_dataset.py`, so it runs where those are installed) writes each
  robot's keyframes to `<name>.lcdf`, and with `--images-dir` the keyframe
  images in the benchmark's dataset layout.
- `examples/lcd_pnp_verification_example` (TensorRT; OpenGV optional with
  `-Dopengv_DIR=<prefix>/lib/cmake/opengv-1.0`, which gives the SLAM's exact
  RANSAC; OpenCV otherwise) runs LighterGlue on the GPU, then the 2D check, mono
  RANSAC and PnP on a thread pool, for pairs given by keyframe id or stamp.
- `python/eval_lcd_pnp_verification.py`: `pairs` turns `--pr-detections-csv`
  dumps into replay pairs, `score` computes recall and precision unverified,
  after the 2D check on the keyframe features and after PnP, with the
  communication of `plot_recall_vs_communication.py`, and draws
  `recall_vs_communication_pnp.png` and `pnp_vs_sequence_length.png`
  (`--page-width INCHES` also writes `*_page` versions laid out for that text
  width, `--no-reference-in-communication` leaves the per-keyframe MixVPR out
  of the recall-vs-communication figure). `online-pairs` and `online-compare` check the replay against the online
  verifications (`lcd_geometric_verification_timing.csv`).

OpenGV's `Epnp::qr_solve` keeps its work buffers in function-level statics,
so EPnP is not thread-safe. Online this is harmless, because each robot runs
its own verifier, but the replay's RANSAC thread pool overwrote buffers across
threads: results changed from run to run, and a 100k-pair replay crashed. Build
OpenGV for the replay with those two statics declared `thread_local` in
`src/absolute_pose/modules/Epnp.cpp`, which changes no arithmetic
(`/data/campus_lcd/opengv_install` is built that way from a patched copy,
`/data/campus_lcd/opengv_src`; the change is `patches/opengv-epnp-thread-local.patch`,
for SB-SLAM's OpenGV, `mikexyl/opengv` at `22b470b`: `git apply` it there), or pass `--threads 1`. All numbers below come
from that build, and repeated replays now give byte-identical output.

### Recordings and validation

Both recordings come from six-robot MAES Campus runs on 148
(`sb-slam-campus6-lcd-dataset`, MixVPR at 0.4). SB-SLAM passes one VIO keyframe
in 13 to loop closure, about one every 3.2 s:

| Recording (`maes_ws/build_logs/`) | MAES output | Keyframes | Local copies |
|---|---|---|---|
| `campus6_lcd_dataset` | `2026-12-09/23-04-00` | the 1452 loop-closure keyframes | `/data/campus_lcd/campus6`, `/data/campus_kf` |
| `campus6_lcd_dataset_all_keyframes` | `2026-12-10/06-17-10` | all 20,596 VIO keyframes (1453 flagged `loop_closure_input`) | `/data/campus_lcd/campus6_all`, `/data/campus_kf_all` |

Both runs verified 695 candidates online, and their `lcd_log.csv` files add up
to 28.6 MB of loop-closure traffic. The replay (OpenGV, local LighterGlue
engine `lg_320x224_dyn_min1_fp16.engine`) reproduces the online decisions:

| Run | Verified online / replay / both | Decision agreement | PnP inliers, shared loops (median) |
|---|---|---|---|
| Loop-closure keyframes | 211 / 216 / 195 | 94.7 % | 15 / 15 |
| All keyframes | 224 / 225 / 213 | 96.7 % | 15 / 15 |

Every disagreement sits at the 10-inlier bar (10 to 13 inliers on the accepted
side). LighterGlue counts differ by a median of 1 match, because the FP16
engine runs on a different GPU.

```bash
D=/data/campus_lcd/campus6_all
python3 python/eval_lcd_pnp_verification.py online-pairs --logs $D/logs/{hathor,sparkal1,sparkal2,thoth,acl_jackal,acl_jackal2} \
  --robot-names hathor sparkal1 sparkal2 thoth acl_jackal acl_jackal2 --output $D/online/pairs.csv
pixi run ./build/examples/lcd_pnp_verification_example --frames-dir $D --pairs $D/online/pairs.csv \
  --output $D/online/replay.csv --lighterglue-engine onnx_model/lg_320x224_dyn_min1_fp16.engine
python3 python/eval_lcd_pnp_verification.py online-compare --pairs $D/online/pairs.csv --replay $D/online/replay.csv
```

### Benchmark on every VIO keyframe

The benchmark runs on the keyframes themselves (`n_skip` 1, ground truth from
`/data/campus`), so its candidates are exact keyframe pairs, and `n_seq`
counts VIO keyframes as the SLAM does. At `n_seq = 13`, MixVPR last-frame is
the run's own configuration. It counts 749 candidates and 31.2 MB, against the
695 candidates and 28.6 MB that the SLAM measured. `n_seq = 0` is MixVPR on
every VIO keyframe. The MixVPR sweep runs from 0.9375 down to 0.2 (60
points, step 0.0125, so 0.4 is on the grid) to show its curves past the SLAM
threshold. Below 0.2 the every-keyframe sweep would hold most of the 200M
keyframe pairs in memory (6.8 GB peak at 0.2).

CaseVPR is CaseNet (`--casevpr-backbone-engine/--casevpr-encoder-engine`, run
once per group on JIST's 5 images) with CaseVPR's own frame alignment,
AdaptSeq-V2 (`CaseVPR,adaptseq-v2`), under the same SLAM candidate rule. The
sequence similarity picks the candidate, and the alignment picks the verified
frame pair. No SLAM run measured CaseNet's messages, so
`plot_recall_vs_communication.py` (`PAYLOADS`) scales them with the formulas
the SLAM counts with:

- a query descriptor is 8 + 4 x 10752 = 43,016 bytes, against 2,056 for JIST
  and MixVPR;
- AdaptSeq-V2 needs frame descriptors across robots, so each candidate carries
  a bundle like Ours', with the same mean frame count but 10752-D: 173 KB,
  against 8.3 KB. That is a lower bound, because the walk can also reach
  reference frames after the retrieved group;
- the VLC frame does not depend on the network, so it is Ours' measured mean.

No SLAM run fixes a CaseVPR threshold either. CaseNet's unverified precision
stays below JIST's at 0.8 even at 0.99, so the threshold is matched on
verification load instead: at the SLAM's 13 keyframes, CaseVPR at 0.67 sends
588 candidates, against 581 for JIST and Ours at 0.8. The same 0.67 applies at
every length, where it gives 0.8 to 1.1 times JIST's candidates.

SALAD (DINOv2, 544-D) runs like MixVPR, on the last keyframe of each group.
Its query descriptor is 8 + 4 x 544 = 2,184 bytes and its VLC frame JIST's
measured mean. Its threshold is matched the same way: 0.531 (on its sweep
grid, `--salad-threshold 0.531355932`) sends 577 candidates at 13 keyframes.
`jist_mixvpr_recall_example` dumps SALAD's detections since this run
(`comm_campus_allkf_t5_causal_salad`); its JIST, MixVPR and CaseVPR rows are
identical to those of the earlier `comm_campus_allkf_t5_causal_case`.

```bash
D=/data/campus_lcd/campus6_all S=output/comm_campus_allkf_t5_causal_salad
python export_lcd_dataset_frames.py --reader-dir <kimera_vio_ros>/scripts --output-dir campus6_all \
  --images-dir campus6_all_kf hathor=<recording>/hathor.rrd ...   # on 148
# copy campus6_all -> $D (and the run's distributed/<robot> logs -> $D/logs), campus6_all_kf ->
# /data/campus_kf_all, and link /data/campus/<robot>.txt there
for n in 0 5 10 13 15 20 30; do
  ./build/examples/jist_mixvpr_recall_example --dataset-root /data/campus_kf_all \
    --datasets acl_jackal acl_jackal2 hathor sparkal1 sparkal2 thoth --pose-max-dt 0.06 --skip-unposed-images \
    --jist-engine onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine \
    --mixvpr-engine onnx_model/trt/mixvpr_resnet50_512d_fp16.engine \
    --salad-engine onnx_model/trt/dino_salad_512_32_544d_fp16.engine \
    --n-skip 1 --n-seq $n --positive-distance 5 --positive-yaw-degrees 30 --min-time-separation 30 \
    --gt-sample-period 1 --temporal-match-tolerance 5 --recall-tolerance 5 --max-sequences 0 \
    --pr-threshold-count 60 --pr-jist-threshold-min 0.4 --pr-jist-threshold-max 0.99 \
    --pr-mixvpr-threshold-min 0.2 --pr-mixvpr-threshold-max 0.9375 \
    --pr-salad-threshold-min 0 --pr-salad-threshold-max 0.95 \
    --pr-best-match-per-robot --pr-causal --pr-curve-csv $S/pr_nseq_$n.csv \
    --casevpr-backbone-engine onnx_model/trt/casevpr_322_backbone_fp16.engine \
    --casevpr-encoder-engine onnx_model/trt/casevpr_322_encoder_fp32.engine \
    --gt-loops-csv $S/ground_truth_loops_nseq_$n.csv --pr-detections-csv $S/detections_nseq_$n.csv > $S/pr_nseq_$n.log
done
python3 python/eval_lcd_pnp_verification.py pairs --sweep $S --n-seq 0 5 10 13 15 20 30 --output $D/pairs_salad.csv
pixi run ./build/examples/lcd_pnp_verification_example --frames-dir $D --pairs $D/pairs_salad.csv \
  --output $D/verified_salad.csv --lighterglue-engine onnx_model/lg_320x224_dyn_min1_fp16.engine \
  --max-stamp-offset 0.001          # 264k pairs, about 23 min
pixi run -e casevpr python python/eval_lcd_pnp_verification.py score --sweep $S \
  --dataset-root /data/campus_kf_all --n-seq 0 5 10 13 15 20 30 --verified-csv $D/verified_salad.csv \
  --pairs-csv $D/pairs_salad.csv --casevpr-threshold 0.67 --salad-threshold 0.531355932 --plot-2d \
  --page-width 6.5 --no-reference-in-communication \
  --output-dir output/lcd_pnp_verification_all_keyframes
```

#### Campus plots for paper Fig. 3 and rebuttal Fig. 5

Run the same `score` command above with `--n-seq 0 10 15 20 30`,
`--output-dir output/lcd_pnp_verification_rebuttal` and without `--plot-2d`.
The bottom row of Fig. 3 and the communication curves in the rebuttal
use its traffic estimates and retrieval thresholds.
Rescore unverified and inlier recall with a ±1 s window at each endpoint.
The communication replay uses all VIO keyframes and causal inter-robot
candidate selection. The precision–recall plots use the same time window
and a different set of retrieval candidates.

```bash
pixi run -e casevpr python python/score_communication_inliers.py \
  --code-logs "$HOME/workspaces/kimera_noetic_ws/src/code-logs" \
  --recall-tolerance 1 --rotation-threshold 10
pixi run -e casevpr python python/plot_ieee_vpr.py --paper-only
pixi run -e casevpr python python/plot_ieee_vpr.py --communication-only --recall-tolerance 1
```

The paper uses `output/ieee_vpr/campus_vpr_1s.pdf` at one IEEE column width.
Its top row reads `output/pr_all_campus_t1` and its bottom row reads the
inlier sweep below. Columns correspond to 10, 20 and 30 keyframes.
The rebuttal retains separate figures with 15-keyframe panels and the
GrAco Ground precision–recall row.

`score_communication_inliers.py` reads the Campus sweep and `pairs_salad.csv`
and `verified_salad.csv` above. It reuses the body rotation fit from the R1.Q4
rotation sweep (4,580 nearby verified detections at the operating points for
15-keyframe Ours, MixVPR and CaseVPR plus every-keyframe MixVPR, ignoring lever
arms). It holds that fit fixed across all methods, lengths and thresholds.
The SLAM evaluator's `evaluate_loops_recall.tag_inliers` tests each PnP transform
against ground truth at the detected timestamps. Translation error must be at
most max(2 m, 10% of ground-truth separation) and full rotation error at most
10 degrees. The plots read the error limit from `rotation_threshold_deg`.
The CSV columns ending in `_30deg` and `_40deg` give the corresponding
comparisons at the same time tolerance.
Each ground-truth query counts once if an inlier matches both timestamps
within the chosen tolerance (1 s for these figures). The 5 m and 30-degree
heading limits define the 1,406 ground-truth queries.
The separate verification rate in R2.M5 divides
`inliers_within_gt_limits` by `true_candidates` among retrieved pairs satisfying
those limits.

`inlier_curves_1s.csv` and `inlier_operating_points_1s.csv` are saved alongside
the original scores. The solid communication curves use `pnp_inlier_recall`.
The rebuttal uses `output/ieee_vpr/recall_vs_communication_1s.pdf`.
Operating-point inlier recall (%) at ±1 s and 10 degrees is shown below.
Every-keyframe MixVPR reaches 63.5% at 511.5 MB.

| Keyframes | MixVPR | JIST | Ours | SALAD | CaseVPR |
|---|---:|---:|---:|---:|---:|
| 10 | 33.6 | 33.4 | 38.1 | 33.3 | 37.6 |
| 15 | 21.2 | 20.6 | 29.1 | 20.0 | 23.9 |
| 20 | 15.2 | 14.8 | 22.8 | 14.0 | 17.6 |
| 30 | 8.0 | 7.4 | 17.3 | 7.3 | 12.2 |

For the earlier comparison below, run the scorer and `--communication-only`
plot with `--recall-tolerance 5` and use `--rotation-threshold 30` in the scorer.
The ±5 s outputs are saved without
the `_1s` suffix. The separate R1.Q4 rotation sweep uses the same ±5 s window.
Every-keyframe MixVPR reaches 82.6% at 511.5 MB with this 30-degree limit.

| Keyframes | MixVPR | JIST | Ours | SALAD | CaseVPR |
|---|---:|---:|---:|---:|---:|
| 10 | 65.6 | 64.7 | 72.6 | 66.2 | 69.6 |
| 15 | 57.5 | 54.3 | 70.5 | 54.8 | 64.2 |
| 20 | 49.7 | 46.9 | 63.1 | 46.9 | 56.5 |
| 30 | 33.4 | 31.2 | 58.0 | 31.0 | 48.2 |

The R1.Q4 plots use the `plot_yaw_threshold.py` command below with
`--n-seq 15 --output-dir output/lcd_pnp_verification_rebuttal`.

#### Original replay results based on keyframe distance and heading

In the table and discussion below, PnP recall uses the distance and heading
of verified pairs without testing the estimated transform.

At the SLAM thresholds (JIST/Ours 0.8, MixVPR 0.4; SALAD 0.531, CaseVPR 0.67), +/-5 s,
inter-robot, communication as SB-SLAM counts it:

| `n_seq` | Variant | MB | Recall: unverified / 2D / PnP | Precision: unverified / PnP | True-loop candidates kept by PnP |
|---|---|---|---|---|---|
| 0  | MixVPR, every keyframe | 511.5 | 90.3 / 89.7 / 82.9 | 52.0 / 95.6 | 56.8 |
| 5  | MixVPR | 91.3 | 88.9 / 88.5 / 77.3 | 58.2 / 96.2 | 55.0 |
| 5  | SALAD  | 79.3 | 88.7 / 88.5 / 78.5 | 75.1 / 95.9 | 56.6 |
| 5  | JIST   | 64.4 | 84.9 / 83.3 / 74.2 | 82.7 / 97.4 | 63.0 |
| 5  | Ours   | 78.7 | 84.4 / 83.9 / 77.0 | 84.7 / 97.3 | 70.3 |
| 5  | CaseVPR | 718.1 | 86.5 / 86.1 / 77.4 | 86.0 / 97.2 | 60.2 |
| 10 | MixVPR | 42.7 | 86.1 / 85.5 / 67.0 | 61.6 / 96.1 | 49.9 |
| 10 | SALAD  | 37.2 | 83.3 / 82.5 / 67.5 | 75.7 / 97.2 | 53.6 |
| 10 | JIST   | 35.3 | 83.4 / 81.8 / 64.9 | 75.7 / 95.6 | 55.7 |
| 10 | Ours   | 43.4 | 84.9 / 84.2 / 73.3 | 81.2 / 95.9 | 67.9 |
| 10 | CaseVPR | 367.5 | 83.7 / 82.0 / 69.9 | 83.3 / 96.1 | 59.0 |
| 13 | MixVPR | 31.2 | 83.4 / 81.4 / 58.7 | 64.5 / 95.5 | 48.4 |
| 13 | SALAD  | 28.3 | 81.1 / 79.4 / 58.3 | 73.8 / 96.5 | 52.1 |
| 13 | JIST   | 28.0 | 79.6 / 78.0 / 56.5 | 71.8 / 95.6 | 51.8 |
| 13 | Ours   | 34.5 | 82.3 / 82.0 / 71.8 | 81.4 / 96.7 | 68.7 |
| 13 | CaseVPR | 285.2 | 82.2 / 80.9 / 68.1 | 82.0 / 96.9 | 58.9 |
| 15 | MixVPR | 26.9 | 83.1 / 80.4 / 58.7 | 61.5 / 92.9 | 49.1 |
| 15 | SALAD  | 23.9 | 83.4 / 81.0 / 55.1 | 77.0 / 94.8 | 49.6 |
| 15 | JIST   | 25.0 | 80.7 / 77.3 / 54.4 | 68.6 / 94.6 | 48.6 |
| 15 | Ours   | 30.9 | 82.2 / 81.5 / 71.8 | 79.8 / 96.9 | 67.1 |
| 15 | CaseVPR | 247.2 | 82.5 / 79.8 / 65.1 | 81.0 / 98.2 | 53.5 |
| 20 | MixVPR | 19.6 | 79.2 / 76.8 / 51.4 | 58.9 / 92.5 | 49.6 |
| 20 | SALAD  | 17.3 | 74.4 / 72.9 / 49.3 | 72.0 / 93.1 | 49.4 |
| 20 | JIST   | 19.9 | 74.2 / 71.1 / 48.6 | 60.5 / 93.6 | 50.6 |
| 20 | Ours   | 24.7 | 78.9 / 77.0 / 63.2 | 75.7 / 97.2 | 65.4 |
| 20 | CaseVPR | 188.4 | 80.7 / 78.8 / 57.6 | 79.3 / 97.2 | 54.6 |
| 30 | MixVPR | 11.4 | 64.8 / 61.8 / 35.8 | 60.9 / 95.1 | 49.0 |
| 30 | SALAD  | 10.5 | 58.6 / 55.2 / 33.2 | 67.0 / 89.5 | 50.7 |
| 30 | JIST   | 15.1 | 64.1 / 58.1 / 33.0 | 46.5 / 89.3 | 42.7 |
| 30 | Ours   | 18.9 | 73.5 / 72.3 / 59.2 | 69.5 / 95.7 | 66.0 |
| 30 | CaseVPR | 126.0 | 74.6 / 70.3 / 48.6 | 76.4 / 97.4 | 55.4 |

- **PnP is where sequence length costs recall.** Unverified, and after the 2D
  check (which keeps 84 to 98 % of the true-loop candidates), MixVPR, JIST
  and Ours stay within 6 points of each other up to `n_seq = 20`.
  After PnP, the last-frame variants fall behind as `n_seq` grows. The gap
  between unverified and PnP recall is 11 to 12 points at `n_seq = 5`, 18 to
  19 at 10, 23 to 25 at 13 and 29 to 31 at 30. For Ours the gap is 7, 12, 11
  and 14 points. The last frame of a long query rarely views the matched place
  closely enough for EPnP (PnP keeps 43 to 63 % of their true loops), while
  the refined pair passes it 65 to 70 % of the time at every length.
- **Verification degrades from `n_seq = 10` for the last-frame methods.** At
  5 keyframes, MixVPR and Ours tie after PnP (77 %). From 10 on, Ours leads
  JIST by 8 to 26 points and MixVPR by 6 to 23 points. At the run's own 13
  keyframes, Ours reaches 71.8 % against 58.7 % for MixVPR, with 3.3 MB more
  traffic. Ours' verified recall stays at 72 to 73 % from 10 to 15 keyframes.
- **Communication.** MixVPR on every keyframe reaches 82.9 % after PnP for
  511 MB; 100 MB of that is descriptor traffic alone. Ours gets 73 % at
  43 MB (`n_seq = 10`) and 72 % at 31 to 35 MB (13 to 15). Precision after PnP
  is 89 to 98 % for every variant.
- **CaseVPR.** At the same number of candidates, CaseNet retrieves as well as
  JIST with our refinement: unverified recall is within about 2 points of Ours at
  every length, and unverified precision is 1 to 7 points higher. Its AdaptSeq-V2 pair, though,
  passes PnP less often than our refined pair (53 to 60 % of true loops,
  against 65 to 70 %). That pair is the reference frame reached by the walk
  at the query's last frame. So CaseVPR ties Ours at 5 keyframes after PnP
  (77.4 against 77.0 %) and falls behind as sequences grow: 3 to 4 points at
  10 and 13, 7 at 15, 6 at 20 and 11 at 30. It still beats JIST and MixVPR
  last-frame at every length. It needs 7 to 9 times Ours' traffic (285
  against 35 MB at 13 keyframes), mostly for the 43 KB descriptors: without
  the refinement bundles it would still need 183 MB at 13 keyframes. At 5
  keyframes it needs more than MixVPR on every keyframe (718 against 511 MB)
  and verifies 5.5 points less.
- **SALAD behaves like MixVPR.** Both query with the last keyframe. SALAD
  verifies best of the grouped methods at 5 keyframes (78.5 % after PnP, for 79 MB, against
  77.0 % for Ours), but PnP keeps only 49 to 57 % of its true loops, so it
  falls behind Ours from 10 keyframes on: 67.5 against 73.3 % at 10, 58.3
  against 71.8 % at 13 and 33.2 against 59.2 % at 30. It sends 8 to 13 %
  less than MixVPR at every length.
- **Lowering MixVPR's threshold below 0.4 buys nothing.** Down to 0.2, PnP
  recall stays at 82.9 % on every keyframe (out to 3.2 GB) and at 58.7 % at
  13 keyframes (out to 234 MB). Only 27 of the 112k extra candidates pass PnP.
  The last-frame recall ceiling comes from which frame pair is verified, not
  from the threshold.
- PnP loop transforms of true loops are within a median 0.3 m and 1.3 deg of
  ground truth (p90 1.1 m, 3.4 deg, `pose_errors.csv`). The ground truth is
  expressed in the SLAM's body frame (x right, y down, z forward) with a
  rotation fitted on the translations.

#### Heading cutoff of the ground truth

A ground-truth loop needs a pose of the other robot within 5 m **and 30 deg of
heading**. `python/plot_yaw_threshold.py` checks that cutoff on the same sweep
and replay (`yaw_threshold.png/.pdf/.csv`). It regenerates the loops at any
heading and first checks that at 30 deg they are the benchmark's 1,406:

```bash
S=output/comm_campus_allkf_t5_causal_case
pixi run -e casevpr python python/plot_yaw_threshold.py --sweep $S --dataset-root /data/campus_kf_all \
  --datasets acl_jackal acl_jackal2 hathor sparkal1 sparkal2 thoth \
  --verified-csv $D/verified_case.csv --pairs-csv $D/pairs_case.csv --casevpr-threshold 0.67
```

- **Verification.** Of the replayed candidate pairs that are truly within 5 m,
  PnP accepts 64 % at 0-5 deg, 37 % at 10-15, 18 % at 25-30, 4 % at 40-45 and
  none beyond 90. 99 % of the PnP-verified ones are within 28.5 deg, and 0.8 %
  are beyond 30. Campus runs the D455 profile (640 px, f = 377 px, an 81 deg
  horizontal field of view), so two co-located views share 63 % of it at
  30 deg and none past about 80.
- **Recall by heading.** 89 % of the loops (1,248) are within 10 deg, because
  the robots mostly revisit in the same direction. Loops at 20-30 deg are
  found after PnP at a third to half the 0-10 deg rate (Ours at 13 keyframes:
  32 against 74 %). Opposite-direction loops (> 90 deg, 314 more) are found
  almost never (at most 1 %).
- **The cutoff does not change the ranking.** At 13 keyframes, PnP recall at
  10 / 30 / 180 deg is 70.8 / 71.8 / 54.6 % for Ours, 68.3 / 68.1 / 51.5 for
  CaseVPR and 57.1 / 58.7 / 44.5 for MixVPR.
  From 30 to 180 deg every method's recall shrinks by the same factor
  (x0.76-0.78), because the added loops are the ones nobody detects. Below
  about 10 deg recall falls, because a detection must then itself be within
  the cutoff.
- **At 15 keyframes** (the rebuttal's figures), PnP recall at 10 / 30 / 180 deg
  is 70.5 / 71.8 / 54.5 % for Ours, 61.9 / 65.1 / 48.6 for CaseVPR and
  52.3 / 58.7 / 43.8 for MixVPR. Ours' 290 PnP-verified loops have a median
  rotation error of 1.3 deg (90 % within 3.1 deg); recall at an inlier
  rotation threshold of 2 / 5 / 10 / 30 deg is 60.6 / 69.8 / 70.3 / 70.5 %.
- **Inlier rotation error.** The paper's SLAM evaluation also counts a
  detected loop as an inlier only when its rotation error against ground truth
  is below 30 deg (and its translation error below 2 m or 10 %).
  `rotation_inlier_threshold.png/.pdf/.csv` varies that threshold on the
  replay's PnP transforms. The PnP-verified loops of Ours at 13 keyframes
  have a median rotation error of 1.4 deg (90 % within 3.7 deg). Recall stops
  changing by about 10 deg: Ours 62.9 / 69.7 / 70.1 / 70.1 % at 2 / 5 / 10 /
  30 deg, MixVPR 48.7 / 56.9 / 57.1 / 57.1, and 180 deg gives the same as 30.

### Benchmark on the loop-closure keyframes only

The first recording holds only the loop-closure keyframes. There `n_seq`
counts loop-closure keyframes, 13 VIO keyframes each, so 5 of them span about
16 s, and "every keyframe" is the SLAM's own MixVPR configuration (26.8 MB
against the 28.6 MB measured). The commands are those above, with
`/data/campus_lcd/campus6`, `/data/campus_kf`, `output/comm_campus_kf_t5_causal`,
`pairs_causal.csv`/`verified_causal.csv`, `--n-seq 0 5 10 15 20 30`, and
output `output/lcd_pnp_verification`:

| `n_seq` | Variant | MB | Recall: unverified / 2D / PnP | Precision: unverified / PnP | True-loop candidates kept by PnP |
|---|---|---|---|---|---|
| 0  | MixVPR, every loop-closure keyframe | 26.8 | 81.5 / 79.7 / 53.9 | 62.2 / 96.0 | 49.0 |
| 5  | MixVPR | 3.9  | 19.9 / 19.0 / 9.5  | 43.0 / 93.8 | 44.1 |
| 5  | JIST   | 8.2  | 19.3 / 17.4 / 9.7  | 15.3 / 82.4 | 46.7 |
| 5  | Ours   | 10.4 | 48.2 / 47.6 / 33.2 | 48.0 / 98.4 | 63.8 |
| 10 | MixVPR | 1.6  | 5.2 / 4.6 / 1.8    | 31.0 / 75.0 | 33.3 |
| 10 | JIST   | 8.2  | 5.2 / 4.2 / 1.4    | 3.7 / 66.7  | 25.0 |
| 10 | Ours   | 10.6 | 30.0 / 28.8 / 14.5 | 24.2 / 96.0 | 46.2 |

Queries of 65 or more VIO keyframes leave most ground-truth loops uncredited
under the +/-5 s rule, so recall is low for every method. The ordering is the
same as on every keyframe: the refined pair survives PnP far more often than
the last frame.
