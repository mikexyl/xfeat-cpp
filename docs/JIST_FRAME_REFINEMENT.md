# JIST Frame Refinement and VPR Evaluation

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
