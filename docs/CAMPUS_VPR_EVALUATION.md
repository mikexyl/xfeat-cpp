# Campus Multi-Robot VPR Evaluation

The campus evaluation treats each October 14 robot bag as one dataset:

- `acl_jackal`
- `acl_jackal2`
- `hathor`
- `sparkal1`
- `sparkal2`
- `thoth`

The benchmark reports three scopes from the same retrieval pass:

- `all`: pooled intra- and inter-robot detections;
- `intra`: reference and query belong to the same robot, with the 30 s
  temporal exclusion; and
- `inter`: reference and query belong to different robots, without a temporal
  exclusion.

Cross-robot ground truth is oriented by dataset pair, not by wall-clock order.
This matters because the campus bags contain two distinct timestamp groups.

## Prepare images and trajectories

The bags contain ROS1 compressed color images. Their message-header timestamps,
rather than their bag record timestamps, align with the ground truth. Extract
the JPEG payloads and convert the `qw,qx,qy,qz` CSV trajectories to the
benchmark's `qx,qy,qz,qw` text format with:

```bash
/data/campus/.pixi/envs/default/bin/python \
  python/prepare_campus_vpr.py \
  --campus-root /data/campus \
  --output-root /data/campus \
  --jobs 3 \
  --resume
```

The command is resumable and validates the JPEG end marker before retaining an
existing image.

## Run verification-off curves

The camera is approximately 30 Hz and GT keyframes are approximately 10 Hz.
The evaluation keeps every fifth image and permits at most 60 ms between an
image and its nearest GT keyframe. A small number of camera frames fall inside
intermittent GT gaps; `--skip-unposed-images` removes those frames before
downsampling instead of assigning them to poses as much as one second away:

```bash
python3 python/plot_jist_mixvpr_pr.py \
  --dataset-root /data/campus \
  --datasets acl_jackal acl_jackal2 hathor sparkal1 sparkal2 thoth \
  --n-skip 5 \
  --n-seq 5 10 15 30 \
  --pose-max-dt 0.06 \
  --skip-unposed-images \
  --jobs 2 \
  --output-dir output/campus_pr
```

Do not pass `--verification`; XFeat, LightGlue, and RANSAC remain disabled.
Append the every-retained-image MixVPR reference with:

```bash
python3 python/plot_jist_mixvpr_pr.py \
  --dataset-root /data/campus \
  --datasets acl_jackal acl_jackal2 hathor sparkal1 sparkal2 thoth \
  --n-skip 5 \
  --n-seq 0 \
  --pose-max-dt 0.06 \
  --skip-unposed-images \
  --jobs 1 \
  --output-dir output/campus_pr \
  --append
```

The consolidated CSV contains the `evaluation_scope` column. Draw the separate
scope figures from the cached results without rerunning inference:

```bash
python3 python/plot_jist_mixvpr_pr.py --plot-only --plot-scope intra \
  --output-dir output/campus_pr
python3 python/plot_jist_mixvpr_pr.py --plot-only --plot-scope inter \
  --output-dir output/campus_pr
```

## Verification-off results

The prepared corpus contains 163,636 images. The strict 60 ms association rule
removes 2,601 images in intermittent GT gaps before downsampling, leaving
32,210 framewise samples. Trajectory-derived GT contains 1,734 unique pooled
loop queries: 452 have intra-robot references and 1,406 have inter-robot
references (124 queries belong to both scopes).

Best pooled F1 over each method's threshold sweep is:

| `n_seq` | JIST | Ours | MixVPR | SALAD |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 85.2% | 85.4% | 85.4% | 84.7% |
| 10 | 80.2% | 81.8% | 79.0% | 79.7% |
| 15 | 66.2% | 76.6% | 66.8% | 67.3% |
| 30 | 38.9% | 59.3% | 41.5% | 40.9% |

The every-retained-image MixVPR reference reaches 89.3% pooled best F1. For the
two requested robot scopes, its best F1 is 94.2% intra-robot and 85.1%
inter-robot. At `n_seq=15`, Ours reaches 78.9% intra-robot and 73.8%
inter-robot best F1, compared with 75.7%/64.0% for grouped MixVPR and
75.0%/61.3% for SALAD.

All values above have `verification_stage=off` in
`output/campus_pr/pr_sweep_results.csv`.
