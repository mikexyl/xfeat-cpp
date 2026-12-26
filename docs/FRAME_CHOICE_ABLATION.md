# Which frame pair should a retrieved sequence match use?

For the current inter-robot figures and the ±5 s scoring rule, see
[pose-pair recall](PAIR_RECALL.md). The experiments below document
the earlier protocols and the replay inputs used for rescoring.

## Campus inter-robot replay

**Every method retains at most one loop closure per retrieved sequence pair.** At the JIST threshold of 0.8, argmax has the highest verified recall among the methods that check one image pair. Trying a second pair after a failed check increases recall by 1.42–2.77 percentage points. Always checking both and selecting one increases recall by a further 0.21–0.57 points.

At 10 keyframes, retrying recovers 39 more ground-truth queries than argmax for 308 extra checks. Checking both and selecting one recovers eight additional queries over retrying for another 417 checks.

Each cell gives verified recall (%) / verification attempts / estimated traffic (MB). All five policies start with the same sequence matches at each length.

| Frame policy | 10 keyframes | 15 keyframes | 20 keyframes | 30 keyframes |
|---|---:|---:|---:|---:|
| Last | 33.36 / 725 / 35.3 | 20.55 / 525 / 25.0 | 14.79 / 428 / 19.9 | 7.40 / 338 / 15.1 |
| Middle | 34.64 / 725 / 35.3 | 21.83 / 525 / 25.0 | 15.15 / 428 / 19.9 | 7.25 / 338 / 15.1 |
| Argmax | 38.05 / 725 / 43.4 | 29.09 / 525 / 30.9 | 22.83 / 428 / 24.7 | 17.28 / 338 / 18.9 |
| Top-2 retry | 40.83 / 1,033 / 55.1 | 31.22 / 760 / 39.8 | 24.25 / 638 / 32.7 | 19.42 / 514 / 25.6 |
| Top-2 select | 41.39 / 1,450 / 70.9 | 31.51 / 1,050 / 50.7 | 24.47 / 856 / 40.9 | 19.84 / 676 / 31.7 |

![Verified recall against estimated traffic on Campus](../output/frame_choice_ablation/frame_choices.png)

Each curve sweeps the sequence threshold from 0.99 to 0.40 in steps of 0.01. Circles mark Argmax (Ours) at 0.8.

### What changes between policies

Each sequence uses the same five uniformly sampled JIST input images. Last selects the final images. Middle selects the third sampled image of each sequence, at zero-based offsets 5, 7, 10 and 15 for the four lengths. Argmax selects the maximum of the 25 descriptor dot products. The runner-up is the next highest distinct matrix cell. It may share one image with the winner. Ties follow row-major order.

* **Top-2 retry** checks the runner-up only if the first attempt fails geometric verification. A passing PnP transform stops the retry, even when the ground truth later labels it an outlier. This yields at most one accepted transform per match.
* **Top-2 select** always verifies both image pairs. If neither passes, the match is rejected. If only one passes, its transform is retained. If both pass, the transform supported by more PnP inlier correspondences is retained. Equal counts favor the higher descriptor score, with the original ranking resolving exact ties.

Only the retained transform enters precision and recall scoring. Selection uses no ground truth. A retained transform that fails the ground-truth accuracy test cannot be replaced with the discarded one. Both policies accept exactly the same sequence matches, but may select different timestamps and transforms.

The replay uses all VIO keyframes and retains the best earlier match per remote robot above threshold. The denominator is 1,406 Campus inter-robot ground-truth queries, sampled at 1 Hz with a reference within 5 m and 30° of heading. The numerator counts distinct queries covered by at least one PnP inlier within ±1 s of both ground-truth endpoints. Inliers require full rotation error ≤10° and translation error ≤max(2 m, 0.1 times the ground-truth separation). All policies use the original body-frame calibration fitted on 4,580 nearby verified pairs. Frame selection and retry decisions use no ground-truth labels.

At 10 keyframes, both pairs pass for 354 of the 725 sequence matches. The second pair has more PnP inliers in 134 of these cases. The first pair wins the other 220, including 27 ties.

| Policy at 10 keyframes | Accepted closures | Accurate transforms | Inlier precision | Distinct queries recovered |
|---|---:|---:|---:|---:|
| Argmax | 417 | 396 | 95.0% | 535 |
| Top-2 retry | 462 | 434 | 93.9% | 574 |
| Top-2 select | 462 | 435 | 94.2% | 582 |

A retained closure can cover multiple 1 Hz ground-truth queries within the ±1 s window. Each such query counts once across all matches.

### Communication assumptions

Traffic follows the paper's model of bytes received by all robots. It includes query descriptor broadcasts (2,056 bytes per reception), one descriptor bundle per refined sequence match (8,284.7 bytes), and a verification message per attempt. Last and middle use the JIST mean verification size (34,886.7 bytes), while argmax and both top-2 policies use the refined mean (37,835.9 bytes). The alternative policies have no measured network logs. The reported MB are estimates using these means.

The top-2 policies share the descriptor bundle between attempts. The main comparison charges a verification message on every attempt. The `reuse_mb` column removes a repeat transmission if the second pair uses the same higher-ID robot's image within that match. At 10 keyframes, this reduces the retry estimate from 55.1 to 50.2 MB and the two-attempt estimate from 70.9 to 60.7 MB. Verification counts are unchanged.

## Comparing policies under the same traffic cap

For each length, cap the estimated traffic at argmax's cost at 0.8. Select the lowest tested threshold that fits, with one verification message per attempt. Cells give verified recall (%) and the threshold in parentheses. The 0.01 grid leaves some budget unused.

| Keyframes | Cap (MB) | Last | Middle | Argmax | Top-2 retry | Top-2 select |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 43.440 | 33.36 (0.77) | 35.06 (0.77) | 38.05 (0.80) | 38.41 (0.84) | 31.22 (0.88) |
| 15 | 30.879 | 20.70 (0.78) | 21.83 (0.78) | 29.09 (0.80) | 29.87 (0.83) | 26.24 (0.87) |
| 20 | 24.736 | 14.79 (0.78) | 15.15 (0.78) | 22.83 (0.80) | 23.47 (0.84) | 21.19 (0.86) |
| 30 | 18.915 | 7.40 (0.79) | 7.25 (0.79) | 17.28 (0.80) | 18.63 (0.83) | 16.36 (0.86) |

Top-2 retry has the highest recall within each traffic cap. At 10 keyframes, retrying at 0.84 recovers 540 queries using 682 checks and 40.16 MB. Argmax at 0.8 recovers 535 using 725 checks and 43.44 MB. The five-query difference is descriptive for this replay. Top-2 select can afford fewer retrieved matches at the same traffic cap and trails argmax at every length, even with within-match frame reuse. These comparisons use different retrieval thresholds.

## Retrieval before geometric verification

This separate test uses every fifth image and all sequence pairs above 0.8. It includes intra- and inter-robot loops. The denominators are 1,734 ground-truth queries for Campus and 195 for GrAco Ground. The 5 m, 30° heading and ±1 s limits apply here too. Same-robot pairs must be at least 30 s apart. Each cell gives recall (%) / precision (%). Before verification, each policy reports one frame pair per sequence match. Neither a failure signal nor a PnP inlier count is available at this stage, so both top-2 policies share the argmax proposal. It appears once.

| Dataset | Keyframes | Last | Middle | Argmax |
|---|---:|---:|---:|---:|
| Campus | 10 | 86.79 / 62.83 | 87.31 / 63.48 | 86.22 / 69.73 |
| Campus | 15 | 66.15 / 56.58 | 68.28 / 57.78 | 78.37 / 66.99 |
| Campus | 20 | 49.94 / 48.95 | 51.27 / 53.26 | 68.74 / 65.91 |
| Campus | 30 | 32.24 / 40.59 | 32.76 / 40.88 | 52.88 / 62.31 |
| GrAco Ground | 10 | 66.15 / 15.41 | 64.62 / 16.68 | 81.03 / 22.88 |
| GrAco Ground | 15 | 41.54 / 11.52 | 44.10 / 12.76 | 71.28 / 21.54 |
| GrAco Ground | 20 | 28.72 / 8.02 | 32.82 / 10.69 | 49.74 / 20.04 |
| GrAco Ground | 30 | 16.92 / 5.37 | 19.49 / 6.39 | 40.51 / 15.09 |

At 10 keyframes on Campus, middle recovers 19 more queries than argmax, while argmax has 6.24 percentage points higher precision. Argmax leads middle on both metrics at longer Campus lengths and at every GrAco length. These are separate candidate sets from the inter-robot replay, so subtracting one table's recall from the other does not isolate the effect of verification.

### Checks against the original plots

The original precision–recall sweep ranks frame pairs before testing the same-robot 30 s exclusion. The current code masks ineligible pairs before ranking. Both versions exclude temporally invalid detections from correct matches. The diagnostic export with `--jist-rank-before-exclusion` reproduces the original positive counts and credited queries for last and argmax at all eight operating points. Masking first raises Campus argmax recall by 0.12 to 0.87 percentage points. GrAco's aggregate scores are unchanged. The inter-robot replay has no such exclusion.

All 25,182 causal sequence matches reproduce the original retrieval scores and baseline frame choices. The four frame choices require 86,863 distinct image pairs. The original cache supplies 45,729 and the batched LighterGlue/OpenGV replay supplies the remaining 41,134, with exact timestamps for every pair. The single large replay crashed before writing results. All batches completed, and a single-worker repeat of 192 accepted and rejected pairs reproduced every output field. The 480 last-frame and argmax sweep points reproduce the original candidate, verification, inlier and credit counts, estimated traffic and recall.

## Reproduction

Run from the root of `xfeat_hier_vpr` using the [recordings, original sweeps, TensorRT engines and thread-local OpenGV build](JIST_FRAME_REFINEMENT.md#pnp-verification-replayed-from-sb-slam-recordings).

```bash
cmake --build build --target jist_mixvpr_recall_example lcd_pnp_verification_example -j 6
bash scripts/run_frame_choices.sh
pixi run -e casevpr python python/eval_frame_choices.py pairs
pixi run -e casevpr python python/replay_frame_choices.py
pixi run -e casevpr python python/eval_frame_choices.py score \
    --code-logs "$HOME/workspaces/kimera_noetic_ws/src/code-logs"
pixi run -e casevpr python python/eval_frame_choices.py retrieval
pixi run -e casevpr python python/plot_frame_choices.py
```

The [output directory](../output/frame_choice_ablation/) contains the exported image choices, replay batches, and the following tables.

* [Operating points](../output/frame_choice_ablation/operating_points.csv) and [threshold sweep](../output/frame_choice_ablation/curves.csv) include accepted transformations, inliers, outliers, distinct queries and both cost estimates.
* [Per-query credit](../output/frame_choice_ablation/credited_queries.csv) records which policies recovered each query at 0.8. The columns `refined`, `retry` and `select` denote argmax, Top-2 retry and Top-2 select.
* [Budget comparisons](../output/frame_choice_ablation/matched_budgets.csv) use the lowest tested threshold that fits the corresponding argmax budget at 0.8. The rule uses only costs. No interpolation or recall-based tuning is applied.
* [Retrieval results](../output/frame_choice_ablation/retrieval.csv) use the paper's same-robot exclusion order. The [sensitivity check](../output/frame_choice_ablation/retrieval_masked.csv) applies the exclusion before ranking.
