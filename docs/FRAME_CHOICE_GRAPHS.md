# Does a second verification improve Campus trajectory accuracy?

For the current inter-robot figures and the ±5 s scoring rule, see
[pose-pair recall](PAIR_RECALL.md). The experiments below document
the earlier protocols and the replay inputs used for rescoring.

At 10 keyframes per sequence and a retrieval threshold of 0.80, **keep Argmax for trajectory accuracy**. Top-2 retry improves verified recall by 2.77 percentage points, but costs 26.8% more estimated traffic and increases joint ATE by 4.5 cm. Checking both candidates and selecting one improves recall by 3.34 points, costs 63.1% more, and increases ATE by 1.3 cm. These small ATE differences describe one replay of six Campus robots. They provide little evidence of an accuracy benefit from the extra traffic.

![Comparison at 10 keyframes and a threshold of 0.80](../output/frame_choice_ablation/pose_graphs/lm/operating_point.png)

## Fixed operating point

All policies see the same 725 retrieved sequence pairs at 10 keyframes. Each can accept at most one PnP measurement per pair. The graph keeps the first measurement between each pair of submaps. Recall is evaluated on the accepted frame pairs before this step.

| Frame policy | PnP attempts | Accepted pairs | Inter-robot edges | Verified recall | Estimated LCD MB | Joint ATE (m) |
|---|---:|---:|---:|---:|---:|---:|
| Last | 725 | 320 | 320 | 33.36% | 35.30 | 12.443 |
| Middle | 725 | 330 | 330 | 34.64% | 35.30 | 11.928 |
| Argmax | 725 | 417 | 373 | 38.05% | 43.44 | **11.449** |
| Top-2 retry | 1,033 | 462 | 413 | 40.83% | 55.09 | 11.494 |
| Top-2 select | 1,450 | 462 | 411 | 41.39% | 70.87 | 11.463 |

Retry adds 40 distinct submap pairs over Argmax and changes the retained measurement for one shared pair. The 40 additions all link robot pairs already connected by Argmax. For 21 of them, both endpoints are within one submap index of an existing Argmax edge between the same robots. More recovered queries can therefore correspond to constraints in regions that are already covered. This overlap is descriptive and does not isolate the cause of the ATE differences.

With a threshold of 0.80 at every length, the cells below give **joint ATE in metres / estimated LCD traffic in MB**. The maximum ATE reduction relative to Argmax was 0.091 m for retry and 0.094 m for select, both at 15 keyframes. The traffic increases ranged from 26.8% to 35.2% for retry and from 63.1% to 67.6% for select.

| Keyframes | Last | Middle | Argmax | Top-2 retry | Top-2 select |
|---:|---:|---:|---:|---:|---:|
| 10 | 12.443 / 35.30 | 11.928 / 35.30 | **11.449 / 43.44** | 11.494 / 55.09 | 11.463 / 70.87 |
| 15 | 12.211 / 24.98 | 12.315 / 24.98 | 11.969 / 30.88 | 11.878 / 39.77 | **11.875 / 50.74** |
| 20 | 12.781 / 19.93 | **11.863 / 19.93** | 11.928 / 24.74 | 11.911 / 32.68 | 11.869 / 40.93 |
| 30 | 15.178 / 15.12 | 16.419 / 15.12 | 11.743 / 18.92 | 11.751 / 25.57 | **11.714 / 31.70** |

## Same estimated traffic cap

At each length, the cap equals Argmax traffic at 0.80. Each policy uses the lowest tested threshold that fits the cap on the original 0.01 grid. Thresholds were chosen from traffic alone, before optimization. Some budget remains unused. Entries give **joint ATE in metres (retrieval threshold)**.

| Keyframes | Cap (MB) | Last | Middle | Argmax | Top-2 retry | Top-2 select |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 43.440 | 11.888 (0.77) | **11.039 (0.77)** | 11.449 (0.80) | 11.975 (0.84) | 14.885 (0.88) |
| 15 | 30.879 | 12.338 (0.78) | 12.315 (0.78) | **11.969 (0.80)** | 12.032 (0.83) | 15.045 (0.87) |
| 20 | 24.736 | 12.793 (0.78) | **11.868 (0.78)** | 11.928 (0.80) | 12.006 (0.84) | 12.318 (0.86) |
| 30 | 18.915 | 14.725 (0.79) | 16.419 (0.79) | **11.743 (0.80)** | 14.739 (0.83) | 15.578 (0.86) |

At 10 keyframes, Middle at 0.77 used 42.342 MB and reached 35.06% recall. Its ATE was 0.410 m lower than Argmax at 0.80, with 2.99 points less recall. This comparison changes the retrieved matches as well as the frame policy. At all four caps, retry had higher recall than Argmax but higher ATE. The data support keeping one verification when trajectory accuracy and bandwidth are the priorities.

## Protocol

* Replay the existing causal Campus ablation on all VIO keyframes. Each query retains the best earlier sequence per remote robot above threshold. Last and Middle verify the corresponding frame positions. Argmax verifies the highest-scoring descriptor pair. Retry verifies the runner-up only after the first PnP failure. Select verifies both and keeps the passing pair with more PnP inliers, preferring the higher descriptor rank on ties.
* Load the saved submap atlas and keyframe transforms from the Campus recording. Use 2,061 submap poses, 2,055 odometry factors, and the same 10 verified same-robot loops from the recording for every graph. Replace all recorded inter-robot loops. Lift each verified query-to-match transform into the two submap frames using `T_s1_q T_q_m inv(T_s2_m)`. Keep the first measurement per submap pair by the later of the two sequence end times relative to each robot's first image, breaking ties by replay order. All graphs connect all six robots.
* Ground truth affects scoring only. The graph includes PnP-accepted outliers. The ±1 s endpoint rule, 10° rotation limit and translation limit of max(2 m, 10% of ground-truth separation) apply only to the reported recall. Recall counts distinct recovered queries out of 1,406. The traffic estimate counts descriptor receptions, descriptor bundles for refinement, and one verification message per attempt, with no reuse discount. It excludes back-end traffic. The replay uses modeled costs because the alternative policies lack network logs.
* Run centralized GTSAM Pose3 Levenberg–Marquardt on the exported graph. Use the archived Campus covariance matrices, with rotation first, of 0.01 I for odometry and diag(1,1,1,100,100,100) for loops. Apply a block Huber loss with parameter 1.345 to each between factor. Constrain vertex 0 to identity with a Gaussian prior of standard deviation 1e-6. The prior and robust loss are added by the solver and are absent from the standard G2O files. G2O information matrices are translation first.
* Run LM twice per graph, first from odometry linked by a maximum spanning tree on PnP inlier counts, then from GTSAM's chordal initialization. Choose the lower final Huber cost without consulting ground truth. Each run allows 100 iterations with absolute and relative tolerances of 1e-8. All 72 runs reduced the objective and finished before the limit. The two starts differed in joint ATE by at most 0.00004 m at the 10-keyframe fixed operating point and 0.032 m over all tests.
* Associate submap timestamps to nearest ground-truth positions within 0.1 s. A single rigid SE(3) fit without scale aligns all six robots together. Report the root mean squared Euclidean position error over the same 2,030 matched poses in all graphs. The remaining 31 vertices stay in the optimization. Per-robot errors use the shared alignment. An independent check using the original TUM files and the saved G2O vertices agreed to within 0.000001 m for every graph.

## Files and reproduction

The output directory is `output/frame_choice_ablation/pose_graphs/lm`. The 40 rows in `summary.csv` refer to 36 graph exports because the two protocols share each length's Argmax operating point. `manifest.csv` lists their settings. `nodes.csv` maps vertex IDs to robots, submaps, and nanosecond timestamps. `reference.csv` adds associated positions. `per_robot.csv` reports RMSE by robot.

Each graph directory contains the following files.

* `input.g2o` and `optimized.g2o` contain the initial and final vertices with identical measurements and information matrices.
* `loops.csv` traces every accepted sequence pair to its keyframes and submaps. The `kept` flag indicates whether its factor entered the graph.
* `optimization.json` records costs and iteration counts. `starts.npz` holds both optimized solutions. `aligned.csv` contains the jointly aligned positions and pointwise errors.

From the extracted archive directory, rerun the centralized solver and scoring with Python 3.11, GTSAM 4.2a9, NumPy 2.4.2 and SciPy 1.17.0. The score step can also run alone on the provided solutions.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python eval_frame_choice_graphs.py solve --root . --jobs 4
python eval_frame_choice_graphs.py score --root .
```

To rebuild from the original frame-choice replay, run the following commands from the xfeat_hier_vpr repository after generating the frame-choice ablation. The export step uses the local Campus logs in `/data/campus_lcd/campus6_all`, the image timestamps under `/data/campus_kf_all`, and the Campus reference data and evaluation utilities under `/data/sbslam-incremental-ablation`.

```sh
PY=$HOME/workspaces/kimera_noetic_ws/src/code-logs/.pixi/envs/default/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" python/eval_frame_choice_graphs.py all --jobs 4
"$PY" python/plot_frame_choice_graphs.py
```
