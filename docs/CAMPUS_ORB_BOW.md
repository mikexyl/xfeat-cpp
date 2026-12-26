# ORB + DBoW2 for precision–recall and recall versus communication

For the current inter-robot figures and the ±5 s scoring rule, see
[pose-pair recall](PAIR_RECALL.md). The experiments below document
the earlier protocols and the replay inputs used for rescoring.

## Combined Campus replay for response Fig. 7 and paper Fig. 3

The [response plot](../output/campus_all_loops/recall_vs_communication_orb.pdf) and [single-column figure](../output/campus_all_loops/campus_vpr_orb.pdf) include both intra- and inter-robot loops. The upper row of the paper figure retains the original all-pairs precision–recall experiment. The frame-selection ablation remains inter-robot only.

We replay all Campus VIO keyframes. Each query searches each robot's earlier sequences, including its own, and retains at most one match per robot. Same-robot endpoints must be at least 30 s apart. The 1 Hz ground truth has 452 queries with a same-robot reference and 1,406 with a cross-robot reference. Their overlap is 124 queries. Both curves use the same denominator of 1,734 distinct queries. A query is recovered once if any eligible match is within ±1 s of both reference endpoints. Retrieval requires a pair within 5 m and 30° heading. Verified recall uses the recorded XFeat features, LighterGlue and OpenGV PnP with the original body-frame calibration and the 10° and max(2 m, 10% of separation) transform error limits.

Local matching and verification use no network traffic. We retained the original inter-robot traffic model and checked all 26,389 original sweep points. We replayed 19,810 unique local pairs with exact timestamp matches. The [operating points](../output/campus_all_loops/inlier_operating_points_1s.csv) and [full curves](../output/campus_all_loops/inlier_curves_1s.csv) include separate remote, local and union counts. For example, Ours at 10 keyframes and 0.8 recovers 535 remote and 38 local queries after verification, including 3 shared queries, giving 570/1,734 (32.9%) at 43.44 MB.

Run the following after the MIT retrieval, verification and precision–recall stages described below. The matrix uses the VIO replay manifest. Its scores are checked against the recorded inter-robot DBoW2 winners. The `verify` stage requires GPU access for uncached pairs.

```sh
PY=$HOME/workspaces/kimera_noetic_ws/src/code-logs/.pixi/envs/default/bin/python
F=output/campus_all_loops
mkdir -p "$F/orb"
OMP_NUM_THREADS=8 output/orb_bow_campus/campus_orb_bow \
  "$HOME/workspaces/sb_slam_ros2_ws/src/Kimera-Multi-LCD/vocab/mit_voc.yml" \
  output/orb_bow_campus/manifest.txt "$F/orb" --all-pairs
"$PY" python/campus_all_loops.py prepare
"$PY" python/campus_all_loops.py verify
"$PY" python/campus_all_loops.py score
"$PY" python/plot_campus_orb_bow.py --all-loops
```

## Original inter-robot replay and precision–recall previews

The [precision–recall preview](../output/orb_bow_campus/mit/pr_curves_orb.pdf) covers Campus and GrAco Ground. The [communication preview](../output/orb_bow_campus/mit/recall_vs_communication_orb.pdf) covers Campus. The [single-column preview](../output/orb_bow_campus/mit/campus_vpr_orb.pdf) combines the two Campus experiments. Slate gray curves show ORB + DBoW2. Only Ours has operating-point markers, at 0.8. On the communication plots, open markers and dotted curves show retrieval recall. Filled markers and solid curves show recall after PnP and the pose accuracy test.

## Precision–recall before verification

Use the last sampled image of each complete group of 10, 15, 20 or 30 keyframes, taking every fifth image as in the original benchmark. Compute raw DBoW2 L1 scores with the MIT vocabulary for all intra- and inter-robot pairs. Exclude pairs from the same robot less than 30 s apart. The eight panels contain 9,910,256 eligible pairs in total. The sweep retains ties and the endpoints of vertical segments between successive correct detections.

Precision is the fraction of retrieved pairs within 5 m and 30° heading. Recall is the fraction of distinct ground-truth queries with a correct retrieval within ±1 s of both endpoints of a reference pair. The denominators are 1,734 queries for Campus and 195 for GrAco Ground. The scorer checks the candidate counts and reproduces the original JIST last-frame results at 0.8 for each panel.

The [ORB reference values](../output/orb_bow_campus/mit/pr_points.csv) use the four exact MIT thresholds selected by the Campus communication budgets below. We transfer these thresholds unchanged to GrAco Ground. The all-pairs benchmark and the causal inter-robot replay use different candidate sets and recall denominators, so their recalls can differ at the same threshold.

| Keyframes | Campus precision | Campus recall | GrAco precision | GrAco recall |
|---:|---:|---:|---:|---:|
| 10 | 44.16% | 47.92% | 7.27% | 51.28% |
| 15 | 36.25% | 35.81% | 4.70% | 27.18% |
| 20 | 27.57% | 25.89% | 3.10% | 22.56% |
| 30 | 20.11% | 16.44% | 2.57% | 13.33% |

## Comparison at matched estimated traffic

ORB and DBoW2 retrieve matches. For the communication experiment all methods use the same recorded XFeat features, LighterGlue, OpenGV mono RANSAC and EPnP verifier. These results measure retrieval under a common verifier. They cannot be used as a measurement of end-to-end Kimera-Multi or of ORB stereo matching. The local export contains left images and stereo depth at the recorded XFeat locations. The original stereo host was unavailable.

The main preview uses Kimera-Multi's MIT vocabulary, selected because both its Jackal and distributed launch files specify it. The general Kimera-VIO ORB vocabulary provides a second comparison. For both, the raw score threshold is selected independently at each length using the traffic cap alone.

| Keyframes | Cap (MB) | MIT threshold | MIT traffic (MB) | MIT before verification | MIT verified | General verified | Ours verified |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 43.440 | 0.028378 | 43.436 | 16.79% | 11.95% | 12.80% | 38.05% |
| 15 | 30.879 | 0.027066 | 30.856 | 10.81% | 7.33% | 8.32% | 29.09% |
| 20 | 24.736 | 0.025696 | 24.727 | 7.68% | 5.48% | 5.19% | 22.83% |
| 30 | 18.915 | 0.024303 | 18.888 | 4.34% | 2.56% | 3.06% | 17.28% |

Thresholds are rounded for display. The [MIT points](../output/orb_bow_campus/mit/points.csv) and [general points](../output/orb_bow_campus/points.csv) give the exact thresholds and counts. With 10 keyframes the MIT run sends 561 verification requests, covers 236 distinct ground-truth queries before verification and 168 after it. Ours covers 535 queries after verification. Even accepting every positive top match, the MIT run covers 245 queries after verification (17.43%) at 375.66 MB.

## Communication replay

* Sample the same last image as the per-image retrieval methods at 10, 15, 20 and 30 VIO keyframes. The replay contains 2,024, 1,349, 1,011 and 673 complete groups, respectively. The six robots start together. Each query searches only earlier groups and retains at most one positive-scoring match per other robot.
* Extract up to 700 ORB features with OpenCV using Kimera-Multi's D455 settings. Compute TF-IDF vectors and sweep all distinct raw DBoW2 L1 scores. Every winning score is checked against the DBoW2 vocabulary scorer. The main curves omit previous-frame score normalization because the comparison samples only one frame every 10–30 keyframes.
* We separately replayed the normalized score test using the previous sampled frame, a 0.05 minimum self-similarity, and the full sweep of score ratios. The points labeled `nss_yaml` and `nss_launch` apply 0.7 from the Campus YAML and 0.5 from the distributed launch file. This test is sensitive to frame spacing. At 10 keyframes the MIT vocabulary leaves only 1,860 eligible matches out of 10,084 before applying the ratio threshold. At 0.7 just five pass. This check cannot represent a deployment publishing BoW more frequently.
* Sum received descriptor payloads using the original lower-ID routing rule. A BoW message uses 8 bytes for the two IDs plus 8 bytes for each nonzero word (32-bit index and float weight). Add the same 34,886.7-byte mean per verification as the JIST last-frame and SALAD baselines. Charge failed attempts as well. No refinement bundle is needed. These are payload estimates, excluding transport headers.
* Each panel uses the original 1,406 inter-robot ground-truth queries. Retrieval credit requires a detected frame pair within 5 m and 30° heading and both timestamps within ±1 s of a reference pair. For verified credit the retained PnP estimate must instead pass the 10° rotation test and the translation limit of max(2 m, 10% of true separation), plus the same endpoint time test. Each query counts once. The existing body rotation fit on 4,580 baseline detections stays fixed.
* The scorer reproduced all 240 JIST points, including communication, verification, inlier counts and both recalls. Separate endpoint and traffic checks reproduced all 20 reported points for each vocabulary. The 19,704 distinct MIT frame pairs and 19,866 general pairs all have exact verification timestamps. The two sweeps share cached results.

## Suggested caption additions

**Precision–recall.** ORB + DBoW2 uses the last image of each group and sweeps the raw similarity with the MIT vocabulary. The DBoW2 reference thresholds selected on Campus apply to both datasets. Circles mark our method at 0.8.

**Communication.** ORB + DBoW2 uses the last image of each group and sweeps the raw similarity with the MIT vocabulary. We count eight bytes per nonzero word plus eight bytes per query and use the same geometric verifier as for the other methods. For each sequence length, we select the lowest tested DBoW2 threshold within the traffic budget of Ours at 0.8. Only Ours is marked.

## Reproduction

Run from the xfeat_hier_vpr repository with the original [Campus recordings and replay caches](JIST_FRAME_REFINEMENT.md) and [frame-choice verification cache](FRAME_CHOICE_ABLATION.md). The retrieval program uses the local sb_slam_ros2_ws installation of DBoW2 and a build-local copy of its headers for sequential OpenCV YAML traversal. The two vocabularies are Kimera-VIO/vocabulary/ORBvoc.yml (971,815 words) and Kimera-Multi-LCD/vocab/mit_voc.yml (593,637 words). The verification stages require the GPU and the same TensorRT engine as the original replay.

```sh
PY=$HOME/workspaces/kimera_noetic_ws/src/code-logs/.pixi/envs/default/bin/python
"$PY" python/campus_orb_bow.py prepare
bash scripts/run_campus_orb_bow.sh
for vocab in "" "--mit"; do
    "$PY" python/campus_orb_bow.py pairs $vocab
    "$PY" python/campus_orb_bow.py verify $vocab
    "$PY" python/campus_orb_bow.py score $vocab
    "$PY" python/plot_campus_orb_bow.py $vocab
done
```

After generating the MIT communication points, run the following from the same directory for the all-pairs precision–recall curves. This stage uses the original `output/pr_all_{campus,graco}_t1` sweeps, the saved JIST frame choices and the images and poses under `/data/{campus,graco}`. It requires no PnP replay.

```sh
"$PY" python/orb_bow_pr.py prepare
bash scripts/run_campus_orb_bow.sh --pr
"$PY" python/orb_bow_pr.py score
"$PY" python/plot_campus_orb_bow.py --mit
```

The [precision–recall curves](../output/orb_bow_campus/mit/pr_curves.csv) include thresholds, candidate counts, correct retrievals, credited queries and both metrics. The plotting script includes these results in both previews when this file exists.

The [output folder](../output/orb_bow_campus/) holds the general vocabulary run, with MIT under `mit/`. The `queries.csv` files give query sizes. The `candidates.csv` files give scores, timestamps, and verification and inlier labels. The `all_verified.csv` files include both new and cached transforms. Filter `curves.csv` to `mode=raw` to recover the plotted data.
