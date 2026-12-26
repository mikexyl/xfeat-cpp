# Inter-robot pose-pair recall

Run these commands at the repository root in the Python environment used for
the SB-SLAM `code-logs` evaluator, with the replay inputs below in place.

```bash
python python/rescore_lcd_pairs.py --seconds 5
python python/plot_lcd_pairs.py --seconds 5
```

Use `--seconds 1` on **both** commands for the shorter window. Results are
kept separately under `output/inter_robot_pairs_5s/` and
`output/inter_robot_pairs_1s/`. The plotting script reads the scored CSVs and
writes a vector PDF and PNG for each plot.

| PDF | Content |
| --- | --- |
| `campus_pair_vpr.pdf` | Campus precision–recall and recall–traffic, 10/20/30 keyframes |
| `fig6_pair_pr.pdf` | Campus and GrAco Ground retrieval, 10/15/20/30 keyframes |
| `fig7_pair_communication.pdf` | Campus estimated traffic before and after verification |
| `rotation_inlier_threshold.pdf` | PnP rotation-error sweep at 15 keyframes and the per-keyframe MixVPR reference |
| `frame_choices.pdf` | Last, Middle, Argmax and Top2 verification policies |
| `operating_point.pdf` | Verified recall, traffic and joint ATE at 10 keyframes and threshold 0.8 |

## Scoring

The replay uses recorded VIO keyframes. Each sequence can retrieve one
earlier sequence per other robot. Only inter-robot detections enter these
plots. For ground truth, sample trajectories at 1 Hz and keep pairs with
horizontal distance ≤10 m, absolute vertical distance ≤25 m and 3D relative
rotation ≤30°. This gives 35,198 Campus pairs and 3,747 GrAco Ground pairs.

* **Precision** is the fraction of retrieved frame pairs satisfying the
  three geometric limits. Changing the temporal tolerance leaves it fixed.
* **Pair recall** divides the number of recovered ground-truth pose pairs
  by all eligible pairs. A detection must involve the same robots, with
  both timestamps within the inclusive tolerance of their respective
  ground-truth timestamps. One detection may cover several ground-truth
  pairs. Each such pair contributes once, even with repeated detections.
* **Retrieval recall** uses geometrically correct predictions. The dotted
  curves in the traffic plot use these same detections.
* **Verified recall** uses accepted PnP transformations with rotation
  error ≤10° and translation error ≤max(2 m, 0.1d), where d is the true
  separation. This filter applies to the solid traffic curves. The rotation
  sensitivity plot varies only the transformation error limit.
* **Traffic** is estimated from the sent descriptors, refinement requests
  and verification payloads. Top2 checks both frame pairs, charges for
  both attempts and keeps at most one loop per sequence match. The graph
  optimization uses the same accepted edges for both recall windows.

At threshold 0.8 with 10 keyframes on Campus, the ±5 s replay recovers
19,043 pairs before verification and 14,194 after verification, with 43.44 MB
of estimated traffic. The ±1 s replay recovers 2,295 and 1,432 respectively.
The online system uses its own detections and measured traffic.

## Inputs and checks

This is an offline rescore. Recordings, model weights, datasets and generated
caches are external to Git. The scorer uses NumPy, SciPy and Matplotlib and
imports the system evaluator from `~/workspaces/kimera_noetic_ws/src/code-logs`
(`CODE_LOGS` in `python/plot_inter_robot_vpr.py`). Keep Python assertions
enabled for the consistency checks.

1. The recorded trajectories live in `/data/campus` and `/data/graco`.
   See [JIST replay](JIST_FRAME_REFINEMENT.md) for the causal Campus sweep
   (`output/comm_campus_allkf_t5_causal_salad`) and PnP cache
   (`/data/campus_lcd/campus6_all/verified_salad.csv`).
2. The [ORB replay](CAMPUS_ORB_BOW.md) supplies `output/orb_bow_campus/mit`
   and the Campus control sweep. The module header in
   [plot_causal_pr.py](../python/plot_causal_pr.py) lists the GrAco replay
   commands for `output/causal_pr_preview`.
3. [Frame choices](FRAME_CHOICE_ABLATION.md) and the
   [centralized LM replay](FRAME_CHOICE_GRAPHS.md) provide
   `output/frame_choice_ablation`, including `pose_graphs/lm/summary.csv`.
4. If the intermediate controls are missing, first run
   `python python/plot_inter_robot_vpr.py`, then
   `python python/rescore_lcd_geometry.py`. The latter builds the 1 Hz
   ground truth, threshold grids and fixed traffic inputs in
   `output/inter_robot_10m_25m_30deg`. These intermediate controls count
   distinct queries. Use the two commands at the top for pair recall.

The scorer checks each threshold against the saved precision and query
counts, then calls the system evaluator on the same filtered detections at
44 retrieval and 24 verified operating points. The plotting script also
checks that Campus retrieval recall agrees across both plots.
Run `python tests/test_lcd_pairs.py` for synthetic checks of the time
boundaries, duplicate hits and robot identity without the replay data.
