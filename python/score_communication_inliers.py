#!/usr/bin/env python3
"""Rescore the Campus communication sweep with SB-SLAM's transformation inlier test.

Use the original curves for traffic and the threshold grid. Recompute both
unverified and inlier recall at the requested per-endpoint tolerance.
See docs/JIST_FRAME_REFINEMENT.md for the replay and code-logs paths.
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import eval_lcd_pnp_verification as ev
from plot_yaw_threshold import SERIES


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return int(row["n_seq"]), row["variant"]


def candidates(sweep, replay, ops, poses):
    """Map each accepted pair to a single estimated pose and its retrieval scores."""
    # Use exactly the fit of the R1.Q4 rotation sweep (15 keyframes plus
    # per-frame MixVPR). Hold it fixed across methods, lengths and thresholds.
    calibration = {(15 if n is None else n, method, mode) for _, method, mode, n, _, _ in SERIES}
    fit, detected, accepted = [], {}, defaultdict(list)
    unverified = defaultdict(lambda: defaultdict(list))
    nearby = set()
    for n in sorted({n for n, _ in ops}):
        variants = ev.VARIANTS if n else (ev.REFERENCE,)
        labels = {(method, mode): label for label, method, mode, _, _ in variants}
        for row in ev.read_detections(sweep, n):
            method, mode = row["method"], row["evaluation_mode"]
            if (method, mode) not in labels:
                continue
            group = n, labels[method, mode]
            q, m = row["second_dataset"], row["first_dataset"]
            tq, tm = ev.stamp_ns(row["second_image"]), ev.stamp_ns(row["first_image"])
            result = replay[q, tq, m, tm]
            if result["pnp_direction"] == "missing":
                raise ValueError(f"Missing replay for {q} {tq} / {m} {tm}")
            score, idx = float(row["retrieval_score"]), int(result["pair_id"])
            q_time, m_time = tq * 1e-9, tm * 1e-9
            if within_gt_limits(poses.nearest(q, q_time), poses.nearest(m, m_time)):
                unverified[group][m, q].append((q_time, m_time, score))
                nearby.add(idx)
            if result["verified"] != "1":
                continue
            if (q, tq, m, tm) != (result["query_robot"], int(result["query_stamp_ns"]),
                                  result["match_robot"], int(result["match_stamp_ns"])):
                raise ValueError(f"Expected exact Campus keyframe stamps for pair {result['pair_id']}")
            tq, tm = q_time, m_time
            accepted[group].append((idx, score))
            est = np.array([[float(result[f"T{r}{c}"]) for c in range(4)] for r in range(3)])
            if idx not in detected:
                x, y, z, w = Rotation.from_matrix(est[:, :3]).as_quat()
                detected[idx] = dict(idx=idx, name1=q, t1_s=tq, name2=m, t2_s=tm,
                                     tx=est[0, 3], ty=est[1, 3], tz=est[2, 3], qx=x, qy=y, qz=z, qw=w)
            if (n, method, mode) in calibration and score >= ops[group] - 1e-9:
                gt = np.linalg.inv(ev.pose_matrix(poses.nearest(q, tq))) @ ev.pose_matrix(poses.nearest(m, tm))
                fit.append({"_gt": gt, "_est": est})
    for index in unverified.values():
        for entries in index.values():
            entries.sort()
    return detected, accepted, ev.fit_body_rotation(fit), unverified, nearby


def body_trajectories(poses, detected, body_from_gt):
    trajectories = {}
    robots = {d[k] for d in detected.values() for k in ("name1", "name2")}
    for robot in robots:
        data = poses.get(robot)
        world_from_gt = Rotation.from_quat(data[:, 4:8])
        world_from_body = world_from_gt * Rotation.from_matrix(body_from_gt.T)
        trajectories[robot] = data[:, 0], data[:, 1:4], world_from_body.as_quat()
    return trajectories


def score_group(loops, detected, accepted, inliers, tau):
    # Apply the pose test before matching timestamps. The 5 m / 30 deg
    # heading rule defines GT, not the accuracy of a PnP transformation.
    index = defaultdict(list)
    scores = []
    for idx, score in accepted:
        if idx in inliers:
            d = detected[idx]
            index[d["name2"], d["name1"]].append((d["t1_s"], d["t2_s"], score))
            scores.append(score)
    for rows in index.values():
        rows.sort()
    return np.array(scores), ev.best_credit_scores(loops, index, tau)


def within_gt_limits(q, m):
    """Spatial correctness for unverified retrievals and the conditional verification rate."""
    heading = abs(math.remainder(ev.yaw(q[4:8]) - ev.yaw(m[4:8]), 2 * math.pi))
    return np.linalg.norm(q[1:4] - m[1:4]) <= ev.POSITIVE_DISTANCE and heading <= ev.POSITIVE_YAW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-logs", type=Path, required=True, help="Directory containing evaluate_loops_recall.py")
    parser.add_argument("--sweep", type=Path, default=Path("output/comm_campus_allkf_t5_causal_salad"))
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/campus_kf_all"))
    parser.add_argument("--replay", type=Path, default=Path("/data/campus_lcd/campus6_all"))
    parser.add_argument("--scores", type=Path, default=Path("output/lcd_pnp_verification_rebuttal"))
    parser.add_argument("--recall-tolerance", type=float, help="Seconds at each endpoint, default from sweep")
    parser.add_argument("--rotation-threshold", type=float, default=10.0,
                        help="Maximum PnP rotation error in degrees, independent of the GT heading limit")
    args = parser.parse_args()
    if not 0 <= args.rotation_threshold <= 180:
        parser.error("--rotation-threshold must be between 0 and 180 degrees")
    if args.recall_tolerance is not None and not 0 < args.recall_tolerance < math.inf:
        parser.error("--recall-tolerance must be positive and finite")
    sys.path.insert(0, str(args.code_logs.resolve()))
    from evaluate_loops_recall import tag_inliers

    ops = {key(r): float(r["threshold"]) for r in read_csv(args.scores / "operating_points.csv")}
    curves = read_csv(args.scores / "curves.csv")
    replay = ev.load_verification(args.replay / "verified_salad.csv", args.replay / "pairs_salad.csv")
    poses = ev.Poses(args.dataset_root)
    detected, accepted, alignment, unverified, nearby = candidates(args.sweep, replay, ops, poses)
    trajectories = body_trajectories(poses, detected, alignment)
    # Retain the former 30-degree test and the standalone evaluator's 40-degree
    # default as comparisons. Only the selected limit drives the plotted recall.
    limit = args.rotation_threshold
    angles = [limit] + [a for a in (30, 40) if a != limit]
    tags = {angle: tag_inliers(list(detected.values()), trajectories, max_gap_s=2.5,
                               trans_abs=2.0, trans_rel=0.10, rot_thr=angle) for angle in angles}
    print(f"{len(detected)} unique PnP transforms, " +
          ", ".join(f"{len(tags[a])} inliers at {a:g}°" for a in angles))
    lengths = sorted({n for n, _ in ops})
    tau = args.recall_tolerance or ev.recall_window(args.sweep, lengths)
    print(f"Recall window: ±{tau:g} s at both endpoints")
    loops = {n: ev.gt_loops(args.sweep, n) for n in lengths}
    before = {g: ev.best_credit_scores(loops[g[0]], unverified[g], tau) for g in ops}
    results = {(g, angle): score_group(loops[g[0]], detected, accepted[g], inliers, tau)
               for g in ops for angle, inliers in tags.items()}
    nearby &= tags[limit]
    nearby_scores = {g: np.array([s for i, s in pairs if i in nearby]) for g, pairs in accepted.items()}
    output, markers = [], []
    for row in curves:
        group, threshold = key(row), float(row["threshold"])
        cutoff = threshold - 1e-9
        count = len(loops[group[0]])
        if count != int(row["gt_loops"]) or sum(s >= cutoff for _, s in accepted[group]) != int(row["pnp_accepted"]):
            raise ValueError(f"Replay differs from saved sweep at {group}, threshold {threshold}")
        out = {k: row[k] for k in ("n_seq", "variant", "threshold", "total_mb",
                                   "gt_loops", "candidates", "pnp_accepted", "true_candidates")}
        out["recall_tolerance_s"] = tau
        out["rotation_threshold_deg"] = limit
        out["unverified_recall"] = round(100 * np.count_nonzero(before[group] >= cutoff) / count, 3)
        out["inliers_within_gt_limits"] = int(np.count_nonzero(nearby_scores[group] >= cutoff))
        for angle in angles:
            suffix = "" if angle == limit else f"_{angle:g}deg"
            scores, best = results[group, angle]
            credited = int(np.count_nonzero(best >= cutoff))
            out["inlier_transforms" + suffix] = int(np.count_nonzero(scores >= cutoff))
            out["credited_loops" + suffix] = credited
            out["pnp_inlier_recall" + suffix] = round(100 * credited / count, 3)
        output.append(out)
        if threshold == ops[group]:
            markers.append(out)
    if {key(r) for r in markers} != set(ops) or len(markers) != len(ops):
        raise ValueError("Expected one marker per method and sequence length")
    suffix = "" if tau == 5 else f"_{tau:g}s"
    ev.write_csv(args.scores / f"inlier_curves{suffix}.csv", output)
    ev.write_csv(args.scores / f"inlier_operating_points{suffix}.csv", markers)


if __name__ == "__main__":
    main()
