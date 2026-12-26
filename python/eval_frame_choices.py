#!/usr/bin/env python3
"""R2.M5 frame selection ablation. See docs/FRAME_CHOICE_ABLATION.md for reproduction."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import eval_lcd_pnp_verification as ev
import plot_recall_vs_communication as comm
import score_communication_inliers as score

OUT = Path("output/frame_choice_ablation")
SWEEP = Path("output/comm_campus_allkf_t5_causal_salad")
SCORES = Path("output/lcd_pnp_verification_rebuttal")
REPLAY = Path("/data/campus_lcd/campus6_all")
LENGTHS = (10, 15, 20, 30)
TAU, ANGLE, OP = 1.0, 10.0, 0.8
MODES = {"last": "last-frame", "refined": "frame-argmax"}
LABEL = {"last": "Last", "middle": "Middle", "refined": "Argmax",
         "retry": "Top-2 retry", "select": "Top-2 select"}


def choices(dataset, n):
    rows = score.read_csv(OUT / f"{dataset}_{n}.csv")
    if dataset == "replay":
        rows = [r for r in rows if r["first_dataset"] != r["second_dataset"]]
    if len({(r["first_sequence"], r["second_sequence"]) for r in rows}) != len(rows):
        raise ValueError(f"Repeated sequence pair for {dataset} n={n}")
    for r in rows:
        if r["rank2_first_image"]:
            if (pair(r, "refined") == pair(r, "rank2") or
                    float(r["rank2_frame_score"]) > float(r["refined_frame_score"])):
                raise ValueError(f"Invalid ranking for {dataset} n={n}")
        elif r["first_dataset"] != r["second_dataset"]:
            raise ValueError("Missing runner-up for inter-robot pair")
    return rows


def pair(r, policy):
    return (r["second_dataset"], ev.stamp_ns(r[f"{policy}_second_image"]),
            r["first_dataset"], ev.stamp_ns(r[f"{policy}_first_image"]))


def replay_key(r):
    return r["query_robot"], int(r["query_stamp_ns"]), r["match_robot"], int(r["match_stamp_ns"])


def make_pairs():
    """Check both existing policies against the exact sweep, then replay only unseen image pairs."""
    required = set()
    for n in LENGTHS:
        rows = choices("replay", n)
        old = ev.read_detections(SWEEP, n)
        for policy, mode in MODES.items():
            baseline = [(r["first_group_image"], r["second_group_image"], r["retrieval_score"],
                         r["first_image"], r["second_image"]) for r in old
                        if r["method"] == "JIST" and r["evaluation_mode"] == mode]
            current = [(r["last_first_image"], r["last_second_image"], r["sequence_score"],
                        r[f"{policy}_first_image"], r[f"{policy}_second_image"]) for r in rows]
            if current != baseline:
                raise ValueError(f"Changed {mode} at n={n}: {len(set(current)^set(baseline))} differences")
        print(f"{n}: {len(rows)} causal matches, identical scores and baseline frames")
        required.update(pair(r, p) for r in rows for p in ("last", "middle", "refined", "rank2"))
    with (REPLAY / "pairs_salad.csv").open() as f:
        cache = {replay_key(r): int(r["pair_id"]) for r in csv.DictReader(f)}
    delta = sorted(required - cache.keys())
    with (OUT / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pair_id", "query_robot", "query_stamp_ns", "match_robot", "match_stamp_ns"))
        for idx, key in enumerate(delta, max(cache.values()) + 1):
            writer.writerow((idx, *key))
    print(f"{len(required)} unique frame pairs, {len(required)-len(delta)} cached, {len(delta)} to verify")


def pct(k, total):
    return round(100.0 * k / total, 3) if total else ""


def credit(loops, items):
    """One maximum score per GT query across all retained matches."""
    index = defaultdict(list)
    for (q, tq, m, tm), similarity in items:
        index[m, q].append((tq * 1e-9, tm * 1e-9, similarity))
    for values in index.values():
        values.sort()
    return ev.best_credit_scores(loops, index, TAU)


def retrieval(paper=True):
    # The all-pairs PR protocol uses both intra- and inter-robot references.
    # Before verification both top-2 policies have only the argmax proposal for scoring.
    results = []
    for dataset in ("campus", "graco"):
        source = Path(f"output/pr_all_{dataset}_t1")
        for n in LENGTHS:
            rows = choices(dataset + ("_paper" if paper else ""), n)
            loops = defaultdict(list)
            for r in score.read_csv(source / f"ground_truth_loops_nseq_{n}.csv"):
                loops[r["query_dataset"], float(r["query_timestamp"])].append(
                    (r["reference_dataset"], float(r["reference_timestamp"])))
            old = {r["evaluation_mode"]: r for r in score.read_csv(source / f"pr_nseq_{n}.csv")
                   if r["method"] == "JIST" and r["evaluation_scope"] == "all"
                   and r["verification_stage"] == "off" and float(r["threshold"]) == OP}
            for policy in ("last", "middle", "refined"):
                correct = [(pair(r, policy), float(r["sequence_score"])) for r in rows
                           if r[f"{policy}_positive"] == "1"]
                hits = int(np.isfinite(credit(loops, correct)).sum())
                if policy in MODES and (paper or policy == "last"):
                    original = old[MODES[policy]]
                    counts = (len(loops), len(rows), len(correct), hits)
                    expected = tuple(int(original[k]) for k in ("ground_truth_loops", "predicted_positives",
                                     "correct_predicted_positives", "detected_ground_truth_loops"))
                    if counts != expected:
                        raise ValueError(f"{dataset} {n} {policy} {counts} vs original {expected}")
                results.append(dict(dataset=dataset, n_seq=n, policy=LABEL[policy], threshold=OP,
                                    gt_loops=len(loops), sequence_matches=len(rows), detections=len(rows),
                                    correct=len(correct), credited_loops=hits, recall=pct(hits, len(loops)),
                                    precision=pct(len(correct), len(rows))))
            print(f"{dataset} {n}: {len(rows)} retrieved pairs, rank before exclusion = {paper}")
    ev.write_csv(OUT / ("retrieval.csv" if paper else "retrieval_masked.csv"), results)


def inlier_pairs(replay, required, body_from_gt, poses, code_logs):
    """Use the same frame convention and SLAM evaluator as the paper's communication plot."""
    sys.path.insert(0, str(code_logs.resolve()))
    from evaluate_loops_recall import tag_inliers

    detected = {}
    for key in required:
        v = replay[key]
        if v["pnp_direction"] == "missing" or key != replay_key(v):
            raise ValueError(f"Missing exact replay for {key}")
        if v["verified"] != "1":
            continue
        q, tq, m, tm = key
        est = np.array([[float(v[f"T{i}{j}"]) for j in range(4)] for i in range(3)])
        x, y, z, w = Rotation.from_matrix(est[:, :3]).as_quat()
        detected[key] = dict(idx=int(v["pair_id"]), name1=q, t1_s=tq * 1e-9,
                             name2=m, t2_s=tm * 1e-9, tx=est[0, 3], ty=est[1, 3], tz=est[2, 3],
                             qx=x, qy=y, qz=z, qw=w)
    trajectories = score.body_trajectories(poses, detected, body_from_gt)
    valid = tag_inliers(list(detected.values()), trajectories, max_gap_s=2.5,
                        trans_abs=2.0, trans_rel=0.10, rot_thr=ANGLE)
    return {k for k, v in detected.items() if v["idx"] in valid}


def select_match(row, policy, replay):
    """Return one accepted pair or None, whether a second check ran, and whether it reused a frame."""
    first = pair(row, "refined" if policy in ("retry", "select") else policy)
    selected = first if replay[first]["verified"] == "1" else None
    if policy != "select" and not (policy == "retry" and selected is None):
        return selected, False, False

    second = pair(row, "rank2")
    # Only the verifier's correspondence counts are available at selection time.
    # A strict comparison keeps the higher descriptor rank on ties.
    if replay[second]["verified"] == "1" and (
        selected is None or int(replay[second]["pnp_inliers"]) > int(replay[first]["pnp_inliers"])
    ):
        selected = second
    # The lower-ID robot verifies, so the higher-ID endpoint is transmitted.
    remote = 1 if comm.SLAM_ROBOT_ORDER.index(first[0]) > comm.SLAM_ROBOT_ORDER.index(first[2]) else 3
    return selected, True, second[remote] == first[remote]


def summarize(n, rows, policy, loops, replay, inliers, thresholds, credit_fn=credit):
    entries = [select_match(r, policy, replay) for r in rows]
    scores = np.array([float(r["sequence_score"]) for r in rows])
    verified = np.array([k is not None for k, _, _ in entries])
    valid = np.array([k in inliers for k, _, _ in entries])
    second = np.array([extra for _, extra, _ in entries])
    shared = np.array([reuse for _, _, reuse in entries])
    best = credit_fn(loops, ((k, s) for (k, _, _), s in zip(entries, scores) if k in inliers))
    desc, frame, bundle = comm.PAYLOADS["JIST" if policy in ("last", "middle") else "Ours"]
    broadcast = comm.descriptor_receptions(comm.query_counts(SWEEP / f"pr_nseq_{n}.log")) * desc
    output = []
    for t in thresholds:
        above = scores >= t - 1e-9
        matches = int(above.sum())
        calls = matches + int((above & second).sum())
        reused = int((above & shared).sum())
        passed = int((above & verified).sum())
        accurate = int((above & valid).sum())
        hits = int((best >= t - 1e-9).sum())
        total = broadcast + matches * bundle + calls * frame
        output.append(dict(n_seq=n, policy=LABEL[policy], threshold=t, gt_loops=len(loops),
                           sequence_matches=matches, attempts=calls, extra_attempts=calls - matches,
                           pnp_accepted=passed, inlier_transforms=accurate, outliers=passed - accurate,
                           inlier_precision=pct(accurate, passed), credited_loops=hits,
                           pnp_inlier_recall=pct(hits, len(loops)), total_mb=round(total / 1e6, 3),
                           repeated_remote_frames=reused, reuse_mb=round((total - reused * frame) / 1e6, 3)))
    return output, best


def validate_baselines(curves):
    saved = {(int(r["n_seq"]), r["variant"], float(r["threshold"])): r
             for r in score.read_csv(SCORES / "inlier_curves_1s.csv")}
    checked = 0
    for r in curves:
        baseline = {"Last": "JIST", "Argmax": "Ours"}.get(r["policy"])
        if not baseline:
            continue
        old = saved[r["n_seq"], baseline, r["threshold"]]
        for name in ("gt_loops", "sequence_matches", "pnp_accepted", "inlier_transforms",
                     "credited_loops", "pnp_inlier_recall", "total_mb"):
            expected = float(old["candidates" if name == "sequence_matches" else name])
            if r[name] != expected:
                raise ValueError(f"Changed {name} for {r}, expected {expected}")
        checked += 1
    print(f"Matched all counts, inlier recall and communication for {checked} saved sweep points")


def budget_comparison(curves):
    """Use the lowest tested threshold within each cap, without looking at the recalls."""
    result = []
    for n in LENGTHS:
        reference, = [r for r in curves if r["n_seq"] == n and r["policy"] == "Argmax" and r["threshold"] == OP]
        for cost in ("total_mb", "reuse_mb", "attempts"):
            limit = reference[cost]
            for method in LABEL.values():
                feasible = [r for r in curves if r["n_seq"] == n and r["policy"] == method and r[cost] <= limit]
                point = min(feasible, key=lambda r: r["threshold"])
                result.append(dict(budget_metric=cost, budget=limit, **point))
    return result


def evaluate(code_logs):
    replay = ev.load_verification(REPLAY / "verified_salad.csv", REPLAY / "pairs_salad.csv")
    extra = ev.load_verification(OUT / "verified.csv", OUT / "pairs.csv")
    if replay.keys() & extra.keys():
        raise ValueError("Repeated cached pairs in new replay")
    replay.update(extra)
    poses = ev.Poses(Path("/data/campus_kf_all"))
    # Exactly the reference calibration. No additional fits to any of the alternatives.
    ops = {score.key(r): float(r["threshold"]) for r in score.read_csv(SCORES / "operating_points.csv")
           if int(r["n_seq"]) in (0, 15)}
    alignment = score.candidates(SWEEP, replay, ops, poses)[2]
    groups = {n: choices("replay", n) for n in LENGTHS}
    required = {pair(r, p) for rows in groups.values() for r in rows
                for p in ("last", "middle", "refined", "rank2")}
    inliers = inlier_pairs(replay, required, alignment, poses, code_logs)
    print(f"{len(required)} exact pairs, {len(inliers)} unique inliers")
    curves, credits = [], []
    for n, rows in groups.items():
        loops = ev.gt_loops(SWEEP, n)
        thresholds = [float(r["threshold"]) for r in comm.sweep_rows(SWEEP, n, "JIST", "last-frame", "inter", "off")]
        best, accepted = {}, {}
        for policy in LABEL:
            summary, best[policy] = summarize(n, rows, policy, loops, replay, inliers, thresholds)
            accepted[policy] = [r["pnp_accepted"] for r in summary]
            curves.extend(summary)
        if accepted["retry"] != accepted["select"]:
            raise ValueError("The two top-2 policies must accept the same number of sequence pairs")
        if not np.all(best["refined"] <= best["retry"]):
            raise ValueError("Retry dropped an argmax inlier")
        for i, (robot, time) in enumerate(loops):
            credits.append(dict(n_seq=n, query_robot=robot, query_s=time,
                                **{p: int(b[i] >= OP - 1e-9) for p, b in best.items()}))
    validate_baselines(curves)
    points = [r for r in curves if r["threshold"] == OP]
    ev.write_csv(OUT / "curves.csv", curves)
    ev.write_csv(OUT / "operating_points.csv", points)
    ev.write_csv(OUT / "credited_queries.csv", credits)
    ev.write_csv(OUT / "matched_budgets.csv", budget_comparison(curves))
    for r in points:
        print("{n_seq:2} {policy:12} {credited_loops:4} hits, {pnp_inlier_recall:6.2f}% "
              "{attempts:4} checks, {total_mb:6.2f} MB ({reuse_mb:6.2f} with reuse)".format(**r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pairs", "retrieval", "score"])
    parser.add_argument("--code-logs", type=Path, default=Path.home() / "workspaces/kimera_noetic_ws/src/code-logs")
    args = parser.parse_args()
    if args.action == "pairs":
        make_pairs()
    elif args.action == "retrieval":
        retrieval()
        retrieval(paper=False)
    else:
        evaluate(args.code_logs)
