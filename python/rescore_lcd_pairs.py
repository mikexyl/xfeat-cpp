"""Inter-robot pair recall for the VIO replay with --seconds 1 or 5. Run from xfeat_hier_vpr.

Read the exact ground truth, cutoffs and traffic of rescore_lcd_geometry.py.
Keep its precision and PnP rules. Credit every eligible pose pair at most once.
"""
import argparse
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

import rescore_lcd_geometry as lcd
from campus_all_loops import ev, fc, orb, score

BASE = lcd.OUT
DISPLAY = lcd.pr.pc.DISPLAY


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(1, 5), default=5,
                        help="Inclusive tolerance at each GT pose timestamp (default: 5 s)")
    seconds = parser.parse_args().seconds
    return seconds, Path(f"output/inter_robot_pairs_{seconds}s")


def ground_truth(dataset):
    gt = []
    for r in score.read_csv(BASE / f"{dataset.lower()}_gt.csv"):
        assert 0 <= float(r["horizontal_m"]) <= lcd.XY
        assert 0 <= float(r["vertical_m"]) <= lcd.Z
        assert 0 <= float(r["rotation_deg"]) <= lcd.ANGLE
        gt.append((r["query_robot"], float(r["query_s"]), r["reference_robot"], float(r["reference_s"])))
    assert len(set(gt)) == len(gt) and all(q > m for q, _, m, _ in gt)
    print(dataset, len(gt), "unique GT pose pairs")
    return gt


def pair_credits(gt, items, tau, *, check_queries=False):
    """Return the best score covering each GT pair, or -inf if uncovered.

    GT times are seconds. Detection keys use nanoseconds. Both inputs have
    canonical robot order, independent of which robot initiated retrieval.
    """
    # Use integer differences at the inclusive window boundaries. For example,
    # 15_000_000_000 * 1e-9 is slightly greater than 15 in binary64.
    tau_ns = round(tau * 1e9)
    control_ns = round(fc.TAU * 1e9)
    candidates = defaultdict(list)
    for (q, tq, m, tm), s in items:
        assert q > m
        candidates[q, m].append((tq, tm, s))
    for det in candidates.values():
        det.sort()

    # Maxima per query are a regression check against the previous curves only.
    best = np.full(len(gt), -np.inf)
    queries = {}
    for i, (q, tq, m, tm) in enumerate(gt):
        tq, tm = round(tq * 1e9), round(tm * 1e9)
        det = candidates[q, m]
        lo = bisect_left(det, (tq - tau_ns,))
        hi = bisect_right(det, (tq + tau_ns, np.inf, np.inf))
        # Compare to the previous ±1 s query results even for a ±5 s sweep.
        previous = queries.get((q, tq), -np.inf)
        for a, b, s in det[lo:hi]:
            if abs(tm - b) <= tau_ns and s > best[i]:
                best[i] = s
            if check_queries and abs(tq - a) <= control_ns and abs(tm - b) <= control_ns and s > previous:
                previous = s
        if check_queries:
            queries[q, tq] = previous

    if check_queries:
        return best, list(queries.values())
    return best


def score_pairs(gt, items, cutoffs, tau):
    best, previous = pair_credits(gt, items, tau, check_queries=True)

    def counts(values):
        return len(values) - np.searchsorted(np.sort(values), cutoffs)

    return counts(best), counts(previous)


def verify_system(gt, items, cutoff, expected, tau):
    """Independent cross-check with the system evaluator after filtering the detections."""
    from evaluate_loops_recall import compute_recall

    detected = [dict(idx=i, name1=q, t1_s=tq / 1_000_000_000, name2=m, t2_s=tm / 1_000_000_000)
                for i, ((q, tq, m, tm), s) in enumerate(items) if s >= cutoff]
    results = compute_recall(detected, gt, tau)
    assert sum(v[1] for v in results.values()) == len(gt)
    assert sum(v[0] for v in results.values()) == expected


def run(tau, out):
    sys.path.insert(0, str(lcd.inter.CODE_LOGS))
    assert fc.TAU == 1 and fc.ANGLE == 10 and (lcd.XY, lcd.Z, lcd.ANGLE) == (10, 25, 30)
    out.mkdir(exist_ok=True, parents=True)
    campus, choices, cache, every = lcd.replay_inputs()
    poses = {d: ev.Poses(p) for d, p in lcd.ROOTS.items()}
    body = np.loadtxt(lcd.joint.MIT / "body_from_gt.txt")
    valid = fc.inlier_pairs(cache, set(cache), body, poses["Campus"], lcd.inter.CODE_LOGS)

    def key(r):
        return int(r["n_seq"]), r["variant"], float(r["threshold"])

    traffic = {key(r): r for r in score.read_csv(BASE / "inlier_curves_1s.csv")}
    opkeys = {key(r) for r in score.read_csv(BASE / "inlier_operating_points_1s.csv")}
    ops = {(r["dataset"], int(r["n_seq"]), r["method"]): float(r["threshold"])
           for r in score.read_csv(BASE / "pr_operating_points.csv")}
    comm, marked, pr_ops = [], [], []
    for dataset in ("Campus", "GrAco"):
        gt = ground_truth(dataset)
        if dataset == "Campus":
            campus_gt = gt
        system_gt = [dict(robot_i=q, t_i_s=tq, robot_j=m, t_j_s=tm) for q, tq, m, tm in gt]
        old = defaultdict(list)
        for r in score.read_csv(BASE / f"{dataset.lower()}_pr.csv"):
            old[int(r["n_seq"]), r["method"]].append(r)
        geometry = lcd.geometric_tests(poses[dataset])
        pr = []
        for n in fc.LENGTHS:
            groups = campus[n] if dataset == "Campus" else lcd.pr.graco_data(n, scope="inter")[1]
            for name, rows in groups.items():
                items = [(k, s) for k, s in rows if k[0] != k[2]]
                method = DISPLAY if name == orb.LABEL else name
                refs = old.pop((n, method))
                cuts = np.array([float(r["threshold"]) for r in refs])
                assert np.all(np.diff(cuts) < 0)
                thresholds = cuts if name == orb.LABEL else cuts - 1e-9
                good = [(k, s) for k, s in items if geometry(k)[1]]
                hits, previous = score_pairs(gt, good, thresholds, tau)
                total = len(items) - np.searchsorted(np.sort([s for k, s in items]), thresholds)
                correct = len(good) - np.searchsorted(np.sort([s for k, s in good]), thresholds)
                if dataset == "Campus":
                    passed = [(k, s) for k, s in items if k in valid]
                    verified, prev_verified = score_pairs(gt, passed, thresholds, tau)

                for i, ref in enumerate(refs):
                    assert (total[i], correct[i], previous[i]) == tuple(
                        int(ref[f]) for f in ("inter_candidates", "correct_pairs", "credited_queries"))
                    hit = int(hits[i])
                    recall = 100 * hit / len(gt)
                    point = dict(dataset=dataset, n_seq=n, method=method, threshold=cuts[i],
                                 inter_candidates=int(total[i]), correct_predictions=int(correct[i]),
                                 credited_pairs=hit, gt_pairs=len(gt), recall=recall,
                                 precision=float(ref["precision"]), recall_tolerance_s=float(tau))
                    pr.append(point)
                    if ops.get((dataset, n, method)) == cuts[i]:
                        verify_system(system_gt, good, thresholds[i], hit, tau)
                        pr_ops.append(point)
                    if dataset != "Campus":
                        continue
                    k = (n, name, cuts[i])
                    t = traffic.pop(k)
                    assert int(t["credited_loops"]) == prev_verified[i]
                    assert int(t["unverified_credited"]) == previous[i]
                    assert float(t["recall_tolerance_s"]) == fc.TAU and float(t["rotation_threshold_deg"]) == fc.ANGLE
                    v = int(verified[i])
                    row = dict(n_seq=n, variant=name, threshold=cuts[i], total_mb=float(t["total_mb"]),
                               gt_pairs=len(gt), inter_candidates=int(total[i]), recall_tolerance_s=float(tau),
                               rotation_threshold_deg=fc.ANGLE, unverified_pairs=hit, unverified_recall=recall,
                               verified_pairs=v, pnp_inlier_recall=100 * v / len(gt))
                    comm.append(row)
                    if k in opkeys:
                        verify_system(system_gt, passed, thresholds[i], v, tau)
                        marked.append(row)
                        if name == "Ours":
                            print(n, "keyframes:", row)
                if method == "Ours":
                    print(dataset, n, "maximum retrieval recall", 100 * hits.max() / len(gt))
        assert not old
        ev.write_csv(out / f"{dataset.lower()}_pr.csv", pr)
        print(dataset, len(pr), "points, max pair recall", max(r["recall"] for r in pr))
    assert not traffic and len(marked) == len(opkeys) == 24 and len(ops) == len(pr_ops) == 44
    assert next(r["verified_pairs"] for r in marked if r["variant"] == "Ours" and r["n_seq"] == 10) == {1: 1432, 5: 14194}[tau]
    ev.write_csv(out / "pr_operating_points.csv", pr_ops)
    ev.write_csv(out / f"inlier_curves_{tau}s.csv", comm)
    ev.write_csv(out / f"inlier_operating_points_{tau}s.csv", marked)
    print("All previous query counts and precision reproduced. System evaluator matched at",
          len(pr_ops) + len(marked), "operating points.")

    # Use identical score matching for the ablations. The cached LM graphs,
    # message costs and PnP decisions are independent of the recall tolerance.
    credit = partial(pair_credits, tau=tau)
    comparison = [dict(r, credited_loops=r["verified_pairs"]) for r in comm]
    lcd.frame_ablation(campus_gt, choices, cache, valid, comparison, directory=out, credit_fn=credit)
    lcd.sensitivity(campus_gt, campus, cache, every, valid, poses["Campus"], body,
                    [r for r in comparison if key(r) in opkeys], directory=out, credit_fn=credit, unit="pairs")


if __name__ == "__main__":
    run(*arguments())
