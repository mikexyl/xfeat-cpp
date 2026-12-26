"""Rescore inter-robot LCD on the existing VIO replay with the system's spatial limits.

Run from xfeat_hier_vpr with the code-logs environment. Inputs are the retrieval,
verification and traffic caches used by plot_inter_robot_vpr.py and eval_frame_choices.py.
Only the eligibility rule changes. The LCD time grid, distinct query convention and
pose-error test are retained. All products go to a separate preview directory.
"""

import csv
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import campus_all_loops as joint
import numpy as np
import plot_causal_pr as pr
import plot_inter_robot_vpr as inter
import plot_yaw_threshold as yaw
from campus_all_loops import ev, fc, orb, score
from scipy.spatial.transform import Rotation

OUT = Path("output/inter_robot_10m_25m_30deg")
PREVIOUS = inter.OUT
XY, Z, ANGLE = 10.0, 25.0, 30.0
COS = np.cos(np.deg2rad(ANGLE) / 2)
ROOTS = {"Campus": orb.IMAGES, "GrAco": Path("/data/graco")}
POLICIES = ("last", "middle", "refined", "select")


def make_gt(dataset, poses):
    """Retain original sample timestamps and orientation of the ordered robot pairs."""
    sys.path.insert(0, str(inter.CODE_LOGS))
    from extract_gt_loops import find_loops

    source = fc.SWEEP if dataset == "Campus" else pr.GRACO
    old = ev.gt_loops(source, 10)
    names = sorted({q for q, _ in old} | {m for refs in old.values() for m, _ in refs})
    if dataset == "GrAco":
        names = [f"ground-{i:02d}" for i in range(1, 7)]
    assert len(names) == 6
    tracks, lookup = {}, {}
    for name in names:
        path = ROOTS[dataset] / f"{name}.txt"
        t, xyz, _ = yaw.sampled_trajectory(path, 1.0)
        # Adjacent sample times can select the same pose across a logging gap.
        t, idx = np.unique(t, return_index=True)
        xyz = xyz[idx]
        full = poses.get(name)
        p = full[np.searchsorted(full[:, 0], t)]
        assert np.array_equal(xyz, p[:, 1:4])
        ns = np.rint(t * 1e9).astype(np.int64)
        tracks[name] = (ns, xyz, p[:, 4:8])
        for time, a in zip(ns, p):
            lookup[name, int(time)] = a
    # Independent reference checks. First reproduce the original C++ 5 m / yaw pairs.
    # Then cross-check the system extractor with world-frame distances and |q1 dot q2|.
    control = set()
    expected = set()
    for i, q in enumerate(names):
        tq, xq, qq = tracks[q]
        for m in names[:i]:
            tm, xm, qm = tracks[m]
            dx = xq[:, None, 0] - xm[None, :, 0]
            dy = xq[:, None, 1] - xm[None, :, 1]
            a, b = np.nonzero(dx * dx + dy * dy <= XY**2)
            for u, v in zip(a, b):
                qa, mb = lookup[q, tq[u]], lookup[m, tm[v]]
                if score.within_gt_limits(qa, mb):
                    control.add((q, round(float(qa[0]), 6), m, round(float(mb[0]), 6)))
            qa = qq[a] / np.linalg.norm(qq[a], axis=1)[:, None]
            mb = qm[b] / np.linalg.norm(qm[b], axis=1)[:, None]
            keep = (np.abs(xq[a, 2] - xm[b, 2]) <= Z) & (abs((qa * mb).sum(axis=1)) >= COS)
            expected.update((q, int(tq[u]), m, int(tm[v])) for u, v in zip(a[keep], b[keep]))
    ref = {(q, tq, m, tm) for (q, tq), refs in old.items() for m, tm in refs}
    assert control == ref, (len(control), len(ref), list(control ^ ref)[:3])
    found = find_loops(tracks, XY, Z, np.deg2rad(ANGLE))
    actual = {(r["robot_j"], r["timestamp_j_ns"], r["robot_i"], r["timestamp_i_ns"]) for r in found}
    assert actual == expected and len(actual) == len(found), (
        len(actual),
        len(expected),
        len(found),
        list(actual ^ expected)[:3],
    )
    loops = defaultdict(list)
    with (OUT / f"{dataset.lower()}_gt.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "query_robot",
                "query_s",
                "reference_robot",
                "reference_s",
                "horizontal_m",
                "vertical_m",
                "rotation_deg",
            ]
        )
        for q, t, m, s in sorted(actual):
            a, b = lookup[q, t], lookup[m, s]
            tq, tm = round(float(a[0]), 6), round(float(b[0]), 6)
            loops[q, tq].append((m, tm))
            rot = (Rotation.from_quat(a[4:]).inv() * Rotation.from_quat(b[4:])).magnitude()
            writer.writerow(
                [q, tq, m, tm, np.linalg.norm(a[1:3] - b[1:3]), abs(a[3] - b[3]), np.rad2deg(rot)]
            )
    print(dataset, "old queries/pairs", len(old), len(ref), "new", len(loops), len(actual))
    return old, loops


def geometric_tests(poses):
    @lru_cache(None)
    def sample(q, t):
        p = poses.nearest(q, t * 1e-9)
        return p, p[4:8] / np.linalg.norm(p[4:8])

    @lru_cache(None)
    def evaluate(k):
        q, t, m, s = k
        a, qa = sample(q, t)
        b, qb = sample(m, s)
        assert q > m
        new = np.hypot(a[1] - b[1], a[2] - b[2]) <= XY and abs(a[3] - b[3]) <= Z and abs(qa @ qb) >= COS
        return score.within_gt_limits(a, b), new

    return evaluate


def replay_inputs():
    """Keep the retrieval scores, selected frames, GV outputs, and body calibration fixed."""
    groups = {}
    required = set()
    choices = {}
    for n in fc.LENGTHS:
        groups[n] = {
            name: [(k, v) for k, v in items if k[0] != k[2]] for name, items in joint.detections(n).items()
        }
        required.update(k for items in groups[n].values() for k, _ in items)
        choices[n] = fc.choices("replay", n)
        required.update(fc.pair(r, p) for r in choices[n] for p in ("last", "middle", "refined", "rank2"))
    every = []
    for r in ev.read_detections(fc.SWEEP, 0):
        if (
            r["method"] == "MixVPR"
            and r["evaluation_mode"] == "every-frame"
            and float(r["retrieval_score"]) >= 0.4 - 1e-9
        ):
            k = (
                r["second_dataset"],
                ev.stamp_ns(r["second_image"]),
                r["first_dataset"],
                ev.stamp_ns(r["first_image"]),
            )
            every.append(k)
            required.add(k)
    cache = {}
    for path in [fc.REPLAY / "verified_salad.csv", joint.MIT / "all_verified.csv", fc.OUT / "verified.csv"]:
        with path.open() as f:
            for r in csv.DictReader(f):
                k = fc.replay_key(r)
                if k in required:
                    if k in cache:
                        assert all(r[col] == cache[k][col] for col in ("verified", "pnp_inliers"))
                        continue
                    cache[k] = r
    assert required == cache.keys()
    assert all(float(r["query_offset_s"]) == float(r["match_offset_s"]) == 0 for r in cache.values())
    print(len(cache), "unique replayed inter-robot frame pairs")
    return groups, choices, cache, every


def score_curves(dataset, groups, testing, gt, valid, traffic):
    """Recreate the published sweep as a control, then rescore the identical candidates."""
    previous = defaultdict(list)
    for r in score.read_csv(PREVIOUS / f"{dataset.lower()}_pr.csv"):
        previous[int(r["n_seq"]), r["method"]].append(r)
    results, communication = [], []
    for n in fc.LENGTHS:
        if dataset == "GrAco":
            _, data, _ = pr.graco_data(n, scope="inter")
            data = {name: [(k, v) for k, v in items if k[0] != k[2]] for name, items in data.items()}
        else:
            data = groups[n]
        for name, items in data.items():
            display = pr.pc.DISPLAY if name == orb.LABEL else name
            refs = previous.pop((n, display))
            cuts = np.array([float(r["threshold"]) for r in refs])
            assert np.all(np.diff(cuts) < 0)
            cutoffs = cuts if name == orb.LABEL else cuts - 1e-9

            def count(values, cutoffs=cutoffs):
                vals = np.sort(values)
                return len(vals) - vals.searchsorted(cutoffs)

            total = count([v for _, v in items])
            passed = [(k, v) for k, v in items if k in valid]
            bits = [testing(k) for k, _ in items]
            for phase, loops in enumerate(gt):
                good = [item for item, mask in zip(items, bits) if mask[phase]]
                correct = count([v for _, v in good])
                hits = count(fc.credit(loops, good))
                assert np.all(correct <= total) and np.all(hits <= len(loops))
                if dataset == "Campus":
                    verified = count(fc.credit(loops, passed))
                for i, (r, cut) in enumerate(zip(refs, cuts)):
                    assert int(total[i]) == int(r["inter_candidates"]) and int(r["intra_candidates"]) == 0
                    if phase == 0:
                        assert (
                            int(r["gt_queries"]),
                            int(r["correct_pairs"]),
                            int(r["credited_queries"]),
                        ) == (len(loops), correct[i], hits[i]), (dataset, n, display, cut, "old PR")
                    else:
                        results.append(
                            {
                                "dataset": dataset,
                                "n_seq": n,
                                "method": display,
                                "threshold": cut,
                                "inter_candidates": int(total[i]),
                                "intra_candidates": 0,
                                "correct_pairs": int(correct[i]),
                                "credited_queries": int(hits[i]),
                                "gt_queries": len(loops),
                                "recall": 100.0 * hits[i] / len(loops),
                                "precision": 100.0 * correct[i] / total[i] if total[i] else np.nan,
                            }
                        )
                    if dataset != "Campus":
                        continue
                    old = traffic[n, name, cut]
                    assert int(old["inter_candidates"]) == total[i]
                    if phase == 0:
                        assert (int(old["unverified_credited"]), int(old["credited_loops"])) == (
                            hits[i],
                            verified[i],
                        )
                    else:
                        communication.append(
                            {
                                "n_seq": n,
                                "variant": name,
                                "mode": "raw",
                                "threshold": cut,
                                "total_mb": float(old["total_mb"]),
                                "gt_loops": len(loops),
                                "inter_candidates": int(total[i]),
                                "intra_candidates": 0,
                                "recall_tolerance_s": fc.TAU,
                                "rotation_threshold_deg": fc.ANGLE,
                                "unverified_inter": int(hits[i]),
                                "unverified_intra": 0,
                                "unverified_credited": int(hits[i]),
                                "unverified_recall": fc.pct(int(hits[i]), len(loops)),
                                "verified_inter": int(verified[i]),
                                "verified_intra": 0,
                                "credited_loops": int(verified[i]),
                                "pnp_inlier_recall": fc.pct(int(verified[i]), len(loops)),
                            }
                        )
    assert not previous
    print(
        dataset,
        len(results),
        "old PR values reproduced; new maximum recall",
        max(r["recall"] for r in results),
    )
    ev.write_csv(OUT / f"{dataset.lower()}_pr.csv", results)
    return results, communication


def frame_ablation(loops, choices, cache, valid, comm, *, directory=OUT, credit_fn=fc.credit):
    old = {
        (int(r["n_seq"]), r["policy"], float(r["threshold"])): r
        for r in score.read_csv(fc.OUT / "curves.csv")
    }
    by_key = {(r["n_seq"], r["variant"], r["threshold"]): r for r in comm}
    rows = []
    for n in fc.LENGTHS:
        thresholds = sorted((t for sn, name, t in by_key if sn == n and name == "Ours"), reverse=True)
        assert len(thresholds) == 60
        for p in POLICIES:
            sweep, _ = fc.summarize(n, choices[n], p, loops, cache, valid, thresholds, credit_fn)
            for r in sweep:
                ref = old[n, r["policy"], r["threshold"]]
                for field in (
                    "total_mb",
                    "sequence_matches",
                    "attempts",
                    "pnp_accepted",
                    "inlier_transforms",
                ):
                    assert float(ref[field]) == r[field]
                if p in ("refined", "last"):
                    c = by_key[n, "Ours" if p == "refined" else "JIST", r["threshold"]]
                    assert (c["credited_loops"], c["total_mb"]) == (r["credited_loops"], r["total_mb"])
            rows.extend(sweep)
    ev.write_csv(directory / "curves.csv", rows)
    marker = [r for r in rows if r["threshold"] == fc.OP]
    ev.write_csv(directory / "frame_operating_points.csv", marker)
    # Eligibility affects the evaluation only. The original accepted edges and LM results are unchanged.
    original = score.read_csv(fc.OUT / "pose_graphs/lm/summary.csv")
    graph = []
    for row in original:
        if row["protocol"] != "fixed" or int(row["n_seq"]) != 10 or row["policy"] == "Top-2 retry":
            continue
        (r,) = [r for r in marker if r["policy"] == row["policy"] and r["n_seq"] == 10]
        for key in ("sequence_matches", "pnp_accepted", "inlier_transforms", "total_mb", "threshold"):
            assert float(row[key]) == r[key]
        graph.append({**row, **r})
    assert len(graph) == 4
    ev.write_csv(directory / "summary.csv", graph)
    print(
        "Frame ablation", len(rows), "scores. 10 kf:", [(r["policy"], r["pnp_inlier_recall"]) for r in graph]
    )


def evaluate():
    assert fc.TAU == 1 and fc.ANGLE == 10
    OUT.mkdir(parents=True, exist_ok=True)
    poses = {d: ev.Poses(p) for d, p in ROOTS.items()}
    gt = {d: make_gt(d, p) for d, p in poses.items()}
    groups, choices, cache, every = replay_inputs()
    body = np.loadtxt(joint.MIT / "body_from_gt.txt")
    valid = fc.inlier_pairs(cache, set(cache), body, poses["Campus"], inter.CODE_LOGS)
    print(len(valid), "valid transforms")

    def key(r):
        return int(r["n_seq"]), r["variant"], float(r["threshold"])

    old = {key(r): r for r in score.read_csv(PREVIOUS / "inlier_curves_1s.csv")}
    marks = {key(r) for r in score.read_csv(PREVIOUS / "inlier_operating_points_1s.csv")}
    campus, comm = score_curves("Campus", groups, geometric_tests(poses["Campus"]), gt["Campus"], valid, old)
    graco, _ = score_curves("GrAco", {}, geometric_tests(poses["GrAco"]), gt["GrAco"], set(), {})
    ops = [r for r in comm if key(r) in marks]
    assert len(ops) == 24 and len(comm) == len(old) == len(campus)
    ev.write_csv(OUT / "inlier_curves_1s.csv", comm)
    ev.write_csv(OUT / "inlier_operating_points_1s.csv", ops)
    pts = {(n, pr.pc.DISPLAY if name == orb.LABEL else name): t for n, name, t in marks}
    combined = []
    for r in campus + graco:
        if r["method"] == pr.pc.DISPLAY and r["dataset"] == "GrAco":
            continue
        if r["threshold"] == pts[r["n_seq"], r["method"]]:
            combined.append(r)
    ev.write_csv(OUT / "pr_operating_points.csv", combined)
    print(
        "Ours:",
        [(r["n_seq"], r["unverified_recall"], r["pnp_inlier_recall"]) for r in ops if r["variant"] == "Ours"],
    )
    frame_ablation(gt["Campus"][1], choices, cache, valid, comm)
    return gt["Campus"][1], groups, cache, every, valid, poses["Campus"], body, ops


def sensitivity(gt, groups, cache, every, valid, poses, body, ops, *, directory=OUT, credit_fn=fc.credit, unit="queries"):
    """Min. rotation error covering each ground-truth item among translation inliers for R1.Q4."""
    ref = {r["variant"]: r for r in ops if r["n_seq"] == 15}
    grid = np.unique(np.r_[np.geomspace(0.5, 180, 61), 1, 2, 5, 10, 30])
    out = []
    for label, _, _, n, _, _ in yaw.SERIES:
        selected = (
            every if n == 0 else [k for k, v in groups[15][label] if v >= ref[label]["threshold"] - 1e-9]
        )
        angular = []
        credited = []
        for k in selected:
            r = cache[k]
            if r["verified"] != "1":
                continue
            q, tq, m, tm = k
            a = ev.pose_matrix(poses.nearest(q, tq * 1e-9))
            b = ev.pose_matrix(poses.nearest(m, tm * 1e-9))
            delta = body @ a[:3, :3].T @ (b[:3, 3] - a[:3, 3])
            rot = body @ a[:3, :3].T @ b[:3, :3] @ body.T
            est = np.array([[float(r[f"T{i}{j}"]) for j in range(4)] for i in range(3)])
            err = np.rad2deg(Rotation.from_matrix(rot.T @ est[:, :3]).magnitude())
            angular.append(err)
            trans_ok = np.linalg.norm(est[:, 3] - delta) <= max(2.0, 0.1 * np.linalg.norm(delta))
            assert (k in valid) == (trans_ok and err <= fc.ANGLE)
            if trans_ok:
                credited.append((k, -err))
        required = -credit_fn(gt, credited)
        for t in grid:
            hits = int(np.count_nonzero(required <= t))
            if n != 0 and t == 10:
                assert hits == ref[label]["credited_loops"]
            out.append(
                {
                    "series": label,
                    "rotation_threshold_deg": float(t),
                    f"credited_{unit}": hits,
                    f"gt_{unit}": len(required),
                    "recall_percent": 100 * hits / len(required),
                }
            )
        print(
            label,
            "median/p90",
            np.percentile(angular, [50, 90]).round(3),
            "10 and 30 degrees:",
            [(int(x), int((required <= x).sum())) for x in [10, 30]],
        )
    ev.write_csv(directory / "rotation_inlier_threshold.csv", out)


if __name__ == "__main__":
    sensitivity(*evaluate())
