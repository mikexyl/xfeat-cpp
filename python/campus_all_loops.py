#!/usr/bin/env python3
"""Campus causal communication sweep with local and remote loop closures."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import campus_orb_bow as orb
import numpy as np
from campus_orb_bow import ev, fc, score

OUT = Path("output/campus_all_loops")
MIT = orb.ROOT / "mit"
NAMES = {(method, mode): name for name, method, mode, _, _ in ev.VARIANTS}
LOCAL_GAP = 30_000_000_000


def orb_local(n):
    """One best positive raw MIT DBoW2 score per eligible query in its own history."""
    query = [r for r in score.read_csv(OUT / "orb/queries.csv") if int(r["n_seq"]) == n]
    original = [r for r in score.read_csv(MIT / "queries.csv") if int(r["n_seq"]) == n]
    assert sorted(map(dict_key, query)) == sorted(map(dict_key, original))
    robot = np.array([int(r["robot"]) for r in query])
    stamp = np.array([int(r["stamp_ns"]) for r in query])
    values = np.fromfile(OUT / f"orb/pairs_{n}.f64", dtype=np.float64)
    assert len(values) == len(query) * (len(query) - 1) // 2 and np.isfinite(values).all()
    # Confirm the matrix reproduces the scores of the original cross-robot winners.
    idx = {(int(r), int(t)): i for i, (r, t) in enumerate(zip(robot, stamp))}
    for row in score.read_csv(MIT / "retrieval.csv"):
        if int(row["n_seq"]) != n:
            continue
        i, j = sorted(idx[int(row[p + "_robot"]), int(row[p + "_ns"])] for p in ("earlier", "later"))
        assert abs(values[j * (j - 1) // 2 + i] - float(row["bow_score"])) < 1e-12
    for j in range(1, len(query)):
        eligible = np.flatnonzero((robot[:j] == robot[j]) & (stamp[j] - stamp[:j] >= LOCAL_GAP))
        if not len(eligible):
            continue
        base = j * (j - 1) // 2
        i = eligible[np.argmax(values[base + eligible])]
        if values[base + i] > 0:
            name = orb.ROBOTS[robot[j]]
            yield (name, int(stamp[j]), name, int(stamp[i])), float(values[base + i])


def dict_key(row):
    return tuple(row[k] for k in ("robot", "stamp_ns", "features", "words"))


def detections(n, include_remote=True):
    groups = defaultdict(list)
    with (fc.SWEEP / f"detections_nseq_{n}.csv").open() as f:
        for row in csv.DictReader(f):
            label = NAMES.get((row["method"], row["evaluation_mode"]))
            q, m = row["second_dataset"], row["first_dataset"]
            if not label or (not include_remote and q != m):
                continue
            tq, tm = (ev.stamp_ns(row[s + "_image"]) for s in ("second", "first"))
            # Same rule as the PR benchmark. A refined pair inside the exclusion
            # interval is ineligible even if its sequence endpoints are far apart.
            if q == m and tq - tm < LOCAL_GAP:
                continue
            groups[label].append(((q, tq, m, tm), float(row["retrieval_score"])))
    groups[orb.LABEL] = list(orb_local(n))
    if include_remote:
        groups[orb.LABEL].extend(
            (orb.key(r), float(r["bow_score"]))
            for r in score.read_csv(MIT / "retrieval.csv")
            if int(r["n_seq"]) == n
        )
    return groups


def prepare():
    needed = set()
    for n in fc.LENGTHS:
        groups = detections(n, False)
        print(n, {m: len(rows) for m, rows in groups.items()})
        for rows in groups.values():
            needed.update(key for key, _ in rows)
    with (OUT / "pairs.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pair_id", "query_robot", "query_stamp_ns", "match_robot", "match_stamp_ns"])
        writer.writerows((3000000 + i, *key) for i, key in enumerate(sorted(needed)))
    print(len(needed), "unique on-board checks")


def verify():
    orb.OUT = OUT
    orb.verify()


def ground_truth(n):
    refs = defaultdict(list)
    for row in score.read_csv(fc.SWEEP / f"ground_truth_loops_nseq_{n}.csv"):
        q, tq = row["query_dataset"], float(row["query_timestamp"])
        m, tm = row["reference_dataset"], float(row["reference_timestamp"])
        assert q != m or tq - tm >= 30
        refs[q, tq].append((m, tm))
    return refs


def sweep(n, label, items, loops, cache, valid, poses, old, op):
    """Score the union of recovered queries. Keep local and remote credits for auditing."""
    local, remote = [], []
    by_scope = {}
    for same in (False, True):
        subset = [(k, v) for k, v in items if (k[0] == k[2]) == same]
        before, after, accepted = [], [], []
        for k, v in subset:
            q, tq, m, tm = k
            if score.within_gt_limits(poses.nearest(q, tq * 1e-9), poses.nearest(m, tm * 1e-9)):
                before.append((k, v))
            if cache[k]["verified"] == "1":
                accepted.append(v)
            if k in valid:
                after.append((k, v))
        by_scope[same] = (fc.credit(loops, before), fc.credit(loops, after))
        (local if same else remote).extend(v for _, v in subset)
        if not same:
            verified_cross = accepted
            inliers_cross = [v for _, v in after]
            correct_cross = [v for _, v in before]
    is_orb = label == orb.LABEL
    cuts = np.array(sorted((float(r["threshold"]) for r in old), reverse=True))
    if is_orb:
        # Local-only score changes can move recall vertically at fixed network traffic.
        cuts = np.unique(np.r_[cuts, local])[::-1]
    assert np.all(np.diff(cuts) < 0)
    cutoffs = cuts if is_orb else cuts - 1e-9

    def count(values):
        return len(values) - np.sort(values).searchsorted(cutoffs)

    inter_n, intra_n = count(remote), count(local)
    accepted, inliers, correct = map(count, (verified_cross, inliers_cross, correct_cross))
    inter0, inter1 = by_scope[False]
    intra0, intra1 = by_scope[True]
    raw_inter, valid_inter, raw_intra, valid_intra = map(count, (inter0, inter1, intra0, intra1))
    before = count(np.maximum(inter0, intra0))
    after = count(np.maximum(inter1, intra1))
    assert np.all((before >= raw_inter) & (before >= raw_intra) & (before <= raw_inter + raw_intra))
    assert np.all((after >= valid_inter) & (after >= valid_intra) & (after <= valid_inter + valid_intra))
    if is_orb:
        query_bytes = sum(
            (8 + 8 * int(r["words"])) * int(r["robot"])
            for r in score.read_csv(MIT / "queries.csv")
            if int(r["n_seq"]) == n
        )
        per_candidate = fc.comm.PAYLOADS["JIST"][1]
    else:
        (payload,) = [v[3] for v in ev.VARIANTS if v[0] == label]
        descriptor, vlc, bundle = fc.comm.PAYLOADS[payload]
        query_bytes = (
            fc.comm.descriptor_receptions(fc.comm.query_counts(fc.SWEEP / f"pr_nseq_{n}.log")) * descriptor
        )
        per_candidate = vlc + bundle
    mb = (query_bytes + inter_n * per_candidate) / 1e6
    # Validate the entire original communication curve before admitting the new one.
    originals = {float(r["threshold"]): r for r in old}
    assert len(originals) == len(old)
    rows = []
    for i, t in enumerate(cuts):
        total = round(float(mb[i]), 7 if is_orb else 3)
        if t in originals:
            r = originals[t]
            expected = (
                int(r["candidates"]),
                int(r["true_candidates"]),
                int(r["pnp_accepted"]),
                int(r["inlier_transforms"]),
                int(r["credited_loops"]),
                float(r["unverified_recall"]),
                float(r["pnp_inlier_recall"]),
                float(r["total_mb"]),
            )
            actual = (
                inter_n[i],
                correct[i],
                accepted[i],
                inliers[i],
                valid_inter[i],
                fc.pct(int(raw_inter[i]), 1406),
                fc.pct(int(valid_inter[i]), 1406),
                total,
            )
            assert expected == actual, (n, label, t, expected, actual)
        rows.append(
            {
                "n_seq": n,
                "variant": label,
                "mode": "raw",
                "threshold": t,
                "total_mb": total,
                "gt_loops": len(loops),
                "inter_candidates": inter_n[i],
                "intra_candidates": intra_n[i],
                "recall_tolerance_s": fc.TAU,
                "rotation_threshold_deg": fc.ANGLE,
                "unverified_inter": raw_inter[i],
                "unverified_intra": raw_intra[i],
                "unverified_credited": before[i],
                "unverified_recall": fc.pct(int(before[i]), len(loops)),
                "verified_inter": valid_inter[i],
                "verified_intra": valid_intra[i],
                "credited_loops": after[i],
                "pnp_inlier_recall": fc.pct(int(after[i]), len(loops)),
            }
        )
    (marker,) = [r for r in rows if r["threshold"] == op]
    print(
        n,
        label,
        marker["total_mb"],
        "MB",
        marker["unverified_recall"],
        marker["pnp_inlier_recall"],
        "verified:",
        marker["verified_inter"],
        "remote,",
        marker["verified_intra"],
        "local,",
        marker["credited_loops"],
        "union. Peak recall:",
        rows[-1]["unverified_recall"],
        rows[-1]["pnp_inlier_recall"],
    )
    return rows, marker


def evaluate(code_logs):
    groups = {n: detections(n) for n in fc.LENGTHS}
    keys = {k for g in groups.values() for series in g.values() for k, v in series}
    cache = ev.load_verification(OUT / "verified.csv")
    assert set(cache) == {k for k in keys if k[0] == k[2]}
    for path in [fc.REPLAY / "verified_salad.csv", MIT / "all_verified.csv"]:
        with path.open() as f:
            for r in csv.DictReader(f):
                k = fc.replay_key(r)
                if k in keys:
                    if k in cache:
                        assert r == cache[k]
                    cache[k] = r
    assert set(cache) == keys and len({r["pair_id"] for r in cache.values()}) == len(keys)
    assert all(float(r["query_offset_s"]) == float(r["match_offset_s"]) == 0 for r in cache.values())
    poses = ev.Poses(orb.IMAGES)
    valid = fc.inlier_pairs(cache, keys, np.loadtxt(MIT / "body_from_gt.txt"), poses, code_logs)
    print(len(keys), "unique pairs,", len(valid), "inliers")
    old = defaultdict(list)
    for r in score.read_csv(fc.SCORES / "inlier_curves_1s.csv") + score.read_csv(MIT / "curves.csv"):
        if r.get("mode", "raw") == "raw" and int(r["n_seq"]) in fc.LENGTHS:
            old[score.key(r)].append(r)
    ops = {
        score.key(r): float(r["threshold"])
        for r in score.read_csv(fc.SCORES / "inlier_operating_points_1s.csv")
        + score.read_csv(MIT / "points.csv")
        if r.get("point", "raw_at_ours_cap") == "raw_at_ours_cap"
    }
    all_rows, points = [], []
    for n, g in groups.items():
        loops = ground_truth(n)
        assert len(loops) == 1734 and len(ev.gt_loops(fc.SWEEP, n)) == 1406
        assert len(g) == 6
        for name, items in g.items():
            rows, point = sweep(n, name, items, loops, cache, valid, poses, old[n, name], ops[n, name])
            all_rows.extend(rows)
            points.append(point)
    print("Validated", sum(map(len, old.values())), "original points")
    ev.write_csv(OUT / "inlier_curves_1s.csv", all_rows)
    ev.write_csv(OUT / "inlier_operating_points_1s.csv", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "verify", "score"])
    parser.add_argument(
        "--code-logs", type=Path, default=Path.home() / "workspaces/kimera_noetic_ws/src/code-logs"
    )
    args = parser.parse_args()
    if args.stage == "score":
        evaluate(args.code_logs)
    elif args.stage == "prepare":
        prepare()
    else:
        verify()
