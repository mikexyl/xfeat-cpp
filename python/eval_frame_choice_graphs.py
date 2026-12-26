#!/usr/bin/env python3
"""Export the Campus frame-choice graphs, fit them with centralized LM and score joint ATE."""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import gtsam as g

ROOT = Path("output/frame_choice_ablation/pose_graphs/lm")
ROBOTS = ("hathor", "sparkal1", "sparkal2", "thoth", "acl_jackal", "acl_jackal2")
PAPER = Path("/data/sbslam-incremental-ablation")
# CPn_static.txt, in GTSAM rotation-first order.
COV = {"odom": [0.01]*6, "loop": [1]*3 + [100]*3}


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_weights():
    observed = set()
    with (PAPER / "schedules/CPn_static.txt").open() as src:
        for line in src:
            if not line.startswith("FACTOR "):
                continue
            p = line.split()
            kind = "odom" if p[2] == p[4] and abs(int(p[3])-int(p[5])) == 1 else "loop"
            observed.add(kind)
            np.testing.assert_allclose(np.array(p[14:], float).reshape(6, 6), np.diag(COV[kind]))
    assert observed == set(COV)


def pose(row):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([float(row["q"+k]) for k in "xyzw"]).as_matrix()
    T[:3, 3] = [float(row["t"+k]) for k in "xyz"]
    return T


def atlas():
    import eval_frame_choices as fc

    assert tuple(fc.comm.SLAM_ROBOT_ORDER) == ROBOTS
    nodes, odom, fixed, by_time, by_id = [], [], [], {}, {}
    for rid, robot in enumerate(ROBOTS):
        folder = fc.REPLAY / "logs" / robot
        base = len(nodes)
        for i, r in enumerate(read(folder / "kimera_distributed_submaps.csv")):
            assert int(r["submap_id"]) == i
            nodes.append(dict(vertex=base+i, robot=robot, submap=i, stamp_ns=int(r["submap_stamp_ns"])))
            odom.append(pose(r))
            if i:
                fixed.append((base+i-1, base+i, np.linalg.inv(odom[-2]) @ odom[-1], "odom"))
        for r in read(folder / "kimera_distributed_keyframes.csv"):
            k, ns = int(r["keyframe_id"]), int(r["keyframe_stamp_ns"])
            vertex = base + int(r["submap_id"])
            assert nodes[vertex]["robot"] == robot and (robot, ns) not in by_time
            by_time[robot, ns] = by_id[rid, k] = (vertex, pose(r))
    intra = {}
    for robot in ROBOTS:
        for r in read(fc.REPLAY / "logs" / robot / "loop_closures.csv"):
            if r["robot1"] != r["robot2"] or r["outcome"] != "verified":
                continue
            rid = int(r["robot1"])
            i, A = by_id[rid, int(r["pose1"])]
            j, B = by_id[rid, int(r["pose2"])]
            if abs(i-j) > 1:
                intra.setdefault((i, j), (i, j, A @ pose(r) @ np.linalg.inv(B), "loop"))
    fixed += list(intra.values())
    print(f"{len(nodes)} submaps, {len(by_time)} keyframes, {len(intra)} fixed intra-robot loops")
    return nodes, np.array(odom), fixed, by_time


def candidates():
    import eval_frame_choices as fc

    starts = {r: min(int(p.stem) for p in
                     (Path("/data/campus_kf_all") / (r+"_images") / "camera_left_image_raw").glob("*.jpg"))
              for r in ROBOTS}

    def available(row):
        return max(fc.ev.stamp_ns(row[f"last_{side}_image"])-starts[row[side+"_dataset"]]
                   for side in ("first", "second"))

    records = [dict(protocol="fixed", cap_mb="", **r) for r in read(fc.OUT / "operating_points.csv")]
    for r in read(fc.OUT / "matched_budgets.csv"):
        if r.pop("budget_metric") == "total_mb":
            cap = r.pop("budget")
            assert float(r["total_mb"]) <= float(cap)
            records.append(dict(protocol="capped", cap_mb=cap, **r))
    names = {v: k for k, v in fc.LABEL.items()}
    data, needed = {}, set()
    for n in fc.LENGTHS:
        low = min(float(r["threshold"]) for r in records if int(r["n_seq"]) == n)
        rows = [r for r in fc.choices("replay", n) if float(r["sequence_score"]) >= low-1e-9]
        data[n] = sorted(rows, key=available)
        needed.update(fc.pair(r, mode) for r in rows for mode in ("last", "middle", "refined", "rank2"))
    replay = {}
    for src in (fc.REPLAY/"verified_salad.csv", fc.OUT/"verified.csv"):
        with src.open() as f:
            for r in csv.DictReader(f):
                key = fc.replay_key(r)
                if key in needed and r["pnp_direction"] != "missing":
                    replay[key] = r
    assert needed == replay.keys(), len(needed - replay.keys())
    for r in records:
        n, policy, t = int(r["n_seq"]), names[r["policy"]], float(r["threshold"])
        r["graph"] = f"n{n}_{policy}_{round(t*100):03d}"
        yield r, [a for a in data[n] if float(a["sequence_score"]) >= t-1e-9], policy, replay


def inter_loops(record, rows, policy, replay, frames):
    import eval_frame_choices as fc

    loops, audit, attempts = {}, [], 0
    for row in rows:
        key, extra, _ = fc.select_match(row, policy, replay)
        attempts += 1 + extra
        if key is None:
            continue
        v = replay[key]
        q, tq, m, tm = key
        i, A = frames[q, tq]
        j, B = frames[m, tm]
        used = (i, j) not in loops
        assert (j, i) not in loops and q != m
        audit.append(dict(first_sequence=row["first_sequence"], second_sequence=row["second_sequence"],
                          score=row["sequence_score"], pair_id=v["pair_id"], query=q, query_ns=tq,
                          match=m, match_ns=tm, second_attempt=int(extra), pnp_inliers=v["pnp_inliers"],
                          rank2_chosen=int(extra and key == fc.pair(row, "rank2")), src=i, dst=j, kept=int(used)))
        if used:
            T = np.eye(4)
            T[:3] = [[float(v[f"T{a}{b}"]) for b in range(4)] for a in range(3)]
            T[:3, :3] = Rotation.from_matrix(T[:3, :3]).as_matrix()
            loops[i, j] = (i, j, A @ T @ np.linalg.inv(B), "loop")
    for k, count in (("sequence_matches", len(rows)), ("attempts", attempts), ("pnp_accepted", len(audit))):
        assert int(record[k]) == count, (record["graph"], k, count, record[k])
    return list(loops.values()), audit


def initialize(nodes, poses, audit, loops):
    # Anchor robot frames by a maximum spanning tree of PnP inlier counts.
    origins = {ROBOTS[0]: np.linalg.inv(poses[0])}
    ranked = sorted(zip([a for a in audit if a["kept"]], loops),
                    key=lambda p: -int(p[0]["pnp_inliers"]))
    while len(origins) < len(ROBOTS):
        for a, (i, j, T, _) in ranked:
            q, m = a["query"], a["match"]
            if (q in origins) == (m in origins):
                continue
            if m in origins:
                i, j, q, m, T = j, i, m, q, np.linalg.inv(T)
            origins[m] = origins[q] @ poses[i] @ T @ np.linalg.inv(poses[j])
            break
        else:
            raise ValueError(f"Disconnected graph, reached {list(origins)}")
    return np.array([origins[n["robot"]] @ T for n, T in zip(nodes, poses)])


def numbers(x):
    return " ".join(format(a, ".16g") for a in x)


def xyzw(poses):
    return np.column_stack([poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_quat()])


def g2o(path, poses, edge_text):
    with path.open("w") as f:
        for k, row in enumerate(xyzw(poses)):
            f.write(f"VERTEX_SE3:QUAT {k} {numbers(row)}\n")
        f.write(edge_text)


def edge_lines(edges):
    weights = {k: numbers(np.diag(1/np.roll(cov, 3))[np.triu_indices(6)]) for k, cov in COV.items()}
    measurements = xyzw(np.array([a[2] for a in edges]))
    return "".join(f"EDGE_SE3:QUAT {i} {j} {numbers(row)} {weights[kind]}\n"
                   for (i, j, _, kind), row in zip(edges, measurements))


def export():
    ROOT.mkdir(parents=True, exist_ok=True)
    check_weights()
    nodes, odom, fixed, frames = atlas()
    write(ROOT/"nodes.csv", nodes)
    common = edge_lines(fixed)
    manifest, seen = [], {}
    for record, rows, policy, replay in candidates():
        name = record["graph"]
        if name not in seen:
            dest = ROOT/name
            dest.mkdir(exist_ok=True)
            loops, audit = inter_loops(record, rows, policy, replay, frames)
            start = initialize(nodes, odom, audit, loops)
            write(dest/"loops.csv", audit)
            g2o(dest/"input.g2o", start, common + edge_lines(loops))
            seen[name] = dict(poses=len(nodes), odom=len(nodes)-len(ROBOTS),
                              intra=len(fixed)-len(nodes)+len(ROBOTS), inter=len(loops),
                              rank2_kept=sum(r["kept"]*r["rank2_chosen"] for r in audit))
        manifest.append(dict(**record, **seen[name]))
    write(ROOT/"manifest.csv", manifest)
    ground_truth(nodes)
    print(f"Wrote {len(seen)} graphs for {len(manifest)} comparisons")


def optimize(record):
    folder = Path(record["root"])/record["graph"]
    raw, start = g.readG2o(str(folder/"input.g2o"), True)
    count = int(record["poses"])
    odom = int(record["odom"])
    assert start.size() == count and raw.size() == odom + int(record["intra"]) + int(record["inter"])
    robust = g.NonlinearFactorGraph()
    huber = g.noiseModel.mEstimator.Huber.Create(1.345)
    info = {k: np.diag(1/np.asarray(v)) for k, v in COV.items()}
    for idx in range(raw.size()):
        f = raw.at(idx)
        i, j = f.keys()
        expected = info["odom" if idx < odom else "loop"]
        assert np.allclose(f.noiseModel().information(), expected, atol=1e-14, rtol=1e-14)
        noise = g.noiseModel.Robust.Create(huber, f.noiseModel())
        robust.add(g.BetweenFactorPose3(i, j, f.measured(), noise))
    gauge = g.PriorFactorPose3(0, g.Pose3(), g.noiseModel.Isotropic.Sigma(6, 1e-6))
    robust.add(gauge)
    raw.add(gauge)
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(100)
    params.setRelativeErrorTol(1e-8)
    params.setAbsoluteErrorTol(1e-8)
    # The second start uses chordal rotation averaging without robust weights.
    starts = {"tree": start, "chordal": g.InitializePose3.initialize(raw, start, False)}
    trials, solutions = {}, {}
    for label, init in starts.items():
        solver = g.LevenbergMarquardtOptimizer(robust, init, params)
        est = solver.optimize()
        cost = robust.error(est)
        assert np.isfinite(cost) and cost <= robust.error(init)
        trials[label] = dict(initial=robust.error(init), final=cost, iterations=solver.iterations())
        solutions[label] = np.stack([est.atPose3(i).matrix() for i in range(count)])
    best = min(trials, key=lambda k: trials[k]["final"])
    edges = "".join(s for s in (folder/"input.g2o").read_text().splitlines(True) if s.startswith("EDGE_"))
    g2o(folder/"optimized.g2o", solutions[best], edges)
    # Verify serialization with a fresh GTSAM read.
    _, saved = g.readG2o(str(folder/"optimized.g2o"), True)
    np.testing.assert_allclose(robust.error(saved), trials[best]["final"], rtol=1e-8)
    np.savez_compressed(folder/"starts.npz", **solutions)
    (folder/"optimization.json").write_text(json.dumps(dict(best=best, trials=trials), indent=2)+"\n")
    return f'{record["graph"]}: {best}, ' + ", ".join(
        f'{k} {v["final"]:.5f} ({v["iterations"]} it.)' for k, v in trials.items())


def solve(jobs):
    records = {r["graph"]: dict(root=ROOT, **r) for r in read(ROOT/"manifest.csv")}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for status in pool.map(optimize, records.values()):
            print(status, flush=True)


def ground_truth(nodes):
    sys.path.insert(0, str(PAPER / "harness"))
    from prepare_schedule import associate, read_ground_truth
    xyz = np.full((len(nodes), 3), np.nan)
    for robot in ROBOTS:
        group = [n for n in nodes if n["robot"] == robot]
        times = [int(n["stamp_ns"])*1e-9 for n in group]
        gt = read_ground_truth(str(PAPER / "inputs/ground_truth/campus" / (robot+".csv")))
        for n, point in zip(group, associate(times, *gt, 0.1)):
            if point is not None:
                xyz[int(n["vertex"])] = point
    write(ROOT/"reference.csv", [dict(**n, x=x, y=y, z=z) for n, (x, y, z) in zip(nodes, xyz)])


def align(poses, gt):
    valid = np.isfinite(gt).all(axis=1)
    xyz = poses[:, :3, 3]
    e = xyz[valid].mean(axis=0)
    t = gt[valid].mean(axis=0)
    u, _, vt = np.linalg.svd((gt[valid]-t).T @ (xyz[valid]-e))
    R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    aligned = (xyz-e) @ R.T + t
    err = np.linalg.norm(aligned-gt, axis=1)
    return aligned, err, float(np.sqrt(np.mean(err[valid]**2)))


def coverage(edges, base):
    """Compare robot links and submap pairs to the Argmax operating point."""
    def links(e):
        return {(r["query"], r["match"]) for r in e.values()}

    new = edges.keys() - base.keys()
    nearby = 0
    for i, j in new:
        a = edges[i, j]
        nearby += any(max(abs(u-i), abs(v-j)) <= 1 and
                      (a["query"], a["match"]) == (b["query"], b["match"])
                      for (u, v), b in base.items())
    return dict(robot_pairs=len(links(edges)), new_robot_pairs=len(links(edges)-links(base)),
                new_edges=len(new), nearby_new_edges=nearby, lost_edges=len(base.keys()-edges.keys()),
                changed_edges=sum(edges[k]["pair_id"] != base[k]["pair_id"] for k in edges.keys() & base.keys()))


def score():
    nodes = read(ROOT/"nodes.csv")
    reference = read(ROOT/"reference.csv")
    assert len(reference) == len(nodes) and all(
        all(r[k] == v for k, v in n.items()) for n, r in zip(nodes, reference))
    gt = np.array([[float(r[k]) for k in "xyz"] for r in reference])
    robots = np.array([n["robot"] for n in nodes])
    manifest = read(ROOT/"manifest.csv")
    scores, per_robot, edges = {}, [], {}
    for r in manifest:
        name = r["graph"]
        if name in scores:
            continue
        folder = ROOT/name
        loops = read(folder/"loops.csv")
        assert len(loops) == len({(a["first_sequence"], a["second_sequence"]) for a in loops})
        edges[name] = {(int(a["src"]), int(a["dst"])): a for a in loops if int(a["kept"])}
        assert len(edges[name]) == int(r["inter"])
        opt = json.loads((folder/"optimization.json").read_text())
        trial = opt["trials"][opt["best"]]
        _, result = g.readG2o(str(folder/"optimized.g2o"), True)
        poses = np.stack([result.atPose3(i).matrix() for i in range(len(nodes))])
        aligned, errors, ate = align(poses, gt)
        with np.load(folder/"starts.npz") as saved:
            np.testing.assert_allclose(poses, saved[opt["best"]], atol=1e-10)
            sensitivity = {k: align(saved[k], gt)[2] for k in saved}
        write(folder/"aligned.csv", [
            dict(**node, x=x, y=y, z=z, error_m=err)
            for node, (x,y,z), err in zip(nodes, aligned, errors)])
        for robot in ROBOTS:
            group = errors[(robots == robot) & np.isfinite(errors)]
            assert len(group)
            per_robot.append(dict(graph=name, robot=robot, matched=len(group),
                                  joint_ate_m=round(float(np.sqrt(np.mean(group**2))), 6)))
        scores[name] = dict(ate_m=round(ate, 6), matched=int(np.isfinite(errors).sum()),
                            median_m=round(float(np.nanmedian(errors)), 6),
                            p95_m=round(float(np.nanpercentile(errors, 95)), 6),
                            start=opt["best"], huber_cost=trial["final"], iterations=trial["iterations"],
                            **{k+"_ate_m": round(v, 6) for k, v in sensitivity.items()})
    out = []
    for r in manifest:
        ref, = [v for v in manifest if v["n_seq"] == r["n_seq"] and
                v["policy"] == "Argmax" and v["protocol"] == "fixed"]
        a, b = scores[r["graph"]], scores[ref["graph"]]
        da = a["ate_m"]-b["ate_m"]
        dc = float(r["total_mb"])-float(ref["total_mb"])
        diff = coverage(edges[r["graph"]], edges[ref["graph"]])
        out.append(dict(**r, **a, **diff, delta_ate_m=round(da, 6), delta_ate_pct=round(100*da/b["ate_m"], 3),
                        delta_mb=round(dc, 3), delta_mb_pct=round(100*dc/float(ref["total_mb"]), 3)))
    write(ROOT/"summary.csv", out)
    write(ROOT/"per_robot.csv", per_robot)
    print(f'{out[0]["matched"]}/{len(nodes)} associated poses')
    for r in out:
        print(f'{r["protocol"]:6} {r["graph"]:17} {r["inter"]} edges  {r["total_mb"]:>6} MB  '
              f'{r["ate_m"]:6.3f} m  {r["delta_ate_pct"]:+6.1f}% ATE  {r["delta_mb_pct"]:+6.1f}% MB')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "export", "solve", "score"], nargs="?", default="all")
    parser.add_argument("--jobs", default=4, type=int)
    parser.add_argument("--root", default=ROOT, type=Path)
    args = parser.parse_args()
    ROOT = args.root
    if args.stage in ("export", "all"):
        export()
    if args.stage in ("solve", "all"):
        solve(args.jobs)
    if args.stage in ("score", "all"):
        score()
