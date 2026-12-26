"""Inter-robot PR and communication figures, using the causal VIO replay.

Run from xfeat_hier_vpr with the Campus verification cache, original sweeps,
and GrAco causal retrieval CSVs described in plot_causal_pr.py available.
    python python/plot_inter_robot_vpr.py
"""

from collections import defaultdict
from pathlib import Path

import campus_all_loops as joint
import numpy as np
import plot_campus_orb_bow as pc
import plot_causal_pr as pr
import plot_ieee_vpr as vpr
from campus_all_loops import ev, fc, orb, score
from matplotlib import pyplot as plt

OUT = Path("output/inter_robot_vpr")
CODE_LOGS = Path.home() / "workspaces/kimera_noetic_ws/src/code-logs"


def inter_sweep():
    """Recompute both stages, including the transform inlier test, on remote matches only."""
    groups = {}
    for n in fc.LENGTHS:
        groups[n] = {
            name: [(k, v) for k, v in items if k[0] != k[2]] for name, items in joint.detections(n).items()
        }
    keys = {k for group in groups.values() for items in group.values() for k, _ in items}
    cache = {}
    for path in (fc.REPLAY / "verified_salad.csv", joint.MIT / "all_verified.csv"):
        for r in score.read_csv(path):
            k = fc.replay_key(r)
            if k in keys:
                assert k not in cache or cache[k] == r
                cache[k] = r
    assert set(cache) == keys and len({r["pair_id"] for r in cache.values()}) == len(keys)
    assert all(float(r["query_offset_s"]) == float(r["match_offset_s"]) == 0 for r in cache.values())
    poses = ev.Poses(orb.IMAGES)
    valid = fc.inlier_pairs(cache, keys, np.loadtxt(joint.MIT / "body_from_gt.txt"), poses, CODE_LOGS)
    print(len(cache), "remote pairs,", len(valid), "PnP inliers")
    old = defaultdict(list)
    for r in score.read_csv(fc.SCORES / "inlier_curves_1s.csv") + score.read_csv(joint.MIT / "curves.csv"):
        if r.get("mode", "raw") == "raw" and int(r["n_seq"]) in fc.LENGTHS:
            old[score.key(r)].append(r)
    ops = {
        score.key(r): float(r["threshold"])
        for r in score.read_csv(fc.SCORES / "inlier_operating_points_1s.csv")
        + score.read_csv(joint.MIT / "points.csv")
        if r.get("point", "raw_at_ours_cap") == "raw_at_ours_cap"
    }
    check = {
        (int(r["n_seq"]), r["variant"], float(r["threshold"])): r
        for r in score.read_csv(joint.OUT / "inlier_curves_1s.csv")
    }
    result, markers = [], []
    for n, group in groups.items():
        loops = ev.gt_loops(fc.SWEEP, n)
        assert len(loops) == 1406 and all(q != m for (q, _), refs in loops.items() for m, _ in refs)
        for name, items in group.items():
            rows, point = joint.sweep(n, name, items, loops, cache, valid, poses, old[n, name], ops[n, name])
            for r in rows:
                assert r["intra_candidates"] == r["unverified_intra"] == r["verified_intra"] == 0
                ref = check.pop((n, name, r["threshold"]))
                assert r["total_mb"] == float(ref["total_mb"])
                assert r["inter_candidates"] == int(ref["inter_candidates"])
                assert r["unverified_credited"] == int(ref["unverified_inter"])
                assert r["credited_loops"] == int(ref["verified_inter"])
            result.extend(rows)
            markers.append(point)
    # A same-robot-only BoW score can introduce a redundant cutoff in the old combined sweep.
    assert all(r["variant"] == orb.LABEL for r in check.values())
    assert len(result) == sum(map(len, old.values())) and len(markers) == 24
    print(len(result), "matching traffic values,", len(check), "local-only cutoffs dropped")
    ev.write_csv(OUT / "inlier_curves_1s.csv", result)
    ev.write_csv(OUT / "inlier_operating_points_1s.csv", markers)
    return result


def communication_row(row, lengths, rows, *, column, directory=OUT):
    limit = vpr.communication_row(row, pc.ROOT, lengths, column=column, tau=1, directory=directory)
    assert limit == 10 and len({int(r["gt_loops"]) for r in rows}) == 1
    for ax, n in zip(row, lengths):
        pts = [r for r in rows if r["n_seq"] == n and r["variant"] == orb.LABEL]
        assert pts
        for stage in ("unverified_recall", "pnp_inlier_recall"):
            pc.draw_orb(
                ax,
                [r["total_mb"] for r in pts],
                [r[stage] for r in pts],
                unverified=stage == "unverified_recall",
            )
        for line in ax.lines:
            if line.get_transform() == ax.transData:
                x, y = line.get_data()
                assert ax.get_xlim()[0] < min(x) <= max(x) < ax.get_xlim()[1]
                assert ax.get_ylim()[0] < min(y) <= max(y) < ax.get_ylim()[1]


def save(fig, path, directory=OUT):
    for handle in fig.legends[0].get_lines():
        if handle.get_label() == pc.DISPLAY:
            handle.set(linewidth=pc.ORB_WIDTH)
    fig.canvas.draw()
    for leg in fig.legends:
        box = leg.get_window_extent()
        assert box.xmin >= 0 and box.xmax <= fig.bbox.xmax
    vpr.save_plot(fig, directory / path)


def figures(rows, campus, graco, directory=OUT):
    assert {int(r["gt_loops"]) for r in rows} == {int(r["gt_queries"]) for r in campus}
    pr.draw(campus + graco, directory / "fig6_inter_pr")
    fig, axes = vpr.grid(fc.LENGTHS, pr=False, column=False)
    axes[0, 0].set_ylabel("Recall, ±1 s (%)", labelpad=2)
    communication_row(axes[0], fc.LENGTHS, rows, column=False, directory=directory)
    vpr.legend(fig, pr=False, column=False, rotation_limit=fc.ANGLE, methods=pc.METHODS)
    save(fig, "fig7_inter_communication", directory)

    # Reuse the IEEE single-column dimensions and two-row legend of the Campus figure.
    lengths = (10, 20, 30)
    width, height = 252 * 72 / 72.27, 222
    left, right, top, bottom = 31, 9, 15, 55
    gap_x, gap_y = 15, 31
    panel_width = (width - left - right - 2 * gap_x) / 3
    panel_height = (height - top - bottom - gap_y) / 2
    fig, axes = plt.subplots(2, 3, figsize=(width / 72, height / 72), sharex="row", sharey="row")
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap_x / panel_width,
        hspace=gap_y / panel_height,
    )
    for axis, n in zip(axes[0], lengths):
        axis.set_title(f"{n} keyframes", pad=4)
    pr.draw_pr_row(axes[0], lengths, "Campus", pr.pr_series(campus), column=True)
    communication_row(axes[1], lengths, rows, column=True, directory=directory)
    axes[0, 0].set_ylabel("Precision (%)", labelpad=2)
    axes[1, 0].set_ylabel("Recall (%)", labelpad=2)
    axes[0, 1].set_xlabel("Recall (%)", labelpad=1)
    axes[1, 1].set_xlabel("Communication (MB)", labelpad=1)
    fig.legend(
        handles=vpr.method_handles(pc.METHODS),
        loc="center",
        bbox_to_anchor=(0.5, 15 / height),
        ncol=3,
        handlelength=1.45,
        columnspacing=1.55,
        handletextpad=0.38,
        labelspacing=0.35,
    )
    save(fig, "campus_inter_vpr", directory)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = inter_sweep()
    campus, graco = [pr.compute(d, inter_only=True, directory=OUT) for d in vpr.DATASETS]
    assert len(rows) == len(campus)
    assert all(r["intra_candidates"] == 0 for r in campus + graco)
    with plt.rc_context(vpr.STYLE):
        figures(rows, campus, graco)
