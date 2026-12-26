"""Render the geometry-only LCD rescore after python/rescore_lcd_geometry.py."""

import math
from collections import defaultdict

import plot_frame_choice_graphs as graphs
import plot_frame_choices as choices
import plot_ieee_vpr as vpr
import plot_inter_robot_vpr as inter
from matplotlib import pyplot as plt
from matplotlib.ticker import NullFormatter
from rescore_lcd_geometry import OUT, PREVIOUS, score, yaw


def load(name):
    rows = score.read_csv(OUT / name)
    for r in rows:
        for k in r.keys() - {"dataset", "variant", "mode", "method"}:
            r[k] = (
                float(r[k])
                if k
                in (
                    "threshold",
                    "recall",
                    "precision",
                    "total_mb",
                    "unverified_recall",
                    "pnp_inlier_recall",
                    "rotation_threshold_deg",
                    "recall_tolerance_s",
                )
                else int(r[k])
            )
    return rows


def audit(campus, graco, comm):
    def key(r):
        return int(r["n_seq"]), r["variant"].replace("ORB + BoW", "ORB + DBoW2"), float(r["threshold"])

    old = {key(r): r for r in score.read_csv(PREVIOUS / "inlier_curves_1s.csv")}
    points = {(r["n_seq"], r["method"], r["threshold"]): r for r in campus}
    assert len(comm) == len(campus) == len(old) == len(points)
    for r in comm:
        matched = points.pop(key(r))
        earlier = old.pop(key(r))
        assert r["intra_candidates"] == matched["intra_candidates"] == 0
        assert r["gt_loops"] == matched["gt_queries"] == 1640
        assert r["inter_candidates"] == matched["inter_candidates"] == int(earlier["inter_candidates"])
        assert r["unverified_credited"] == matched["credited_queries"]
        assert r["unverified_recall"] == round(matched["recall"], 3)
        assert r["total_mb"] == float(earlier["total_mb"])
        assert r["rotation_threshold_deg"] == 10 and r["recall_tolerance_s"] == 1
    assert not old and not points
    for r in graco:
        assert r["intra_candidates"] == 0 and r["gt_queries"] == 235
    for data in (campus, graco):
        assert len({(r["n_seq"], r["method"]) for r in data}) == 24
        for r in data:
            assert r["credited_queries"] <= r["gt_queries"]
            assert (
                math.isnan(r["precision"])
                if not r["inter_candidates"]
                else r["precision"] == 100.0 * r["correct_pairs"] / r["inter_candidates"]
            )
    print("Matched pre-verification recall and unchanged traffic for", len(comm), "Campus scores")


def rotation_plot(directory=OUT, *, ylabel='Verified recall (%)', ceiling=60):
    curves = defaultdict(list)
    for r in score.read_csv(directory / "rotation_inlier_threshold.csv"):
        curves[r["series"]].append((float(r["rotation_threshold_deg"]), float(r["recall_percent"])))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    fig.subplots_adjust(left=0.145, right=0.96, bottom=0.345, top=0.965)
    for name, _, _, n, _, style in yaw.SERIES:
        x, y = zip(*curves[name])
        color = vpr.METHODS[name][0] if n is None else "#637084"
        ax.plot(
            x,
            y,
            color=color,
            ls=style,
            lw=1.25 if name == "Ours" else 1,
            label=f"{name} (15 kf)" if n is None else "MixVPR (every kf)",
        )
    ax.set(
        xscale="log",
        ylim=(0, ceiling),
        xlim=(0.48, 200),
        yticks=[ceiling*i/3 for i in range(4)],
        xlabel="Inlier rotation-error threshold (°)",
        ylabel=ylabel,
    )
    ax.set_xticks([0.5, 1, 2, 5, 10, 30, 90, 180], labels=["0.5", "1", "2", "5", "10", "30", "90", "180"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, color="#c8c8c8")
    ax.axvline(30.0, color="#454545", lw=0.8, ls=(0, (4, 2)), zorder=1)
    fig.legend(
        ncol=2,
        fontsize=8,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.2,
        handlelength=1.45,
        handletextpad=0.4,
    )
    vpr.save_plot(fig, directory / "rotation_inlier_threshold")


if __name__ == "__main__":
    campus, graco, comm = map(load, ("campus_pr.csv", "graco_pr.csv", "inlier_curves_1s.csv"))
    audit(campus, graco, comm)
    with plt.rc_context(vpr.STYLE):
        inter.figures(comm, campus, graco, directory=OUT)
        choices.main(OUT)
        graphs.main(OUT, recall_limits=(27.5, 37.0), recall_ticks=(28, 30, 32, 34, 36))
        rotation_plot()
