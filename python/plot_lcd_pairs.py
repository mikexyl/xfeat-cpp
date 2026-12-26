"""Plot inter-robot pair recall with --seconds 1 or 5. Run python/rescore_lcd_pairs.py first."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

import plot_campus_orb_bow as pc
import plot_causal_pr as pr
import plot_ieee_vpr as vpr
import plot_frame_choices
import plot_frame_choice_graphs
from plot_lcd_geometry import rotation_plot
from campus_all_loops import fc, orb, score
from rescore_lcd_pairs import arguments


def load(name):
    rows = score.read_csv(OUT / name)
    for r in rows:
        for k in r.keys() - {"dataset", "method", "variant"}:
            r[k] = int(r[k]) if k == "n_seq" else float(r[k])
        assert r["recall_tolerance_s"] == TAU
    return rows


def save(fig, name):
    for h in fig.legends[0].get_lines():
        if h.get_label() == pc.DISPLAY:
            h.set_linewidth(pc.ORB_WIDTH)
    fig.canvas.draw()
    for legend in fig.legends:
        assert 0 <= legend.get_window_extent().xmin < legend.get_window_extent().xmax <= fig.bbox.xmax
    fig.savefig(OUT / (name + "_preview.png"), dpi=175)
    vpr.save_plot(fig, OUT / name)


def pr_row(axes, lengths, dataset, series, *, column=False):
    pr.draw_pr_row(axes, lengths, dataset, series, column=column)
    # Keep one linear scale within each dataset, including the longer sequences.
    ticks = [0, 4, 8] if column else [0, 2, 4, 6, 8]
    if dataset == "GrAco":
        ticks = [0, 3, 6, 9, 12]
    upper = 9 if dataset == "Campus" else 14
    if TAU == 5:
        ticks = [0, 30, 60] if column else [0, 20, 40, 60, 80]
        upper = 65 if column else 90
    axes[0].set(xticks=ticks, xlim=(-0.12 if TAU == 1 else -1, upper))
    for ax, n in zip(axes, lengths):
        assert len(ax.lines) == len(pc.METHODS) + 2
        for name in pc.METHODS:
            assert max(r["recall"] for r in series[dataset, n, name]) < upper


def communication_row(axes, lengths, curves, *, column=False):
    limits, guides = ((-0.16, 9), (2, 4, 6, 8)) if TAU == 1 else ((-1, 65), (20, 40, 60))
    for ax, n in zip(axes, lengths):
        for name in pc.METHODS:
            data = curves[n, name]
            assert all(2.6 < r["total_mb"] < 1200 for r in data)
            for stage in ("unverified_recall", "pnp_inlier_recall"):
                x = [r["total_mb"] for r in data]
                y = [r[stage] for r in data]
                assert 0 <= min(y) <= max(y) < limits[1]
                before = stage == "unverified_recall"
                if name == pc.DISPLAY:
                    pc.draw_orb(ax, x, y, unverified=before)
                else:
                    op = None
                    if name == "Ours":
                        (op,) = [(r["total_mb"], r[stage]) for r in data if r["threshold"] == fc.OP]
                    vpr.draw(ax, name, x, y, op, unverified=before)
        for t in guides:
            ax.axhline(t, **vpr.GUIDE)
        for t in (30, 300):
            ax.axvline(t, **vpr.GUIDE)
    ticks = [10, 100, 1000] if column else [3, 10, 30, 100, 300, 1000]
    axes[0].set(xscale="log", xlim=(2.6, 1200), ylim=limits, yticks=[0, *guides])
    axes[0].set_xticks(ticks, labels=[str(t) if t < 1000 else "1k" for t in ticks])
    axes[0].set_xticks([3, 30, 300] if column else [], minor=True)
    axes[0].xaxis.set_minor_formatter(NullFormatter())


def render(series, curves):
    # Both data sets share precision axes. Show each row's recall scale explicitly.
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 264/72), sharex="row", sharey=True)
    fig.subplots_adjust(left=42/468, right=459/468, bottom=45/264, top=249/264,
                        hspace=24/90, wspace=15/93)
    for ax, n in zip(axes[0], fc.LENGTHS):
        ax.set_title(f"{n} keyframes", pad=4)
    for row, d in zip(axes, vpr.DATASETS):
        row[0].set_ylabel(f"{d}\nPrecision (%)", labelpad=2)
        pr_row(row, fc.LENGTHS, d, series)
    fig.supxlabel(f"Pair recall, ±{TAU} s (%)", x=250.5/468, y=19/264, fontsize=9.5)
    vpr.legend(fig, pr=True, column=False, methods=pc.METHODS)
    save(fig, "fig6_pair_pr")

    fig, axes = vpr.grid(fc.LENGTHS, pr=False, column=False)
    axes[0, 0].set_ylabel(f"Pair recall, ±{TAU} s (%)", labelpad=2)
    communication_row(axes[0], fc.LENGTHS, curves)
    vpr.legend(fig, pr=False, column=False, rotation_limit=fc.ANGLE, methods=pc.METHODS)
    save(fig, "fig7_pair_communication")

    lengths = (10, 20, 30)
    width, height = 252 * 72 / 72.27, 222
    fig, axes = plt.subplots(2, 3, figsize=(width/72, height/72), sharex="row", sharey="row")
    fig.subplots_adjust(left=31/width, right=1-9/width, top=1-15/height, bottom=55/height,
                        wspace=45/(width-70), hspace=62/121)
    for ax, n in zip(axes[0], lengths):
        ax.set_title(f"{n} keyframes", pad=4)
    pr_row(axes[0], lengths, "Campus", series, column=True)
    communication_row(axes[1], lengths, curves, column=True)
    axes[0, 0].set_ylabel("Precision (%)", labelpad=2)
    axes[1, 0].set_ylabel("Pair recall (%)", labelpad=2)
    axes[0, 1].set_xlabel("Pair recall (%)", labelpad=1)
    axes[1, 1].set_xlabel("Communication (MB)", labelpad=1)
    fig.legend(handles=vpr.method_handles(pc.METHODS), loc="center", bbox_to_anchor=(.5,15/height),
               ncol=3, handlelength=1.45, columnspacing=1.55, handletextpad=.38, labelspacing=.35)
    save(fig, "campus_pair_vpr")


if __name__ == "__main__":
    TAU, OUT = arguments()
    campus, graco, comm = map(load, ("campus_pr.csv", "graco_pr.csv", f"inlier_curves_{TAU}s.csv"))
    points = {(r["n_seq"], r["method"], r["threshold"]): r for r in campus}
    curves = defaultdict(list)
    for r in comm:
        method = pc.DISPLAY if r["variant"] == orb.LABEL else r["variant"]
        p = points.pop((r["n_seq"], method, r["threshold"]))
        assert p["gt_pairs"] == r["gt_pairs"] == 35198
        assert r["unverified_pairs"] == p["credited_pairs"] and p["recall"] == r["unverified_recall"]
        assert r["pnp_inlier_recall"] == 100*r["verified_pairs"]/r["gt_pairs"]
        assert r["rotation_threshold_deg"] == fc.ANGLE
        curves[r["n_seq"], method].append(r)
    assert not points and all(r["gt_pairs"] == 3747 for r in graco)
    for data in curves.values():
        assert np.all(np.diff([r["total_mb"] for r in data]) >= 0)
    with plt.rc_context(vpr.STYLE):
        render(pr.pr_series(campus + graco), curves)
        plot_frame_choices.main(OUT, tau=TAU, pair_based=True)
        limits, ticks = ((33.5, 44), (34, 37, 40, 43)) if TAU == 5 else ((3.2, 4.7), (3.5, 4, 4.5))
        plot_frame_choice_graphs.main(OUT, recall_limits=limits, recall_ticks=ticks)
        rotation_plot(OUT, ylabel="Verified pair recall (%)", ceiling=60 if TAU == 5 else 12)
