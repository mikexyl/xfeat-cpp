#!/usr/bin/env python3
"""Render ORB retrieval in the communication and all-pairs PR panels."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_ieee_vpr as vpr
from campus_orb_bow import OUT, LABEL, fc, score

ROOT = Path("output")
DISPLAY = "ORB + DBoW2"
METHODS = {**vpr.METHODS, DISPLAY: ("#778394", "none")}
ORB_WIDTH = 0.8
ALL_LOOPS = ROOT / "campus_all_loops"


def draw_orb(ax, x, y, *, unverified=False):
    # Keep the dense ORB sweep behind other methods where the curves coincide.
    ax.plot(x, y, color=METHODS[DISPLAY][0], linestyle=vpr.BEFORE if unverified else "-",
            linewidth=0.72 if unverified else ORB_WIDTH, zorder=1.8)


def add_bow(axes, lengths, communication_dir=None):
    rows = score.read_csv(OUT/"curves.csv" if communication_dir is None else
                          communication_dir/"inlier_curves_1s.csv")
    denominator = 1406 if communication_dir is None else 1734
    assert {int(r["gt_loops"]) for r in rows} == {denominator}
    for ax,n in zip(axes,lengths):
        series = [r for r in rows if int(r["n_seq"])==n and r["mode"]=="raw" and r["variant"]==LABEL]
        assert series and all(float(r["rotation_threshold_deg"])==10 and float(r["recall_tolerance_s"])==1
                   for r in series)
        x = [float(r["total_mb"]) for r in series]
        assert ax.get_xlim()[0]<min(x)<=max(x)<ax.get_xlim()[1]
        for stage in ("unverified_recall", "pnp_inlier_recall"):
            y = [float(r[stage]) for r in series]
            assert ax.get_ylim()[0]<min(y)<=max(y)<ax.get_ylim()[1]
            draw_orb(ax, x, y, unverified=stage=="unverified_recall")


def add_precision_recall(axes, lengths, dataset, rows):
    for ax, n in zip(axes, lengths):
        series = [r for r in rows if r["dataset"] == dataset and int(r["n_seq"]) == n]
        x = [100*float(r["recall"]) for r in series]
        y = [100*float(r["precision"]) for r in series]
        assert all(0 <= v <= 100 for v in x+y)
        draw_orb(ax, x, y)


def response_pr():
    rows = score.read_csv(OUT/"pr_curves.csv")
    fig = vpr.precision_recall(ROOT, fc.LENGTHS, column=False)
    fig.legends[0].remove()
    for i, dataset in enumerate(vpr.DATASETS):
        start = i * len(fc.LENGTHS)
        add_precision_recall(fig.axes[start:start+len(fc.LENGTHS)], fc.LENGTHS, dataset.lower(), rows)
    vpr.legend(fig, pr=True, column=False, methods=METHODS)
    return fig


def response(communication_dir=None):
    fig,axes = vpr.grid(fc.LENGTHS,pr=False,column=False)
    axes[0,0].set_ylabel("Recall, ±1 s (%)",labelpad=2)
    limit = vpr.communication_row(axes[0],ROOT,fc.LENGTHS,column=False,tau=1,directory=communication_dir)
    assert limit==10
    add_bow(axes[0],fc.LENGTHS,communication_dir)
    vpr.legend(fig,pr=False,column=False,rotation_limit=limit,methods=METHODS)
    return fig


def paper(include_pr=False, communication_dir=None):
    lengths=(10,20,30)
    fig=vpr.campus_paper(ROOT, communication_dir)
    add_bow(fig.axes[3:],lengths,communication_dir)
    if include_pr:
        add_precision_recall(fig.axes[:3], lengths, "campus", score.read_csv(OUT/"pr_curves.csv"))
    fig.legends[0].remove()
    # Two legend rows leave the six labels readable at IEEE single-column width.
    h=fig.get_figheight()*72
    old=fig.subplotpars
    fig.set_figheight((h+12)/72)
    fig.subplots_adjust(bottom=(old.bottom*h+12)/(h+12),top=(old.top*h+12)/(h+12))
    handles = vpr.method_handles(METHODS)
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,15/(h+12)),ncol=3,
               handlelength=1.45,columnspacing=1.55,handletextpad=.38,labelspacing=.35)
    return fig


def main(include_pr=False, communication_dir=None):
    with plt.rc_context(vpr.STYLE):
        figures = [(lambda: response(communication_dir), "recall_vs_communication_orb"),
                   (lambda: paper(include_pr, communication_dir), "campus_vpr_orb")]
        if include_pr and communication_dir is None:
            figures.append((response_pr, "pr_curves_orb"))
        for create,stem in figures:
            fig=create()
            for handle in fig.legends[0].get_lines():
                if handle.get_label() == DISPLAY:
                    handle.set(linewidth=ORB_WIDTH)
            fig.canvas.draw()
            for leg in fig.legends:
                box=leg.get_window_extent()
                assert box.xmin>=0 and box.xmax<=fig.bbox.xmax
            vpr.save_plot(fig,(communication_dir or OUT)/stem)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mit",action="store_true")
    parser.add_argument("--all-loops", action="store_true",
                        help="Use the combined intra- and inter-robot Campus sweep (MIT vocabulary).")
    args = parser.parse_args()
    if args.mit or args.all_loops:
        OUT = OUT/"mit"
    main(include_pr=args.all_loops or (OUT/"pr_curves.csv").is_file(),
         communication_dir=ALL_LOOPS if args.all_loops else None)
