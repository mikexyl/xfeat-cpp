#!/usr/bin/env python3
"""Render the RA-L response and IEEEtran column versions from saved VPR sweeps.

Run score_communication_inliers.py first (see docs/JIST_FRAME_REFINEMENT.md).
From xfeat_hier_vpr: pixi run -e casevpr python python/plot_ieee_vpr.py --recall-tolerance 1
Use --paper-only to render just the combined Campus figure at ±1 s.
The output directory contains vector PDFs and 300 dpi previews. The paper uses
IEEEtran's 21 pica column, while the response uses a 6.5 inch text block.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from plot_pr_grid import GUIDE_PRECISION, GUIDE_RECALL, VARIANTS, curve, read_rows


# Only the proposed method has a marked operating point on the sweeps.
HIGHLIGHT = {"Ours", "Argmax"}
METHODS = {
    "MixVPR": ("#D55E00", "s"),
    "JIST": ("#CC79A7", "v"),
    "Ours": ("#0072B2", "o"),
    "SALAD": ("#E69F00", "^"),
    "CaseVPR": ("#009E73", "D"),
}
DATASETS = ("Campus", "GrAco")
GUIDE = dict(color="#bcbcbc", linewidth=0.55, zorder=0)
BEFORE = (0, (0.65, 2.05))
STYLE = {
    "font.family": ["Times New Roman", "Liberation Serif"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#393939",
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.frameon": False,
    "lines.dash_capstyle": "round",
    "lines.solid_capstyle": "round",
    "pdf.fonttype": 42,
    "path.simplify": False,
}


def grid(lengths, *, pr, column):
    """Reserve fixed print space for the labels and legends, in PDF points."""
    width = 252 * 72 / 72.27 if column else 6.5 * 72
    height = (190 if column else 244) if pr else (150 if column else 180)
    left, right = (42, 9) if pr else (28, 7)
    bottom, top = (45 if pr else 59), 15
    rows, cols = (2 if pr else 1), len(lengths)
    gap = 15 if pr else 10
    panel_width = (width - left - right - (cols - 1) * gap) / cols
    panel_height = (height - bottom - top - (rows - 1) * 10) / rows
    fig, axes = plt.subplots(rows, cols, figsize=(width / 72, height / 72),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height,
                        top=1 - top / height, wspace=gap / panel_width, hspace=10 / panel_height)
    for axis, n in zip(axes[0], lengths):
        axis.set_title(f"{n} keyframes", pad=4)
    for axis in axes.flat:
        axis.set_axisbelow(True)
    fig.supxlabel("Recall (%)" if pr else "Communication (MB)",
                  x=(left + width - right) / (2 * width), y=(bottom - 26) / height, fontsize=9.5)
    return fig, axes


def method_handles(methods):
    return [Line2D([], [], color=color, marker=symbol if name in HIGHLIGHT else "none",
                   markersize=4, markeredgewidth=0.55, linewidth=1.15, label=name)
            for name, (color, symbol) in methods.items()]


def legend(fig, *, pr, column, rotation_limit=None, methods=METHODS, verified_only=False):
    height = fig.get_figheight() * 72
    handles = method_handles(methods)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, (8 if pr else 22) / height),
               ncol=len(handles), handlelength=1.35 if column else 2.0, handletextpad=0.38,
               columnspacing=0.85 if column else 1.8)
    if not pr:
        verified = f"PnP inliers (rotation error ≤ {rotation_limit:g}°)"
        stages = [
            Line2D([], [], color="#303030", ls=style, lw=1.1, label=label)
            for style, label in [(BEFORE, "Unverified"), ("-", verified)]
        ]
        if verified_only:
            stages = stages[1:]
        fig.legend(handles=stages, loc="center", bbox_to_anchor=(0.5, 8 / height), ncol=len(stages))


def draw(axis, method, x, y, point, *, unverified=False, methods=METHODS):
    color, symbol = methods[method]
    highlight = method in HIGHLIGHT
    weight = 1.25 if highlight else 1
    axis.plot(x, y, color=color, linestyle=BEFORE if unverified else "-",
              linewidth=weight * (0.82 if unverified else 1), zorder=3 if highlight else 2)
    if highlight:
        axis.plot(*point, marker=symbol, linestyle="none", markersize=3.1, markeredgewidth=0.75,
                  markeredgecolor=color, markerfacecolor="white" if unverified else color, zorder=5)


def precision_recall_row(row, root, lengths, dataset, column):
    for axis, n in zip(row, lengths):
        rows = read_rows(root / f"pr_all_{dataset.lower()}_t1", n, "all")
        for method, mode, label, _, _, threshold in VARIANTS:
            points, op = curve(rows, method, mode, threshold)
            if not points or op is None:
                raise ValueError(f"Missing {dataset} {label} series or operating point for n_seq={n}")
            x, y = zip(*points)
            draw(axis, label, x, y, op)
        axis.axhline(GUIDE_PRECISION, **GUIDE)
        axis.axvline(GUIDE_RECALL, **GUIDE)
    ticks = [0, 25, 50, 75, 100]
    row[0].set(xticks=ticks[::2] if column else ticks, yticks=ticks, xlim=(-1, 101), ylim=(-1, 103))
    if column:
        row[0].set_xticks([25, 75], minor=True)


def precision_recall(root, lengths, column):
    fig, axes = grid(lengths, pr=True, column=column)
    for row, dataset in zip(axes, DATASETS):
        row[0].set_ylabel(f"{dataset}\nPrecision (%)", labelpad=2)
        precision_recall_row(row, root, lengths, dataset, column)
    legend(fig, pr=True, column=column)
    return fig


def communication_row(row, root, lengths, column, tau, directory=None):
    if directory is None:
        directory = root / "lcd_pnp_verification_rebuttal"
    suffix = "" if tau == 5 else f"_{tau:g}s"
    with (directory / f"inlier_curves{suffix}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(float(r.get("recall_tolerance_s", 5)) != tau for r in rows):
        raise ValueError("Recall window in the scores differs from the requested plot")
    # Legacy sweeps without a recorded rotation threshold used 30 degrees.
    limits = {float(r.get("rotation_threshold_deg", 30)) for r in rows}
    if len(limits) != 1:
        raise ValueError("Expected a single PnP rotation error limit for the whole sweep")
    with (directory / f"inlier_operating_points{suffix}.csv").open(newline="") as stream:
        ops = {(int(r["n_seq"]), r["variant"]): r for r in csv.DictReader(stream)}
    for axis, n in zip(row, lengths):
        for method in METHODS:
            pts = sorted((r for r in rows if int(r["n_seq"]) == n and r["variant"] == method),
                         key=lambda r: float(r["total_mb"]))
            op = ops[n, method]
            if op not in pts:
                raise ValueError(f"Operating point missing from {method} sweep for n_seq={n}")
            mb = [float(r["total_mb"]) for r in pts]
            for stage in ("unverified_recall", "pnp_inlier_recall"):
                draw(axis, method, mb, [float(r[stage]) for r in pts],
                     (float(op["total_mb"]), float(op[stage])), unverified=stage == "unverified_recall")
    communication_axes(row, column, tau)
    return limits.pop()


def communication_axes(row, column, tau):
    """Use the same reference lines, ranges and ticks for both Campus communication plots."""
    for axis in row:
        for value in ((20, 40) if tau == 1 else (60, 80)):
            axis.axhline(value, **GUIDE)
        for value in (30, 300):
            axis.axvline(value, **GUIDE)
    first = row[0]
    first.set(xscale="log", xlim=(2.6, 1200))
    if tau == 1:
        first.set(ylim=(-1.5, 62), yticks=[0, 20, 40, 60])
    else:
        first.set(ylim=(-2, 93), yticks=[0, 20, 40, 60, 80])
    ticks = [10, 100, 1000] if column else [3, 10, 30, 100, 300, 1000]
    first.set_xticks(ticks, labels=[str(t) if t < 1000 else "1k" for t in ticks])
    first.set_xticks([3, 30, 300] if column else [], minor=True)
    first.xaxis.set_minor_formatter(NullFormatter())


def communication(root, lengths, column, tau=5):
    fig, axes = grid(lengths, pr=False, column=column)
    axes[0, 0].set_ylabel(f"Recall, ±{tau:g} s (%)", labelpad=2)
    limit = communication_row(axes[0], root, lengths, column, tau)
    legend(fig, pr=False, column=column, rotation_limit=limit)
    return fig


def campus_paper(root, communication_dir=None):
    """Campus only. Align sequence lengths, keeping each row's own axes and experiment."""
    lengths = (10, 20, 30)
    width, height = 252 * 72 / 72.27, 210
    left, right, top, bottom = 31, 9, 15, 43
    gap_x, gap_y = 15, 31
    panel_width = (width - left - right - 2 * gap_x) / 3
    panel_height = (height - top - bottom - gap_y) / 2
    fig, axes = plt.subplots(2, 3, figsize=(width / 72, height / 72), sharex="row", sharey="row")
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height,
                        top=1 - top / height, wspace=gap_x / panel_width, hspace=gap_y / panel_height)
    for axis, n in zip(axes[0], lengths):
        axis.set_title(f"{n} keyframes", pad=4)
    precision_recall_row(axes[0], root, lengths, "Campus", column=True)
    limit = communication_row(axes[1], root, lengths, column=True, tau=1, directory=communication_dir)
    if limit != 10:
        raise ValueError("The paper requires the 10-degree PnP inlier sweep")
    axes[0, 0].set_ylabel("Precision (%)", labelpad=2)
    axes[1, 0].set_ylabel("Recall (%)", labelpad=2)
    axes[0, 1].set_xlabel("Recall (%)", labelpad=1)
    axes[1, 1].set_xlabel("Communication (MB)", labelpad=1)
    # The common legend identifies methods. The caption explains the lower row's line styles.
    legend(fig, pr=True, column=True)
    return fig


def save_plot(fig, path):
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Wrote {path}.pdf and .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("output"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/ieee_vpr"))
    parser.add_argument("--recall-tolerance", type=int, choices=(1, 5), default=5,
                        help="Recall window of the communication figures in seconds")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--communication-only", action="store_true")
    subset.add_argument("--paper-only", action="store_true", help="Only the combined Campus figure (±1 s)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        if args.paper_only or (args.recall_tolerance == 1 and not args.communication_only):
            save_plot(campus_paper(args.data_dir), args.output_dir / "campus_vpr_1s")
        if args.paper_only:
            return
        for column in (False, True):
            lengths = (10, 20, 30) if column else (10, 15, 20, 30)
            suffix = "_single_column" if column else ""
            window = "_1s" if args.recall_tolerance == 1 else ""
            plots = [("recall_vs_communication" + window, communication, {"tau": args.recall_tolerance})]
            if not args.communication_only:
                plots.insert(0, ("pr_curves_1s", precision_recall, {}))
            for name, render, options in plots:
                save_plot(render(args.data_dir, lengths, column, **options), args.output_dir / (name + suffix))


if __name__ == "__main__":
    main()
