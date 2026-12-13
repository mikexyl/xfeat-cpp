#!/usr/bin/env python3
"""Precision-recall curves, one row per dataset and one column per sequence length.

Reads the per-length PR CSVs that ``jist_mixvpr_recall_example --pr-curve-csv`` writes into a sweep
directory (``pr_nseq_<n>.csv``, plus ``pr_nseq_0.csv`` for the per-image MixVPR reference), e.g. the
+/-5 s sweeps ``output/comm_campus_t5`` and ``output/comm_graco_t5`` (``--recall-tolerance 5``, the
paper's loop recall window). The figure follows the rebuttal figures of ``eval_lcd_pnp_verification.py``:
same colours, operating thresholds as dots, guide lines instead of a grid. Each row's recall axis starts 5 points
below its lowest operating point or plateau, rounded down to 10 (``--recall-min auto``, as in the +/-5 s
recall-vs-communication figures), so the overlapping rise at high thresholds is cropped.

    python3 python/plot_pr_grid.py --dataset Campus=output/comm_campus_t5 --dataset GrAco=output/comm_graco_t5 \
        --n-seq 5 10 15 20 30 --output output/pr_curves_5s/pr_curves_5s

CaseVPR's own seq2frame decision rule (``eval_casevpr_seq2frame.py``) can be added per dataset row:
``--casevpr-group-dir NAME=DIR`` reads ``pr_casevpr_seq2frame_nseq<n>_group.csv`` (one CaseNet run and one
query per group, ``--group-queries``), and ``--casevpr-image-dir NAME=DIR`` reads ``pr_casevpr_seq2frame.csv``
(CaseVPR's native run, every image a query), drawn in every panel like the per-image MixVPR reference.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

# (method, mode, label, colour, line style, operating threshold of the SLAM or of the rebuttal replay)
VARIANTS = (
    ("MixVPR", "last-frame", "MixVPR", "#f47230", "-", 0.4),
    ("JIST", "last-frame", "JIST", "#b0359a", "-", 0.8),
    ("JIST", "frame-argmax", "Ours", "#257de0", "-", 0.8),
    ("SALAD", "last-frame", "SALAD", "#8a6d00", "-", 0.531355932),
    # CaseNet with AdaptSeq-V2 (sweeps run with --casevpr-backbone-engine/--casevpr-encoder-engine)
    ("CaseVPR", "adaptseq-v2", "CaseVPR", "#00b894", "-", 0.67),
)
OPTIONAL = ("CaseVPR",)  # drawn only when the sweep has its curves
REFERENCE = ("MixVPR", "every-frame", "MixVPR (every image)", "#191919", "--", 0.4)
# CaseVPR's seq2frame rule thresholds its path score 1 - tf/5; it has no operating threshold in the SLAM.
CASEVPR_GROUP = ("CaseVPR", "seq2frame-group", "CaseVPR seq2frame", "#00b894", "-.", None)
CASEVPR_IMAGE = ("CaseVPR", "seq2frame", "CaseVPR seq2frame (every image)", "#00b894", "--", None)
# --report-pair path-best: the same matches, reporting the path's closest pair (both ends can move).
CASEVPR_PATH_BEST = ("CaseVPR", "seq2frame-group-path-best", "CaseVPR, both ends", "#00b894", ":", None)
PIPELINE_LABEL = "CaseNet + AdaptSeq-V2"  # the CaseVPR variant's label when seq2frame curves are drawn too
GUIDE = dict(color="#c4c4c4", lw=0.8, zorder=0)
GUIDE_PRECISION = 50.0
GUIDE_RECALL = 90.0


def read_rows(directory: Path, n_seq: int, scope: str) -> list[dict[str, str]]:
    return read_file(directory / f"pr_nseq_{n_seq}.csv", scope)


def read_file(path: Path, scope: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream)
                if r["evaluation_scope"] == scope and r["verification_stage"] == "off"]


def curve(rows, method, mode, threshold):
    """(recall %, precision %) from the highest threshold down, and the point at `threshold` if on the grid."""
    points = sorted((r for r in rows if r["method"] == method and r["evaluation_mode"] == mode),
                    key=lambda r: float(r["threshold"]), reverse=True)
    xy = [(100.0 * float(r["recall"]), 100.0 * float(r["precision"])) for r in points
          if r["precision"] not in ("", "nan") and math.isfinite(float(r["precision"]))]
    op = next(((100.0 * float(r["recall"]), 100.0 * float(r["precision"])) for r in points
               if threshold is not None and abs(float(r["threshold"]) - threshold) < 1e-6), None)
    return xy, op


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME=DIR",
                        help="sweep directory with pr_nseq_<n>.csv files; repeat for each row")
    parser.add_argument("--n-seq", type=int, nargs="+", default=[5, 10, 15, 20, 30])
    parser.add_argument("--casevpr-group-dir", action="append", default=[], metavar="NAME=DIR",
                        help="eval_casevpr_seq2frame.py --group-queries output for dataset row NAME")
    parser.add_argument("--casevpr-image-dir", action="append", default=[], metavar="NAME=DIR",
                        help="eval_casevpr_seq2frame.py output (every image a query) for dataset row NAME")
    parser.add_argument("--casevpr-path-best-dir", action="append", default=[], metavar="NAME=DIR",
                        help="eval_casevpr_seq2frame.py --group-queries --report-pair path-best output for row NAME")
    parser.add_argument("--hide-casevpr-pipeline", action="store_true",
                        help="omit CaseNet + AdaptSeq-V2 in the benchmark's pipeline (CaseVPR,adaptseq-v2)")
    parser.add_argument("--hide-reference", action="store_true",
                        help="omit the per-image MixVPR reference (MixVPR,every-frame)")
    parser.add_argument("--scope", choices=("all", "inter", "intra"), default="all")
    parser.add_argument("--recall-min", default="auto",
                        help="left end of the recall axis (%%), or 'auto' per dataset row")
    parser.add_argument("--width", type=float, default=6.5, help="figure width (inches)")
    parser.add_argument("--output", type=Path, required=True, help="output path without extension")
    args = parser.parse_args()
    datasets = [(name, Path(path)) for name, path in (item.split("=", 1) for item in args.dataset)]
    group_dirs = dict((name, Path(path)) for name, path in (item.split("=", 1) for item in args.casevpr_group_dir))
    image_dirs = dict((name, Path(path)) for name, path in (item.split("=", 1) for item in args.casevpr_image_dir))
    path_best_dirs = dict((name, Path(path))
                          for name, path in (item.split("=", 1) for item in args.casevpr_path_best_dir))
    variants = [v for v in VARIANTS if not (args.hide_casevpr_pipeline and v[:2] == ("CaseVPR", "adaptseq-v2"))]
    if group_dirs or image_dirs:
        variants = [(*v[:2], PIPELINE_LABEL, *v[3:]) if v[:2] == ("CaseVPR", "adaptseq-v2") else v
                    for v in variants]
    # Without the pipeline variant, seq2frame per group is the CaseVPR curve: solid, like the other grouped methods.
    casevpr_group = (CASEVPR_GROUP[:2] + ("CaseVPR", CASEVPR_GROUP[3], "-") + CASEVPR_GROUP[5:]
                     if args.hide_casevpr_pipeline else CASEVPR_GROUP)
    casevpr_image = (CASEVPR_IMAGE[:2] + ("CaseVPR (every image)",) + CASEVPR_IMAGE[3:]
                     if args.hide_casevpr_pipeline else CASEVPR_IMAGE)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7})
    columns, rows_count = len(args.n_seq), len(datasets)
    # One legend row fits seven entries; the per-image CaseVPR curve or both CaseVPR curves need a second.
    legend_rows = 2 if image_dirs or path_best_dirs or (group_dirs and not args.hide_casevpr_pipeline) else 1
    fig, axes = plt.subplots(rows_count, columns, figsize=(args.width, 1.25 * rows_count + 0.8 + 0.15 * legend_rows),
                             sharex="row", sharey=True, squeeze=False)
    present = set()
    for row, (name, directory) in enumerate(datasets):
        reference_rows = read_rows(directory, 0, args.scope)
        image_rows = (read_file(image_dirs[name] / "pr_casevpr_seq2frame.csv", args.scope)
                      if name in image_dirs else None)
        drawn = []
        for column, n_seq in enumerate(args.n_seq):
            axis = axes[row][column]
            rows = read_rows(directory, n_seq, args.scope)
            series = [(*v, rows) for v in variants]
            if name in group_dirs:
                path = group_dirs[name] / f"pr_casevpr_seq2frame_nseq{n_seq}_group.csv"
                series.append((*casevpr_group, read_file(path, args.scope)))
            if name in path_best_dirs:
                path = path_best_dirs[name] / f"pr_casevpr_seq2frame_nseq{n_seq}_group_pathbest.csv"
                series.append((*CASEVPR_PATH_BEST, read_file(path, args.scope)))
            if not args.hide_reference:
                series.append((*REFERENCE, reference_rows))
            if image_rows is not None:
                series.append((*casevpr_image, image_rows))
            for method, mode, label, colour, style, threshold, source in series:
                xy, op = curve(source, method, mode, threshold)
                if not xy and method in OPTIONAL:
                    continue
                if not xy:
                    raise SystemExit(f"No {method}/{mode} curve for n_seq={n_seq} in {directory}")
                axis.plot([p[0] for p in xy], [p[1] for p in xy], style, color=colour, lw=1.2)
                if op:
                    axis.plot(*op, "o", color=colour, ms=3.5, zorder=3)
                drawn.append(op[0] if op else max(p[0] for p in xy))
                drawn.append(max(p[0] for p in xy))
                present.add(label)
            axis.axhline(GUIDE_PRECISION, **GUIDE)
            axis.axvline(GUIDE_RECALL, **GUIDE)
            if row == 0:
                axis.set_title(f"{n_seq} keyframes\nper sequence", fontsize=7.5)
            if row == rows_count - 1:
                axis.set_xlabel("Recall (%)")
            if column == 0:
                axis.set_ylabel(f"{name}\nPrecision (%)")
            axis.tick_params(labelbottom=True)
        low = (10.0 * math.floor((min(drawn) - 5.0) / 10.0) if args.recall_min == "auto"
               else float(args.recall_min))
        axes[row][0].set_xlim(low, 100.5)
        step = 10 if 100 - low <= 40 else 25
        axes[row][0].set_xticks(range(int(math.ceil(low / step) * step), 101, step))
    axes[0][0].set_ylim(0, 101)
    axes[0][0].set_yticks([0, 25, 50, 75, 100])

    shown = [v for v in (*variants, casevpr_group, CASEVPR_PATH_BEST, REFERENCE, casevpr_image) if v[2] in present]
    handles = [plt.Line2D([], [], color=c, ls=s, lw=1.2) for _, _, _, c, s, _ in shown]
    labels = [label for _, _, label, *_ in shown]
    handles.append(plt.Line2D([], [], color="0.3", marker="o", ls="", ms=3.5))
    labels.append("Operating threshold")
    fig.legend(handles, labels, loc="lower center", ncol=math.ceil(len(labels) / legend_rows), frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(rect=(0, (0.15 + 0.15 * legend_rows) / fig.get_figheight(), 1, 1), w_pad=0.4, h_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(args.output.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)
    print(f"wrote {args.output}.png/.pdf")


if __name__ == "__main__":
    main()
