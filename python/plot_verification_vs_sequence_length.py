#!/usr/bin/env python3
"""Communication, verifiable frame pairs and verified recall against n_seq.

At the thresholds of the SLAM runs (JIST/Ours 0.8, MixVPR 0.4), plots for each
sequence length

* the loop-closure communication, as in plot_recall_vs_communication.py;
* the share of verification candidates whose frame pair is a ground-truth loop
  (within the positive distance and yaw), i.e. the unverified precision of the
  reported pair. JIST and Ours share the candidates, so this isolates the
  frame selection: JIST verifies the last frames of the matched groups, Ours
  the pair picked by the refinement;
* the inter-robot recall, credited within the sweeps' --recall-tolerance (5 s
  in the SLAM evaluation of the paper). With ``--verified`` it is the recall
  after the benchmark's 2D geometric verification (XFeat + LighterGlue +
  fundamental-matrix RANSAC); the SLAM adds a PnP check against the VIO
  landmarks, which this benchmark cannot run without depth.

The verifier keeps almost every candidate whose pair is a true loop, whatever
the method and n_seq, but it also passes many wrong pairs on Campus, whose
lower image half is repetitive paving seen from the same height. GV/PR, the
metric of Table III, is therefore written to the CSV (``gv_pr``) but not
plotted. The per-image MixVPR reference does not depend on n_seq and is drawn
as a horizontal line.

Takes the same sweeps as plot_recall_vs_communication.py: per dataset an
unverified sweep (``--dataset``, for the candidate counts) and optionally a
verified one (``--verified``), all run with ``--pr-best-match-per-robot``.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from plot_recall_vs_communication import curve, recall_floor, recall_window, set_recall_axis

# (label, method, mode, payload key, colour)
VARIANTS = (
    ("MixVPR", "MixVPR", "last-frame", "MixVPR", "#dc2626"),
    ("JIST", "JIST", "last-frame", "JIST", "#2563eb"),
    ("Ours", "JIST", "frame-argmax", "Ours", "#7c3aed"),
)
REFERENCE = ("MixVPR (every image)", "MixVPR", "every-frame", "MixVPR", "#111827")
PANELS = (
    ("total_mb", "Communication (MB)"),
    ("unverified_precision", "True-loop frame pairs (%)"),
    ("recall", None),  # titled from the recall window
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", required=True, metavar="NAME=DIR", help="unverified sweep")
    parser.add_argument("--verified", action="append", default=[], metavar="NAME=DIR", help="verified sweep")
    parser.add_argument("--n-seq", type=int, nargs="+", default=[5, 10, 15, 20, 30])
    parser.add_argument("--scope", default="inter", choices=("inter", "all"))
    parser.add_argument(
        "--operating-threshold",
        action="append",
        default=["JIST=0.8", "MixVPR=0.4"],
        metavar="METHOD=THRESHOLD",
    )
    parser.add_argument(
        "--recall-min",
        default="0",
        help="bottom of the recall panels in percent, or 'auto': per dataset row, 5 points under the lowest "
        "plotted recall, rounded down to 10",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/recall_vs_communication/verification_vs_sequence_length")
    )
    args = parser.parse_args()
    if args.recall_min != "auto":
        try:
            args.recall_min = float(args.recall_min)
        except ValueError:
            parser.error("--recall-min takes a percentage or 'auto'")
    return args


def operating_point(points: list[dict], threshold: float) -> dict:
    point = min(points, key=lambda point: abs(point["threshold"] - threshold))
    if abs(point["threshold"] - threshold) > 1e-6:
        raise RuntimeError(f"Threshold {threshold} is not on the sweep grid")
    point = dict(point)
    if point["verified"] != "":
        point["gv_pr"] = 100.0 * point["verified"] / point["candidates"] if point["candidates"] else float("nan")
    return point


def main() -> None:
    args = parse_args()
    datasets = [(entry.split("=", 1)[0], Path(entry.split("=", 1)[1])) for entry in args.dataset]
    verified_directories = {entry.split("=", 1)[0]: Path(entry.split("=", 1)[1]) for entry in args.verified}
    if verified_directories and set(verified_directories) != {name for name, _ in datasets}:
        raise SystemExit("--verified must name every --dataset, or none")
    windows = {recall_window(directory, sorted({0, *args.n_seq})) for _, directory in datasets}
    if len(windows) != 1:
        raise SystemExit(f"The datasets' sweeps use different recall windows: {sorted(windows)}")
    window = windows.pop()
    recall_title = ("Recall after 2D verification" if verified_directories else "Recall") + rf", $\pm${window:g} s (%)"
    operating = {key: float(value) for key, value in (entry.split("=") for entry in args.operating_threshold)}

    table = []
    for name, directory in datasets:
        verified = verified_directories.get(name)
        for label, method, mode, payload, _ in (*VARIANTS, REFERENCE):
            for n_seq in [0] if mode == "every-frame" else args.n_seq:
                points = curve(directory, n_seq, method, mode, args.scope, payload, verified)
                point = operating_point(points, operating[method])
                table.append({"dataset": name, "variant": label, "n_seq": n_seq, **point})

    os.environ.setdefault("MPLCONFIGDIR", str(args.output.parent / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(datasets), len(PANELS), figsize=(7.0, 1.75 * len(datasets) + 0.5), squeeze=False, sharex=True
    )
    for row_index, (name, _) in enumerate(datasets):
        for column, (key, ylabel) in enumerate(PANELS):
            axis = axes[row_index][column]
            for label, _, _, _, color in VARIANTS:
                rows = [row for row in table if row["dataset"] == name and row["variant"] == label]
                axis.plot(
                    [row["n_seq"] for row in rows],
                    [row[key] for row in rows],
                    color=color,
                    marker="o",
                    markersize=3,
                    linewidth=1.1,
                    label=label,
                )
            reference = next(row for row in table if row["dataset"] == name and row["variant"] == REFERENCE[0])
            axis.axhline(reference[key], color=REFERENCE[4], linestyle="--", linewidth=1.0, label=REFERENCE[0])
            if key == "total_mb":
                axis.set_yscale("log")
                axis.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
                axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                axis.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            elif key == "recall":
                values = [row["recall"] for row in table if row["dataset"] == name]
                set_recall_axis(axis, recall_floor(values) if args.recall_min == "auto" else args.recall_min)
            else:
                axis.set_ylim(0, 100)
            axis.set_xticks(args.n_seq)
            axis.grid(True, color="#d1d5db", linewidth=0.45)
            axis.tick_params(direction="in", width=0.6)
            for spine in axis.spines.values():
                spine.set_linewidth(0.7)
            if row_index == 0:
                axis.set_title(ylabel or recall_title)
            if column == 0:
                axis.set_ylabel(name)
            if row_index == len(datasets) - 1:
                axis.set_xlabel(r"$n_{\mathrm{seq}}$")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.8)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(suffix), dpi=300)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Wrote {args.output.with_suffix('.png')}, .pdf and .csv")


if __name__ == "__main__":
    main()
