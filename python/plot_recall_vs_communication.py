#!/usr/bin/env python3
"""Recall against loop-closure communication over the retrieval threshold.

Reads PR sweeps run with ``jist_mixvpr_recall_example --pr-best-match-per-robot``
(``plot_jist_mixvpr_pr.py --best-match-per-robot --threshold-count 60``, so
that 0.8 is on the JIST grid; README of the command in docs/JIST_FRAME_REFINEMENT.md).
Under that flag the candidates follow the SLAM
loop-closure module: every query (a group, or an image at n_seq = 0) is
broadcast to the other robots, each robot searches it in its own database, and
only the best match there becomes a verification candidate if it reaches the
threshold. ``predicted_positives`` is then the number of verification requests.

Communication is counted as in Table III of the paper: the bytes received by
all robots, summed, for

* place recognition: each query descriptor reaches the robots with a lower
  id, 8 + 4 * 512 bytes each (``computeBowQueryPayloadBytes``). SB-SLAM's
  DistributedLoopClosure subscribes only to the descriptors of higher-id
  robots, and the lower-id robot of a pair searches in both directions, so a
  descriptor of robot k is received k times, not R - 1 (``SLAM_ROBOT_ORDER``
  gives the Campus ids, other datasets use the log's order);
* geometric verification: one VLC frame (keypoints, landmark ids, XFeat
  descriptors, bearings, depths) per inter-robot candidate;
* refinement (Ours only): one bundle of the 5 JIST frame descriptors per
  candidate (``computeJistRefinementBundlePayloadBytes``).

Intra-robot candidates are verified on board and cost nothing, so only the
inter-robot scope is used, for recall as well. Sweeps run with
``--pr-causal`` also count the candidates as the SLAM does: each inter-robot
pair is compared once, by its later group; without it a pair is searched from
both sides and the candidate count is about twice the SLAM's. The per-candidate payloads are
the means measured in the Campus runs of Table III (lcd_log.csv, received
bytes / VPR matches), pooled over the 10- and 15-keyframe runs of each variant.

With ``--verified NAME=DIR`` (a sweep of the same dataset run with
``--pr-enable-verification``), recall is the recall after geometric
verification (XFeat + LighterGlue + RANSAC). The communication still comes
from the unverified sweep, because every candidate is sent before it is
verified.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
from pathlib import Path

DESCRIPTOR_BYTES = 8 + 4 * 512
# Means per verification candidate in the Table III runs (bytes).
VLC_BYTES = {"MixVPR": 31369.7, "JIST": 34886.7, "Ours": 37835.9}
REFINEMENT_BYTES = 8284.7
# CaseNet (CaseVPR) descriptors are 14 x 768 = 10752-D. No SLAM run measured them, so its messages
# are scaled from the formulas the SLAM counts with: a query is 8 + 4 * D bytes
# (computeBowQueryPayloadBytes), a refinement bundle 12 + 4 * frames * (D + 1)
# (computeJistRefinementBundlePayloadBytes), with the measured mean frame count of Ours' bundles.
# The VLC frame does not depend on the network: JIST's mean for the last frame, Ours' for a refined pair.
CASEVPR_DIM = 10752
SALAD_DIM = 544  # DINOv2 SALAD, compact descriptor; its query is scaled the same way
_BUNDLE_FRAMES = (REFINEMENT_BYTES - 12) / (4 * (512 + 1))
# Payload key -> (query descriptor, VLC frame per candidate, refinement bundle per candidate), bytes.
PAYLOADS = {
    "MixVPR": (DESCRIPTOR_BYTES, VLC_BYTES["MixVPR"], 0.0),
    "JIST": (DESCRIPTOR_BYTES, VLC_BYTES["JIST"], 0.0),
    "Ours": (DESCRIPTOR_BYTES, VLC_BYTES["Ours"], REFINEMENT_BYTES),
    "SALAD": (8 + 4 * SALAD_DIM, VLC_BYTES["JIST"], 0.0),
    "CaseVPR": (8 + 4 * CASEVPR_DIM, VLC_BYTES["JIST"], 0.0),
    "CaseVPR-refined": (8 + 4 * CASEVPR_DIM, VLC_BYTES["Ours"], 12 + 4 * _BUNDLE_FRAMES * (CASEVPR_DIM + 1)),
}
# Robot ids of the SB-SLAM Campus runs (robot_names_campus.yaml); a lower id receives the descriptors of higher ids.
SLAM_ROBOT_ORDER = ("hathor", "sparkal1", "sparkal2", "thoth", "acl_jackal", "acl_jackal2")

# (label, method, mode, n_seq panel or 0 for the per-image reference, payload key, colour, line style)
VARIANTS = (
    ("MixVPR", "MixVPR", "last-frame", None, "MixVPR", "#dc2626", "-"),
    ("JIST", "JIST", "last-frame", None, "JIST", "#2563eb", "-"),
    ("Ours", "JIST", "frame-argmax", None, "Ours", "#7c3aed", "-"),
    ("MixVPR (every image)", "MixVPR", "every-frame", 0, "MixVPR", "#111827", "--"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="a sweep directory with pr_nseq_<n>.csv/.log files, repeatable (one figure row each)",
    )
    parser.add_argument(
        "--verified",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="the verified sweep of dataset NAME: plot recall after geometric verification",
    )
    parser.add_argument("--n-seq", type=int, nargs="+", default=[5, 10, 15])
    parser.add_argument("--scope", default="inter", choices=("inter", "all"))
    parser.add_argument(
        "--operating-threshold",
        action="append",
        default=["JIST=0.8", "MixVPR=0.4"],
        metavar="METHOD=THRESHOLD",
        help="thresholds used in the SLAM runs, marked on the curves",
    )
    parser.add_argument(
        "--recall-min",
        default="0",
        help="bottom of the recall axes in percent, or 'auto': per dataset row, 5 points under the lowest "
        "operating-point or plateau recall, rounded down to 10",
    )
    parser.add_argument("--output", type=Path, default=Path("output/recall_vs_communication"))
    args = parser.parse_args()
    if args.recall_min != "auto":
        try:
            args.recall_min = float(args.recall_min)
        except ValueError:
            parser.error("--recall-min takes a percentage or 'auto'")
    return args


def recall_floor(values) -> float:
    """Recall axis floor for --recall-min auto: 5 points under the lowest value, rounded down to 10."""
    return max(0.0, 10.0 * math.floor((min(values) - 5.0) / 10.0))


def set_recall_axis(axis, floor: float) -> None:
    import matplotlib.ticker

    span = 100.0 - floor
    axis.set_ylim(floor - 0.02 * span, 100.0 + 0.02 * span)
    axis.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5 if span <= 20 else 10 if span <= 50 else 25))


def query_counts(log_path: Path) -> dict[str, int]:
    """Queries (groups, or images at n_seq = 0) per robot, in the log's order."""
    text = log_path.read_text()
    counts = {name: int(count) for name, count in re.findall(r"^  (?!Total:)(\S+)\s+\d+ images.*-> (\d+) groups$", text, re.M)}
    total = int(re.search(r"Total:\s+\d+ images -> (\d+) (?:groups|framewise samples)", text).group(1))
    if sum(counts.values()) != total:
        raise RuntimeError(f"Per-robot query counts in {log_path} do not add up to {total}")
    return counts


def descriptor_receptions(counts: dict[str, int]) -> int:
    """Query descriptors received under SB-SLAM's routing: robot k's descriptors reach the k lower-id robots."""
    order = list(SLAM_ROBOT_ORDER) if set(counts) <= set(SLAM_ROBOT_ORDER) else list(counts)
    ranked = sorted(counts, key=order.index)
    return sum(rank * counts[name] for rank, name in enumerate(ranked))


def sweep_rows(directory: Path, n_seq: int, method: str, mode: str, scope: str, stage: str) -> list[dict]:
    rows = [
        row
        for row in csv.DictReader((directory / f"pr_nseq_{n_seq}.csv").open())
        if row["method"] == method
        and row["evaluation_mode"] == mode
        and row["evaluation_scope"] == scope
        and row["verification_stage"] == stage
    ]
    if not rows:
        raise RuntimeError(f"No {method},{mode},{scope},{stage} rows in {directory}/pr_nseq_{n_seq}.csv")
    return rows


def recall_window(directory: Path, n_seq_values) -> float:
    """The per-endpoint recall credit window of the sweeps (--recall-tolerance), from their logs."""
    windows = set()
    for n_seq in n_seq_values:
        text = (directory / f"pr_nseq_{n_seq}.log").read_text()
        match = re.search(r"Recall window:\s+\+/-([0-9.eE+-]+) s", text) or re.search(
            r"GT query sampling:\s+([0-9.eE+-]+) s", text
        )
        windows.add(float(match.group(1)))
    if len(windows) != 1:
        raise RuntimeError(f"Sweeps in {directory} use different recall windows: {sorted(windows)}")
    return windows.pop()


def curve(
    directory: Path,
    n_seq: int,
    method: str,
    mode: str,
    scope: str,
    payload: str,
    verified_directory: Path | None = None,
):
    rows = sweep_rows(directory, n_seq, method, mode, scope, "off")
    verified = {}
    if verified_directory is not None:
        verified = {
            row["threshold"]: row
            for row in sweep_rows(verified_directory, n_seq, method, mode, scope, "verified")
        }
        if set(verified) != {row["threshold"] for row in rows}:
            raise RuntimeError(f"Threshold grids differ between {directory} and {verified_directory} (n_seq={n_seq})")
    descriptor_bytes, vlc_bytes, refinement_bytes = PAYLOADS[payload]
    broadcast = descriptor_receptions(query_counts(directory / f"pr_nseq_{n_seq}.log")) * descriptor_bytes
    per_candidate = vlc_bytes + refinement_bytes
    points = []
    for row in sorted(rows, key=lambda row: float(row["threshold"]), reverse=True):
        candidates = int(row["predicted_positives"])
        accepted = verified.get(row["threshold"], row)
        points.append(
            {
                "threshold": float(row["threshold"]),
                "candidates": candidates,
                "verified": int(accepted["predicted_positives"]) if verified else "",
                "recall": 100.0 * float(accepted["recall"]),
                "unverified_recall": 100.0 * float(row["recall"]),
                "precision": 100.0 * float(accepted["precision"]),
                "unverified_precision": 100.0 * float(row["precision"]),
                "place_recognition_mb": broadcast / 1e6,
                "verification_mb": candidates * vlc_bytes / 1e6,
                "refinement_mb": candidates * refinement_bytes / 1e6,
                "total_mb": (broadcast + candidates * per_candidate) / 1e6,
            }
        )
    return points


def main() -> None:
    args = parse_args()
    datasets = [(entry.split("=", 1)[0], Path(entry.split("=", 1)[1])) for entry in args.dataset]
    verified_directories = {entry.split("=", 1)[0]: Path(entry.split("=", 1)[1]) for entry in args.verified}
    unknown = set(verified_directories) - {name for name, _ in datasets}
    if unknown:
        raise SystemExit(f"--verified names no --dataset: {', '.join(sorted(unknown))}")
    operating = {key: float(value) for key, value in (entry.split("=") for entry in args.operating_threshold)}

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
        len(datasets),
        len(args.n_seq),
        figsize=(7.0, 1.95 * len(datasets) + 0.55),
        squeeze=False,
        sharex="row",
        sharey="row",
    )
    table = []
    for row_index, (name, directory) in enumerate(datasets):
        row_recalls = []  # operating points and plateaus, for --recall-min auto
        for column, n_seq in enumerate(args.n_seq):
            axis = axes[row_index][column]
            for label, method, mode, fixed_n_seq, payload, color, linestyle in VARIANTS:
                panel_n_seq = n_seq if fixed_n_seq is None else fixed_n_seq
                points = curve(
                    directory, panel_n_seq, method, mode, args.scope, payload, verified_directories.get(name)
                )
                for point in points:
                    table.append({"dataset": name, "panel_n_seq": n_seq, "n_seq": panel_n_seq, "variant": label, **point})
                axis.plot(
                    [point["total_mb"] for point in points],
                    [point["recall"] for point in points],
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.1,
                    label=label,
                )
                row_recalls.append(max(point["recall"] for point in points))
                threshold = operating.get(method)
                if threshold is not None:
                    point = min(points, key=lambda point: abs(point["threshold"] - threshold))
                    if abs(point["threshold"] - threshold) < 1e-6:
                        row_recalls.append(point["recall"])
                        axis.plot(
                            point["total_mb"],
                            point["recall"],
                            marker="o",
                            markersize=3.5,
                            markerfacecolor="white" if linestyle == "--" else color,
                            markeredgecolor=color,
                            markeredgewidth=0.9,
                            linestyle="none",
                        )
            axis.set_xscale("log")
            subs = (1.0, 2.0, 5.0) if len(args.n_seq) <= 3 else (1.0,)  # decades only in narrow panels
            axis.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=subs))
            axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
            axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            axis.grid(True, which="major", color="#d1d5db", linewidth=0.45)
            axis.grid(True, which="minor", color="#eef0f3", linewidth=0.3)
            axis.tick_params(which="both", direction="in", width=0.6)
            for spine in axis.spines.values():
                spine.set_linewidth(0.7)
            if row_index == 0:
                axis.set_title(rf"$n_{{\mathrm{{seq}}}} = {n_seq}$")
            if column == 0:
                stage = "Verified recall" if name in verified_directories else "Recall"
                window = recall_window(directory, sorted({0, *args.n_seq}))
                axis.set_ylabel(f"{name}\n{stage}, $\\pm${window:g} s (%)")
        floor = recall_floor(row_recalls) if args.recall_min == "auto" else args.recall_min
        for axis in axes[row_index]:
            set_recall_axis(axis, floor)
        if floor > 0:  # start the shared x axis just before the first point above the floor
            visible = [row["total_mb"] for row in table if row["dataset"] == name and row["recall"] >= floor]
            axes[row_index][0].set_xlim(left=min(visible) / 1.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    marker = matplotlib.lines.Line2D([], [], marker="o", color="#6b7280", markersize=3.5, linestyle="none")
    thresholds = ", ".join(f"{'JIST/Ours' if key == 'JIST' else key} {value:g}" for key, value in operating.items())
    fig.legend(
        handles + [marker],
        labels + [f"Table III threshold ({thresholds})"],
        loc="upper center",
        ncol=5,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.0,
    )
    fig.supxlabel("Loop-closure communication (MB, log scale)", fontsize=8, y=0.01)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93), h_pad=0.6, w_pad=0.6)
    for suffix in (".png", ".pdf"):
        fig.savefig(args.output.with_suffix(suffix), dpi=300)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"Wrote {args.output.with_suffix('.png')}, .pdf and .csv")


if __name__ == "__main__":
    main()
