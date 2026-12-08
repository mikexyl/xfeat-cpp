#!/usr/bin/env python3
"""Combine cached Campus and GRACO verification-off PR curves in a 2x3 figure."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VARIANTS = (
    ("JIST", "last-frame", "JIST", "#2563eb"),
    ("JIST", "frame-argmax", "Ours", "#7c3aed"),
    ("MixVPR", "last-frame", "MixVPR", "#dc2626"),
    ("SALAD", "last-frame", "SALAD", "#059669"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campus-results",
        type=Path,
        default=Path("output/campus_pr/pr_sweep_results.csv"),
    )
    parser.add_argument(
        "--graco-results",
        type=Path,
        default=Path("output/jist_mixvpr_pr/pr_sweep_results.csv"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/campus_graco_pr")
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_pooled_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Cached PR CSV does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if row.get("evaluation_scope", "all") == "all"
            and row["verification_stage"] == "off"
        ]
    if not rows:
        raise RuntimeError(f"No pooled verification-off rows found in {path}")
    return rows


def curve_points(
    rows: list[dict[str, str]], n_seq: int, method: str, mode: str
) -> list[tuple[float, float]]:
    curve = sorted(
        (
            row
            for row in rows
            if int(row["n_seq"]) == n_seq
            and row["method"] == method
            and row["evaluation_mode"] == mode
        ),
        key=lambda row: float(row["threshold"]),
        reverse=True,
    )
    if not curve:
        raise RuntimeError(f"Missing {method}/{mode} curve for n_seq={n_seq}")
    points = [
        (100.0 * float(row["recall"]), 100.0 * float(row["precision"]))
        for row in curve
        if math.isfinite(float(row["precision"]))
    ]
    if not points or points[0] != (0.0, 100.0):
        points.insert(0, (0.0, 100.0))
    return points


def configure_axis(axis) -> None:
    axis.set_xlim(-1, 101)
    axis.set_ylim(-1, 101)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks(range(0, 101, 50))
    axis.set_yticks(range(0, 101, 25))
    axis.grid(True, color="#d1d5db", linewidth=0.45)
    axis.tick_params(direction="in", length=2.5, width=0.6)
    for spine in axis.spines.values():
        spine.set_linewidth(0.7)


def main() -> None:
    args = parse_args()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox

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

    datasets = (
        ("Campus", read_pooled_rows(project_path(args.campus_results))),
        ("GRACO", read_pooled_rows(project_path(args.graco_results))),
    )
    sequence_sizes = (5, 10, 15)
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(3.5, 3.35),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row_index, (_, rows) in enumerate(datasets):
        reference = curve_points(rows, 0, "MixVPR", "every-frame")
        for column_index, n_seq in enumerate(sequence_sizes):
            axis = axes[row_index, column_index]
            for method, mode, label, color in VARIANTS:
                points = curve_points(rows, n_seq, method, mode)
                axis.plot(
                    [point[0] for point in points],
                    [point[1] for point in points],
                    color=color,
                    linewidth=1.15,
                    label=label,
                )
            axis.plot(
                [point[0] for point in reference],
                [point[1] for point in reference],
                color="#111827",
                linestyle="--",
                linewidth=1.25,
                label="MixVPR (reference)",
            )
            configure_axis(axis)
            if row_index == 0:
                axis.set_title(rf"$n_{{\mathrm{{seq}}}} = {n_seq}$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend_items = dict(zip(labels, handles, strict=True))
    first_row_labels = ("JIST", "MixVPR", "SALAD", "Ours")
    fig.legend(
        [legend_items[label] for label in first_row_labels],
        first_row_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.160),
        ncol=4,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.5,
        columnspacing=0.65,
        fontsize=8,
    )
    fig.legend(
        [legend_items["MixVPR (reference)"]],
        ["MixVPR (reference)"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.108),
        ncol=1,
        frameon=False,
        handlelength=2.2,
        handletextpad=0.5,
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.13,
        right=0.94,
        bottom=0.29,
        top=0.94,
        wspace=0.18,
        hspace=0.0,
    )

    # Equal-aspect axes can absorb GridSpec's hspace instead of visibly moving.
    # Reposition the two rows directly so the rendered axes have a 4% figure gap.
    fig.canvas.draw()
    positions = [[axis.get_position() for axis in row] for row in axes]
    row_height = min(position.height for row in positions for position in row)
    plot_center = (
        max(position.y1 for position in positions[0])
        + min(position.y0 for position in positions[1])
    ) / 2.0
    row_gap = 0.04
    row_y = (
        plot_center + row_gap / 2.0,
        plot_center - row_gap / 2.0 - row_height,
    )
    for row_index, row in enumerate(axes):
        for axis, position in zip(row, positions[row_index], strict=True):
            axis.set_position(
                [position.x0, row_y[row_index], position.width, row_height]
            )

    row_centers = tuple(y + row_height / 2.0 for y in row_y)
    fig.supxlabel("Recall (%)", fontsize=8, y=0.255)
    fig.supylabel("Precision (%)", fontsize=8, x=0.015, y=plot_center)
    fig.text(
        0.985,
        row_centers[0],
        "Campus",
        rotation=-90,
        ha="center",
        va="center",
        fontsize=8,
    )
    fig.text(
        0.985,
        row_centers[1],
        "GRACO",
        rotation=-90,
        ha="center",
        va="center",
        fontsize=8,
    )

    png_path = output_dir / "pr_curves_verification_off_campus_graco.png"
    pdf_path = output_dir / "pr_curves_verification_off_campus_graco.pdf"
    figure_width, figure_height = fig.get_size_inches()
    crop_bottom_inches = 0.39
    crop_top_inches = 0.19
    output_bbox = Bbox.from_bounds(
        0.0,
        crop_bottom_inches,
        figure_width,
        figure_height - crop_bottom_inches - crop_top_inches,
    )
    fig.savefig(png_path, dpi=300, bbox_inches=output_bbox)
    fig.savefig(pdf_path, bbox_inches=output_bbox)
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Plot PNG: {png_path}")
    print(f"Plot PDF: {pdf_path}")


if __name__ == "__main__":
    main()
