#!/usr/bin/env python3
"""Render a qualitative last-frame versus JIST-refined retrieval example."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=Path("output/jist_refinement_examples/graco_nseq10_candidates.csv"),
    )
    parser.add_argument("--first-sequence", type=int, default=124)
    parser.add_argument("--second-sequence", type=int, default=738)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/jist_refinement_examples"),
    )
    parser.add_argument("--output-stem", default="jist_refinement_example")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_candidate(path: Path, first_sequence: int, second_sequence: int) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                int(row["first_sequence"]) == first_sequence
                and int(row["second_sequence"]) == second_sequence
            ):
                return row
    raise RuntimeError(
        f"Candidate ({first_sequence}, {second_sequence}) was not found in {path}"
    )


def main() -> None:
    args = parse_args()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    candidate = read_candidate(
        project_path(args.candidates_csv), args.first_sequence, args.second_sequence
    )
    paths = (
        (Path(candidate["last_first_image"]), Path(candidate["last_second_image"])),
        (
            Path(candidate["refined_first_image"]),
            Path(candidate["refined_second_image"]),
        ),
    )
    images = [[mpimg.imread(path) for path in row] for row in paths]

    last_score = float(candidate["last_frame_score"])
    refined_score = float(candidate["refined_frame_score"])
    score_gain = float(candidate["similarity_gain"])
    last_yaw = float(candidate["last_yaw_degrees"])
    refined_yaw = float(candidate["refined_yaw_degrees"])
    last_distance = float(candidate["last_distance_m"])
    refined_distance = float(candidate["refined_distance_m"])

    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.48))
    row_colors = ("#D55E00", "#7C3AED")
    same_dataset = candidate["first_dataset"] == candidate["second_dataset"]
    for row_index, row in enumerate(axes):
        for column_index, axis in enumerate(row):
            axis.imshow(images[row_index][column_index], cmap="gray")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(row_colors[row_index])
                spine.set_linewidth(1.25)
            dataset_label = candidate[
                "first_dataset" if column_index == 0 else "second_dataset"
            ].replace("ground-", "Ground ")
            panel_label = (
                f"Sequence {'A' if column_index == 0 else 'B'}"
                if same_dataset
                else dataset_label
            )
            axis.text(
                0.025,
                0.955,
                panel_label,
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=7,
                color="black",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
            )

    fig.text(
        0.5,
        0.985,
        rf"Last frames: sim. $={last_score:.3f}$ | GT: {last_distance:.1f} m, {last_yaw:.1f}$^\circ$",
        ha="center",
        va="top",
        fontsize=7.5,
        color=row_colors[0],
    )
    fig.text(
        0.5,
        0.492,
        rf"Ours: sim. $={refined_score:.3f}$ $(+{score_gain:.3f})$ | "
        rf"GT: {refined_distance:.1f} m, {refined_yaw:.1f}$^\circ$",
        ha="center",
        va="center",
        fontsize=7.5,
        color=row_colors[1],
    )
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.945, wspace=0.025, hspace=0.24)

    png_path = output_dir / f"{args.output_stem}.png"
    pdf_path = output_dir / f"{args.output_stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    if args.show:
        plt.show()
    plt.close(fig)
    print(f"Plot PNG: {png_path}")
    print(f"Plot PDF: {pdf_path}")


if __name__ == "__main__":
    main()
