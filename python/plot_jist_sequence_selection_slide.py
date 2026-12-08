#!/usr/bin/env python3
"""Render a slide-ready JIST input-sequence and frame-selection comparison."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
LAST_COLOR = "#D55E00"
OURS_COLOR = "#7C3AED"
CORRECT_COLOR = "#15803D"
INCORRECT_COLOR = "#B91C1C"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=Path(
            "output/jist_refinement_examples/graco_ground_nseq15_all_candidates.csv"
        ),
    )
    parser.add_argument("--first-sequence", type=int, default=167)
    parser.add_argument("--second-sequence", type=int, default=436)
    parser.add_argument("--n-skip", type=int, default=5)
    parser.add_argument("--n-seq", type=int, default=15)
    parser.add_argument("--jist-input-frames", type=int, default=5)
    parser.add_argument(
        "--show-all-logical-frames",
        action="store_true",
        help="Show all n-seq frames instead of only the frames passed to JIST.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/jist_refinement_examples/graco_ground_nseq15_option_A"),
    )
    parser.add_argument("--output-stem", default="jist_sequence_selection_slide")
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


def reconstruct_sequence(last_image: Path, n_skip: int, n_seq: int) -> list[Path]:
    all_images = sorted(
        (
            path
            for path in last_image.parent.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name,
    )
    sampled_images = all_images[::n_skip]
    sampled_index = {path.name: index for index, path in enumerate(sampled_images)}
    if last_image.name not in sampled_index:
        raise RuntimeError(f"Last image is not present in the sampled stream: {last_image}")
    end = sampled_index[last_image.name] + 1
    start = end - n_seq
    if start < 0:
        raise RuntimeError(f"Cannot reconstruct {n_seq} frames ending at {last_image}")
    sequence = sampled_images[start:end]
    if len(sequence) != n_seq or sequence[-1] != last_image:
        raise RuntimeError(f"Failed to reconstruct the logical sequence ending at {last_image}")
    return sequence


def dataset_label(dataset: str) -> str:
    if dataset.startswith("ground-"):
        return dataset.replace("ground-", "Ground ")
    return dataset


def add_image_axis(
    fig,
    image,
    bounds: tuple[float, float, float, float],
    *,
    border_color: str | None = None,
    border_width: float = 1.4,
    label: str | None = None,
):
    axis = fig.add_axes(bounds)
    axis.imshow(image, cmap="gray")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(border_color is not None)
        if border_color is not None:
            spine.set_color(border_color)
            spine.set_linewidth(border_width)
    if label:
        axis.text(
            0.025,
            0.955,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.7},
        )
    return axis


def main() -> None:
    args = parse_args()
    if args.n_skip < 1 or args.n_seq < 1 or args.jist_input_frames < 1:
        raise ValueError("n-skip, n-seq, and jist-input-frames must all be positive")
    if args.jist_input_frames > args.n_seq:
        raise ValueError("jist-input-frames cannot exceed n-seq")

    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch

    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )

    candidate = read_candidate(
        project_path(args.candidates_csv), args.first_sequence, args.second_sequence
    )
    last_paths = [
        Path(candidate["last_first_image"]),
        Path(candidate["last_second_image"]),
    ]
    refined_paths = [
        Path(candidate["refined_first_image"]),
        Path(candidate["refined_second_image"]),
    ]
    sequences = [
        reconstruct_sequence(last_paths[0], args.n_skip, args.n_seq),
        reconstruct_sequence(last_paths[1], args.n_skip, args.n_seq),
    ]
    refined_offsets = [
        int(candidate["first_selected_offset"]),
        int(candidate["second_selected_offset"]),
    ]
    jist_offsets = [
        args.n_seq - 1
        if args.jist_input_frames == 1
        else int(
            math.floor(
                frame * (args.n_seq - 1) / (args.jist_input_frames - 1) + 0.5
            )
        )
        for frame in range(args.jist_input_frames)
    ]
    for index in range(2):
        if sequences[index][refined_offsets[index]] != refined_paths[index]:
            raise RuntimeError(
                f"Refined offset {refined_offsets[index]} does not match {refined_paths[index]}"
            )

    image_cache: dict[Path, object] = {}

    def load_image(path: Path):
        if path not in image_cache:
            image_cache[path] = mpimg.imread(path)
        return image_cache[path]

    fig = plt.figure(figsize=(13.333, 7.5), dpi=150, facecolor="white")
    first_label = dataset_label(candidate["first_dataset"])
    second_label = dataset_label(candidate["second_dataset"])
    fig.text(
        0.5,
        0.968,
        "JIST sequence retrieval with frame-level refinement",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.925,
        f"Cross-sequence match: {first_label} ↔ {second_label}   |   "
        f"{args.n_seq}-frame logical sequence   |   "
        f"JIST inputs: {', '.join(str(offset + 1) for offset in jist_offsets)}",
        ha="center",
        va="top",
        fontsize=12,
        color="#374151",
    )
    legend_handles = []
    if args.show_all_logical_frames:
        legend_handles.append(
            Line2D([0], [0], color="#6B7280", lw=2, label="Frames passed to JIST")
        )
    legend_handles.extend(
        [
            Line2D([0], [0], color=LAST_COLOR, lw=4, label="Last-frame selection"),
            Line2D([0], [0], color=OURS_COLOR, lw=4, label="Ours: per-frame argmax"),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.902),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=11,
        handlelength=2.1,
        columnspacing=2.6,
    )

    display_offsets = list(range(args.n_seq)) if args.show_all_logical_frames else jist_offsets
    if args.show_all_logical_frames:
        x_start, x_end, gap = 0.125, 0.985, 0.004
        frame_height = 0.135
        row_y = [0.715, 0.525]
        divider_y = 0.47
        panel_y, panel_height = 0.035, 0.40
        panel_title_y, pair_y, pair_height = 0.418, 0.145, 0.245
        metrics_y, status_y = 0.112, 0.071
    else:
        x_start, x_end, gap = 0.185, 0.985, 0.012
        frame_height = 0.205
        row_y = [0.645, 0.405]
        divider_y = 0.365
        panel_y, panel_height = 0.018, 0.325
        panel_title_y, pair_y, pair_height = 0.335, 0.090, 0.220
        metrics_y, status_y = 0.068, 0.035
    frame_width = (
        x_end - x_start - gap * (len(display_offsets) - 1)
    ) / len(display_offsets)
    row_names = [f"Sequence A\n{first_label}", f"Sequence B\n{second_label}"]
    thumbnail_axes: list[list[object]] = [[], []]
    for sequence_index in range(2):
        fig.text(
            0.018,
            row_y[sequence_index] + frame_height / 2,
            row_names[sequence_index],
            ha="left",
            va="center",
            fontsize=13,
            fontweight="bold",
            linespacing=1.25,
        )
        for display_index, frame_index in enumerate(display_offsets):
            path = sequences[sequence_index][frame_index]
            x = x_start + display_index * (frame_width + gap)
            is_jist_input = frame_index in jist_offsets
            axis = add_image_axis(
                fig,
                load_image(path),
                (x, row_y[sequence_index], frame_width, frame_height),
                border_color="#9CA3AF",
                border_width=0.7,
            )
            thumbnail_axes[sequence_index].append(axis)
            axis.text(
                0.5,
                -0.075,
                str(frame_index + 1),
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
                color="#111827" if is_jist_input else "#6B7280",
                fontweight="bold" if is_jist_input else "normal",
            )
    fig.add_artist(Line2D([0.03, 0.97], [divider_y, divider_y], color="#D1D5DB", lw=0.9))

    panel_specs = [
        {
            "x": 0.045,
            "title": "Last-frame selection",
            "color": LAST_COLOR,
            "paths": last_paths,
            "score": float(candidate["last_frame_score"]),
            "distance": float(candidate["last_distance_m"]),
            "yaw": float(candidate["last_yaw_degrees"]),
            "positive": bool(int(candidate["last_positive"])),
            "gain": None,
        },
        {
            "x": 0.535,
            "title": "Ours: per-frame argmax",
            "color": OURS_COLOR,
            "paths": refined_paths,
            "score": float(candidate["refined_frame_score"]),
            "distance": float(candidate["refined_distance_m"]),
            "yaw": float(candidate["refined_yaw_degrees"]),
            "positive": bool(int(candidate["refined_positive"])),
            "gain": float(candidate["similarity_gain"]),
        },
    ]
    for panel in panel_specs:
        panel_box = FancyBboxPatch(
            (panel["x"], panel_y),
            0.42,
            panel_height,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor="#FAFAFA",
            edgecolor="#E5E7EB",
            linewidth=0.9,
            zorder=-1,
        )
        fig.add_artist(panel_box)
        fig.text(
            panel["x"] + 0.21,
            panel_title_y,
            panel["title"],
            ha="center",
            va="top",
            fontsize=15,
            fontweight="bold",
            color=panel["color"],
        )
        pair_axes = []
        for image_index, path in enumerate(panel["paths"]):
            image_x = panel["x"] + 0.012 + image_index * 0.204
            pair_axis = add_image_axis(
                fig,
                load_image(path),
                (image_x, pair_y, 0.194, pair_height),
                border_color=panel["color"],
                border_width=2.0,
                label=(first_label if image_index == 0 else second_label),
            )
            pair_axes.append(pair_axis)
        gain_text = "" if panel["gain"] is None else f"  (+{panel['gain']:.3f})"
        fig.text(
            panel["x"] + 0.21,
            metrics_y,
            f"Similarity: {panel['score']:.3f}{gain_text}   |   "
            f"GT: {panel['distance']:.2f} m, {panel['yaw']:.2f}°",
            ha="center",
            va="center",
            fontsize=11.5,
            color="#111827",
        )
        status_color = CORRECT_COLOR if panel["positive"] else INCORRECT_COLOR
        status_text = "Correct match" if panel["positive"] else "Incorrect match (> 5 m)"
        fig.text(
            panel["x"] + 0.21,
            status_y,
            status_text,
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color=status_color,
        )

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
