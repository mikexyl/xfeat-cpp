#!/usr/bin/env python3
"""Sweep VPR thresholds and plot verification-off temporal-loop PR curves."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Per-image curves stored under n_seq = 0 and drawn in every panel. MixVPR comes
# from this script's own --n-seq 0 sweep. CaseVPR (its official Python
# sequence-to-frame pipeline) is merged in by python/eval_casevpr_seq2frame.py
# and has no geometric verification stage. CaseVPR rows at a panel's n_seq
# (eval_casevpr_seq2frame.py --n-seq, the window spread over n_seq images)
# replace the n_seq = 0 curve in that panel. seq2frame-group rows (--group-queries,
# one query per group) exist only at n_seq > 0 and are drawn where present.
REFERENCE_VARIANTS = (
    ("MixVPR", "every-frame", "MixVPR (reference)", "#111827", "--"),
    ("CaseVPR", "seq2frame", "CaseVPR (seq2frame)", "#d97706", "-."),
    ("CaseVPR", "seq2frame-group", "CaseVPR (per group)", "#92400e", ":"),
)
SWEPT_REFERENCE = ("MixVPR", "every-frame")
EXTERNAL_REFERENCES = {("CaseVPR", "seq2frame"), ("CaseVPR", "seq2frame-group")}
# Grouped (n_seq > 0) variants that older cached CSVs may not contain.
OPTIONAL_VARIANTS = {("JIST", "adaptseq-v2")} | EXTERNAL_REFERENCES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--executable",
        type=Path,
        default=Path("build/examples/jist_mixvpr_recall_example"),
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/graco"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "ground-01",
            "ground-02",
            "ground-03",
            "ground-04",
            "ground-05",
            "ground-06",
        ],
    )
    parser.add_argument(
        "--jist-engine",
        type=Path,
        default=Path("onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine"),
    )
    parser.add_argument(
        "--mixvpr-engine",
        type=Path,
        default=Path("onnx_model/trt/mixvpr_resnet50_512d_fp16.engine"),
    )
    parser.add_argument(
        "--salad-engine",
        type=Path,
        default=Path("onnx_model/trt/dino_salad_512_32_544d_fp16.engine"),
    )
    parser.add_argument("--verification", action="store_true")
    parser.add_argument(
        "--xfeat-engine",
        type=Path,
        default=Path("onnx_model/trt/xfeat_320x224_fp16.engine"),
    )
    parser.add_argument(
        "--lighterglue-engine",
        type=Path,
        default=Path("onnx_model/trt/lg_320x224_dyn_fp16.engine"),
    )
    parser.add_argument("--xfeat-top-k", type=int, default=500)
    parser.add_argument("--verification-min-matches", type=int, default=20)
    parser.add_argument("--ransac-min-inliers", type=int, default=15)
    parser.add_argument("--ransac-min-inlier-ratio", type=float, default=0.25)
    parser.add_argument("--ransac-reprojection-threshold", type=float, default=2.0)
    parser.add_argument("--ransac-confidence", type=float, default=0.999)
    parser.add_argument("--ransac-max-iterations", type=int, default=2000)
    parser.add_argument("--n-skip", type=int, default=5)
    parser.add_argument("--n-seq", type=int, nargs="+", default=[5, 10, 15, 30])
    parser.add_argument("--positive-distance", type=float, default=5.0)
    parser.add_argument("--positive-yaw-degrees", type=float, default=30.0)
    parser.add_argument("--min-time-separation", type=float, default=30.0)
    parser.add_argument("--gt-sample-period", type=float, default=1.0)
    parser.add_argument("--temporal-match-tolerance", type=float, default=5.0)
    parser.add_argument("--pose-max-dt", type=float, default=0.02)
    parser.add_argument("--skip-unposed-images", action="store_true")
    parser.add_argument("--threshold-count", type=int, default=40)
    parser.add_argument("--jist-threshold-min", type=float, default=0.4)
    parser.add_argument("--jist-threshold-max", type=float, default=0.99)
    parser.add_argument("--mixvpr-threshold-min", type=float, default=0.4)
    parser.add_argument("--mixvpr-threshold-max", type=float, default=0.9)
    parser.add_argument("--salad-threshold-min", type=float, default=0.0)
    parser.add_argument("--salad-threshold-max", type=float, default=0.95)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=0,
        help="Limit each dataset for testing; 0 processes all groups",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to output/jist_mixvpr_pr[_verified] according to --verification",
    )
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--plot-scope",
        choices=("all", "intra", "inter"),
        default="all",
        help="GT/detection scope to draw from a scope-aware cached CSV",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Replace the curves produced for the requested n_seq values in an existing "
        "consolidated CSV and retain all other curves (including merged CaseVPR rows)",
    )
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.n_skip <= 0 or any(value != 0 and value < 5 for value in args.n_seq):
        parser.error("--n-skip must be positive; --n-seq values must be 0 or >= 5")
    if len(set(args.n_seq)) != len(args.n_seq) or args.jobs <= 0:
        parser.error("--n-seq must be unique and --jobs must be positive")
    if args.threshold_count < 2:
        parser.error("--threshold-count must be at least 2")
    for minimum, maximum, label in (
        (args.jist_threshold_min, args.jist_threshold_max, "JIST"),
        (args.mixvpr_threshold_min, args.mixvpr_threshold_max, "MixVPR"),
        (args.salad_threshold_min, args.salad_threshold_max, "SALAD"),
    ):
        if not -1 <= minimum < maximum <= 1:
            parser.error(f"Invalid {label} threshold range")
    if (
        args.xfeat_top_k <= 0
        or args.verification_min_matches < 8
        or args.ransac_min_inliers < 8
        or not 0 <= args.ransac_min_inlier_ratio <= 1
        or args.ransac_reprojection_threshold <= 0
        or not 0 < args.ransac_confidence < 1
        or args.ransac_max_iterations <= 0
    ):
        parser.error("XFeat/LightGlue/RANSAC verification parameters are invalid")
    return args


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def run_sweep(args: argparse.Namespace, n_seq: int, output_dir: Path) -> list[dict[str, str]]:
    csv_path = output_dir / f"pr_nseq_{n_seq}.csv"
    log_path = output_dir / f"pr_nseq_{n_seq}.log"
    gt_path = output_dir / f"ground_truth_loops_nseq_{n_seq}.csv"
    command = [
        str(project_path(args.executable)),
        "--dataset-root",
        str(args.dataset_root),
        "--datasets",
        *args.datasets,
        "--jist-engine",
        str(args.jist_engine),
        "--mixvpr-engine",
        str(args.mixvpr_engine),
        "--salad-engine",
        str(args.salad_engine),
        "--n-skip",
        str(args.n_skip),
        "--n-seq",
        str(n_seq),
        "--positive-distance",
        str(args.positive_distance),
        "--positive-yaw-degrees",
        str(args.positive_yaw_degrees),
        "--min-time-separation",
        str(args.min_time_separation),
        "--gt-sample-period",
        str(args.gt_sample_period),
        "--temporal-match-tolerance",
        str(args.temporal_match_tolerance),
        "--pose-max-dt",
        str(args.pose_max_dt),
        "--max-sequences",
        str(args.max_sequences),
        "--pr-curve-csv",
        str(csv_path),
        "--pr-threshold-count",
        str(args.threshold_count),
        "--pr-jist-threshold-min",
        str(args.jist_threshold_min),
        "--pr-jist-threshold-max",
        str(args.jist_threshold_max),
        "--pr-mixvpr-threshold-min",
        str(args.mixvpr_threshold_min),
        "--pr-mixvpr-threshold-max",
        str(args.mixvpr_threshold_max),
        "--pr-salad-threshold-min",
        str(args.salad_threshold_min),
        "--pr-salad-threshold-max",
        str(args.salad_threshold_max),
        "--gt-loops-csv",
        str(gt_path),
    ]
    if args.verification:
        command.extend(
            [
                "--pr-enable-verification",
                "--xfeat-engine",
                str(args.xfeat_engine),
                "--lighterglue-engine",
                str(args.lighterglue_engine),
                "--xfeat-top-k",
                str(args.xfeat_top_k),
                "--verification-min-matches",
                str(args.verification_min_matches),
                "--ransac-min-inliers",
                str(args.ransac_min_inliers),
                "--ransac-min-inlier-ratio",
                str(args.ransac_min_inlier_ratio),
                "--ransac-reprojection-threshold",
                str(args.ransac_reprojection_threshold),
                "--ransac-confidence",
                str(args.ransac_confidence),
                "--ransac-max-iterations",
                str(args.ransac_max_iterations),
            ]
        )
    if args.skip_unposed_images:
        command.append("--skip-unposed-images")
    print(f"Starting PR sweep n_seq={n_seq}; log: {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if process.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        )
        raise RuntimeError(
            f"PR sweep n_seq={n_seq} failed with exit code {process.returncode}; "
            f"see {log_path}\n{tail}"
        )
    with csv_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    print(f"Completed PR sweep n_seq={n_seq}", flush=True)
    return rows


def validate(rows: list[dict[str, str]], args: argparse.Namespace) -> None:
    expected_variants = {
        ("JIST", "last-frame"),
        ("JIST", "frame-argmax"),
        ("MixVPR", "last-frame"),
        ("SALAD", "last-frame"),
    }
    scopes = {row.get("evaluation_scope", "all") for row in rows}
    expected_scopes = {"all", "intra", "inter"} if "evaluation_scope" in rows[0] else {"all"}
    if scopes != expected_scopes:
        raise RuntimeError(f"Unexpected evaluation scopes: {sorted(scopes)}")
    for scope in scopes:
        gt_counts = {
            int(row["ground_truth_loops"])
            for row in rows
            if row.get("evaluation_scope", "all") == scope
        }
        if len(gt_counts) != 1:
            raise RuntimeError(
                f"GT denominator changed for scope={scope}: {sorted(gt_counts)}"
            )
    for n_seq in args.n_seq:
        subset = [row for row in rows if int(row["n_seq"]) == n_seq]
        expected_stage = "verified" if args.verification else "off"
        for scope in scopes:
            scoped_subset = [
                row
                for row in subset
                if row.get("evaluation_scope", "all") == scope
            ]
            variants = {
                (row["method"], row["evaluation_mode"]) for row in scoped_subset
            }
            if n_seq == 0:
                # Externally merged references may sit next to the swept one.
                expected_for_group = {SWEPT_REFERENCE} | (variants & EXTERNAL_REFERENCES)
            else:
                # CSVs written before a refinement was added lack its rows.
                expected_for_group = expected_variants | (variants & OPTIONAL_VARIANTS)
            if variants != expected_for_group or any(
                row["verification_stage"]
                != (
                    "off"
                    if (row["method"], row["evaluation_mode"]) in EXTERNAL_REFERENCES
                    else expected_stage
                )
                for row in scoped_subset
            ):
                raise RuntimeError(
                    f"Unexpected PR variants for n_seq={n_seq}, scope={scope}"
                )
            for variant in expected_for_group:
                curve = [
                    row
                    for row in scoped_subset
                    if (row["method"], row["evaluation_mode"]) == variant
                ]
                if len(curve) != args.threshold_count:
                    raise RuntimeError(
                        f"Wrong threshold count for {variant}, n_seq={n_seq}, scope={scope}"
                    )


def write_consolidated(rows: list[dict[str, str]], path: Path) -> None:
    rows = sorted(
        rows,
        key=lambda row: (
            int(row["n_seq"]),
            row["method"],
            row["evaluation_mode"],
            row.get("evaluation_scope", "all"),
            -float(row["threshold"]),
        ),
    )
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def consolidate_gt(args: argparse.Namespace, output_dir: Path) -> Path:
    paths = [
        output_dir / f"ground_truth_loops_nseq_{n_seq}.csv" for n_seq in args.n_seq
    ]
    reference = paths[0].read_bytes()
    for path in paths[1:]:
        if path.read_bytes() != reference:
            raise RuntimeError(f"GT extraction differs between {paths[0]} and {path}")
    destination = output_dir / "ground_truth_loops.csv"
    shutil.copyfile(paths[0], destination)
    return destination


def plot(rows: list[dict[str, str]], args: argparse.Namespace, output_dir: Path) -> tuple[Path, Path]:
    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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

    plot_rows = [
        row
        for row in rows
        if row.get("evaluation_scope", "all") == args.plot_scope
    ]
    if not plot_rows:
        raise RuntimeError(f"No cached PR rows are available for scope={args.plot_scope}")

    variants = (
        ("JIST", "last-frame", "JIST", "#2563eb"),
        ("JIST", "frame-argmax", "Ours", "#7c3aed"),
        ("JIST", "adaptseq-v2", "AdaptSeq-V2", "#ec4899"),
        ("MixVPR", "last-frame", "MixVPR", "#dc2626"),
        ("SALAD", "last-frame", "SALAD", "#059669"),
    )
    group_sizes = sorted(
        {int(row["n_seq"]) for row in plot_rows if int(row["n_seq"]) > 0}
    )
    panel_sizes = [n_seq for n_seq in group_sizes if n_seq in (5, 10, 15)] or group_sizes or [0]

    def sorted_curve(n_seq: int, method: str, mode: str) -> list[dict[str, str]]:
        return sorted(
            (
                row
                for row in plot_rows
                if int(row["n_seq"]) == n_seq
                and row["method"] == method
                and row["evaluation_mode"] == mode
            ),
            key=lambda row: float(row["threshold"]),
            reverse=True,
        )

    reference_curves = []
    for method, mode, label, color, linestyle in REFERENCE_VARIANTS:
        per_image = sorted_curve(0, method, mode)
        matched = {
            n_seq: sorted_curve(n_seq, method, mode) for n_seq in panel_sizes if n_seq > 0
        }
        matched = {n_seq: curve for n_seq, curve in matched.items() if curve}
        if matched and per_image and len(matched) != len(panel_sizes):
            print(
                f"Warning: {label} has window-matched rows for n_seq={sorted(matched)} only; "
                "the other panels show its n_seq=0 curve",
                file=sys.stderr,
            )
        per_panel = {n_seq: matched.get(n_seq, per_image) for n_seq in panel_sizes}
        if any(per_panel.values()):
            reference_curves.append((per_panel, label, color, linestyle))
    unknown_references = {
        (row["method"], row["evaluation_mode"])
        for row in plot_rows
        if int(row["n_seq"]) == 0
    } - {(method, mode) for method, mode, *_ in REFERENCE_VARIANTS}
    if unknown_references:
        raise RuntimeError(f"No plot style for n_seq=0 curves: {sorted(unknown_references)}")
    reference_labels = [label for _, label, _, _ in reference_curves]
    panel_count = len(panel_sizes)
    fig, axes = plt.subplots(
        1,
        panel_count,
        figsize=(3.5, 2.35),
        squeeze=False,
        sharey=True,
    )
    for axis, n_seq in zip(axes.flat, panel_sizes, strict=False):
        for method, mode, label, color in variants if n_seq > 0 else ():
            curve = sorted(
                (
                    row
                    for row in plot_rows
                    if int(row["n_seq"]) == n_seq
                    and row["method"] == method
                    and row["evaluation_mode"] == mode
                ),
                key=lambda row: float(row["threshold"]),
                reverse=True,
            )
            if not curve:
                continue  # an optional variant this CSV lacks
            points = [
                (100.0 * float(row["recall"]), 100.0 * float(row["precision"]))
                for row in curve
                if math.isfinite(float(row["precision"]))
            ]
            if not points or points[0] != (0.0, 100.0):
                points.insert(0, (0.0, 100.0))
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                color=color,
                linewidth=1.3,
                label=label,
            )
        for per_panel, label, color, linestyle in reference_curves:
            reference_curve = per_panel[n_seq]
            if not reference_curve:
                continue
            reference_points = [
                (100.0 * float(row["recall"]), 100.0 * float(row["precision"]))
                for row in reference_curve
                if math.isfinite(float(row["precision"]))
            ]
            if not reference_points or reference_points[0] != (0.0, 100.0):
                reference_points.insert(0, (0.0, 100.0))
            axis.plot(
                [point[0] for point in reference_points],
                [point[1] for point in reference_points],
                color=color,
                linestyle=linestyle,
                linewidth=1.4,
                label=label,
            )
        axis.set_title(
            rf"$n_{{\mathrm{{seq}}}} = {n_seq}$"
            if n_seq > 0
            else r"Per-image references ($n_{\mathrm{seq}} = 0$)"
        )
        axis.set_xlim(-1, 101)
        axis.set_ylim(-1, 101)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks(range(0, 101, 50))
        axis.set_yticks(range(0, 101, 25))
        axis.grid(True, color="#d1d5db", linewidth=0.45)
        axis.tick_params(direction="in", length=2.5, width=0.6)
        for spine in axis.spines.values():
            spine.set_linewidth(0.7)

    legend_items = {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            legend_items.setdefault(label, handle)
    first_row_labels = tuple(
        label
        for label in ("JIST", "MixVPR", "SALAD", "Ours", "AdaptSeq-V2")
        if label in legend_items
    )
    # Five entries only fit the 3.5 in figure with shorter handles.
    compact_first_row = len(first_row_labels) > 4
    # Two reference entries fit one row; with more, each method gets its own row.
    if len(reference_labels) <= 2:
        reference_rows = [reference_labels] if reference_labels else []
    else:
        reference_rows = [
            list(labels)
            for _, labels in itertools.groupby(reference_labels, key=lambda label: label.split()[0])
        ]
    legend_row_height = 0.050
    extra_rows = max(len(reference_rows) - 1, 0)
    if first_row_labels:
        fig.legend(
            [legend_items[label] for label in first_row_labels],
            first_row_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.080 + legend_row_height * extra_rows),
            ncol=len(first_row_labels),
            frameon=False,
            handlelength=1.4 if compact_first_row else 2.2,
            handletextpad=0.4 if compact_first_row else 0.5,
            columnspacing=0.5 if compact_first_row else 0.65,
            fontsize=8,
        )
    for row_index, row_labels in enumerate(reference_rows):
        fig.legend(
            [legend_items[label] for label in row_labels],
            row_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.030 + legend_row_height * (len(reference_rows) - 1 - row_index)),
            ncol=len(row_labels),
            frameon=False,
            handlelength=2.2,
            handletextpad=0.5,
            columnspacing=0.65,
            fontsize=8,
        )
    axes.flat[0].set_ylabel("Precision (%)", labelpad=2)
    fig.supxlabel("Recall (%)", fontsize=8, y=0.25)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.40, top=0.91, wspace=0.18)
    filename_stem = "pr_curves_verified" if args.verification else "pr_curves_verification_off"
    if args.plot_scope != "all":
        filename_stem += f"_{args.plot_scope}"
    png_path = output_dir / f"{filename_stem}.png"
    pdf_path = output_dir / f"{filename_stem}.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    if args.show:
        plt.show()
    plt.close(fig)
    return png_path, pdf_path


def main() -> int:
    args = parse_args()
    default_output = Path(
        "output/jist_mixvpr_pr_verified" if args.verification else "output/jist_mixvpr_pr"
    )
    output_dir = project_path(args.output_dir or default_output)
    output_dir.mkdir(parents=True, exist_ok=True)
    consolidated_path = output_dir / "pr_sweep_results.csv"
    if args.plot_only:
        with consolidated_path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
    else:
        executable = project_path(args.executable)
        if not executable.is_file():
            raise RuntimeError(f"Benchmark executable does not exist: {executable}")
        rows: list[dict[str, str]] = []
        workers = min(args.jobs, len(args.n_seq))
        print(
            f"Launching {len(args.n_seq)} "
            f"{'verified' if args.verification else 'verification-off'} PR sweeps with "
            f"{workers} concurrent processes",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(run_sweep, args, n_seq, output_dir): n_seq
                for n_seq in args.n_seq
            }
            for future in as_completed(futures):
                rows.extend(future.result())
        print(f"Verified identical GT extraction: {consolidate_gt(args, output_dir)}")
        validate(rows, args)
        if args.append and consolidated_path.is_file():
            with consolidated_path.open(newline="", encoding="utf-8") as source:
                existing_rows = list(csv.DictReader(source))
            # Replace only the curves this run produced, so externally merged
            # n_seq = 0 references (CaseVPR) survive a --n-seq 0 rerun.
            def curve_key(row: dict[str, str]) -> tuple[int, str, str]:
                return int(row["n_seq"]), row["method"], row["evaluation_mode"]

            replaced_curves = {curve_key(row) for row in rows}
            rows = [
                row for row in existing_rows if curve_key(row) not in replaced_curves
            ] + rows
        write_consolidated(rows, consolidated_path)
    validate(rows, args)
    png_path, pdf_path = plot(rows, args, output_dir)
    print(f"PR CSV:  {consolidated_path}")
    print(f"Plot PNG: {png_path}")
    print(f"Plot PDF: {pdf_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
