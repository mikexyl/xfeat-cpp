#!/usr/bin/env python3
"""Recall after SB-SLAM's 3D (PnP) loop verification, replayed on the benchmark's candidates.

The offline benchmark (jist_mixvpr_recall_example) can only check candidates in 2D. SB-SLAM's
lcd_dataset.rrd recordings hold every keyframe exactly as the loop-closure node receives it
(XFeat keypoints and descriptors, bearing vectors, stereo depths), so the SLAM's own check,
LighterGlue -> mono 5-point RANSAC -> EPnP RANSAC (>= 10 inliers), can be replayed on any
candidate: each candidate image is mapped to the nearest keyframe of its robot.

    # 1. pairs: the inter-robot candidates of the dumped sweeps (--pr-detections-csv), by stamp
    python3 python/eval_lcd_pnp_verification.py pairs --sweep output/comm_campus_t5 \\
        --n-seq 5 10 15 20 30 --output /data/campus_lcd/campus6/pairs.csv
    # 2. replay (examples/lcd_pnp_verification_example.cpp, frames from export_lcd_dataset_frames.py)
    pixi run ./build/examples/lcd_pnp_verification_example --frames-dir /data/campus_lcd/campus6 \\
        --pairs /data/campus_lcd/campus6/pairs.csv --output /data/campus_lcd/campus6/verified.csv \\
        --lighterglue-engine onnx_model/lg_320x224_dyn_min1_fp16.engine
    # 3. score and plot
    python3 python/eval_lcd_pnp_verification.py score --sweep output/comm_campus_t5 \\
        --dataset-root /data/campus --n-seq 5 10 15 20 30 \\
        --verified-csv /data/campus_lcd/campus6/verified.csv --output-dir output/lcd_pnp_verification

``score`` writes curves.csv (one row per method, n_seq and threshold, with recall and precision
unverified, after the 2D check on the keyframe features and after PnP, and the communication of
plot_recall_vs_communication.py), operating_points.csv (the SLAM thresholds) and pose_errors.csv
(the PnP loop transform against ground truth), and the figures. In the detection dumps
``first_*`` is the database (match) side and ``second_*`` the query.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_recall_vs_communication import PAYLOADS, curve, recall_window  # noqa: E402

POSITIVE_DISTANCE = 5.0
POSITIVE_YAW = math.radians(30.0)
# (label, method, mode, payload key, colour)
VARIANTS = (
    ("MixVPR", "MixVPR", "last-frame", "MixVPR", "#f47230"),
    ("JIST", "JIST", "last-frame", "JIST", "#b0359a"),
    ("Ours", "JIST", "frame-argmax", "Ours", "#257de0"),
    # DINOv2 SALAD on the last frame of each group, like MixVPR; scored when the sweep dumped its detections.
    ("SALAD", "SALAD", "last-frame", "SALAD", "#8a6d00"),
    # CaseNet with CaseVPR's own frame alignment (AdaptSeq-V2), under the same SLAM candidate rule;
    # scored when the sweep ran with --casevpr-backbone-engine/--casevpr-encoder-engine.
    ("CaseVPR", "CaseVPR", "adaptseq-v2", "CaseVPR-refined", "#00b894"),
)
# n_seq = 0: the per-keyframe (framewise) MixVPR reference, one query per keyframe.
REFERENCE = ("MixVPR (every keyframe)", "MixVPR", "every-frame", "MixVPR", "#191919")
STAGES = (("unverified", "Unverified", ":"), ("f2d", "2D check", "--"), ("pnp", "PnP (SLAM)", "-"))
OPERATING = {"JIST": 0.8, "MixVPR": 0.4}  # the SLAM's; CaseVPR's and SALAD's come from the command line
OPTIONAL = ("CaseVPR", "SALAD")  # skipped when the sweep has no detections of theirs
MIN_COUNT = 10  # rates in pnp_vs_sequence_length need at least this many candidates
# Guide lines in place of a grid, the same in every panel: recall levels and communication in
# recall_vs_communication_pnp, the SLAM's keyframes per sequence in pnp_vs_sequence_length.
GUIDE_RECALLS = (60.0, 80.0)
GUIDE_MB = (30.0, 300.0)
SLAM_N_SEQ = 13
GUIDE = dict(color="#c4c4c4", lw=0.8, zorder=0)


def stamp_ns(image: str) -> int:
    return int(Path(image).stem)


def read_detections(sweep: Path, n_seq: int):
    rows = []
    for row in csv.DictReader((sweep / f"detections_nseq_{n_seq}.csv").open()):
        if row["first_dataset"] == row["second_dataset"]:
            continue
        rows.append(row)
    return rows


def command_pairs(args) -> None:
    seen = {}
    scored = {(method, mode) for _, method, mode, _, _ in VARIANTS + (REFERENCE,)}
    for n_seq in args.n_seq:
        for row in read_detections(args.sweep, n_seq):
            if (row["method"], row["evaluation_mode"]) not in scored:
                continue  # only the variants that score reads
            key = (row["second_dataset"], stamp_ns(row["second_image"]), row["first_dataset"],
                   stamp_ns(row["first_image"]))
            seen.setdefault(key, len(seen))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        f.write("pair_id,query_robot,query_stamp_ns,match_robot,match_stamp_ns\n")
        for (qr, qs, mr, ms), pair_id in seen.items():
            f.write(f"{pair_id},{qr},{qs},{mr},{ms}\n")
    print(f"{len(seen)} unique inter-robot image pairs -> {args.output}")


class Poses:
    """Ground-truth poses <root>/<robot>.txt (t x y z qx qy qz qw), nearest in time."""

    def __init__(self, root: Path):
        self.root = root
        self.cache = {}

    def get(self, robot: str):
        if robot not in self.cache:
            data = np.loadtxt(self.root / f"{robot}.txt", comments="#")
            data = data[np.argsort(data[:, 0])]
            self.cache[robot] = data
        return self.cache[robot]

    def nearest(self, robot: str, t: float) -> np.ndarray:
        data = self.get(robot)
        i = int(np.searchsorted(data[:, 0], t))
        candidates = [j for j in (i - 1, i) if 0 <= j < len(data)]
        return data[min(candidates, key=lambda j: abs(data[j, 0] - t))]


def yaw(q) -> float:
    qx, qy, qz, qw = q
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def rotation(q) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_matrix(row: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotation(row[4:8])
    T[:3, 3] = row[1:4]
    return T


def load_verification(path: Path, pairs_path: Path | None = None) -> dict:
    """(query robot, query stamp, match robot, match stamp) of the pairs CSV -> replay row."""
    pairs_path = pairs_path or path.with_name("pairs.csv")
    if not pairs_path.exists():
        raise SystemExit(f"{path}: no pairs CSV {pairs_path} (give --pairs-csv)")
    by_id = {row["pair_id"]: row for row in csv.DictReader(path.open())}
    if len(by_id) != sum(1 for _ in csv.DictReader(pairs_path.open())):
        raise SystemExit(f"{path} and {pairs_path} hold different numbers of pairs: replayed from another pairs CSV?")
    out = {}
    for row in csv.DictReader(pairs_path.open()):
        out[(row["query_robot"], int(row["query_stamp_ns"]), row["match_robot"], int(row["match_stamp_ns"]))] = \
            by_id[row["pair_id"]]
    return out


def recorded_spans(frames_csv: Path | None, margin: float) -> dict | None:
    """Per robot, the [first, last] keyframe stamp of the recordings (export frames.csv), in seconds."""
    if frames_csv is None:
        return None
    spans = {}
    for row in csv.DictReader(frames_csv.open()):
        t = int(row["stamp_ns"]) * 1e-9
        low, high = spans.get(row["robot_name"], (math.inf, -math.inf))
        spans[row["robot_name"]] = (min(low, t), max(high, t))
    return {robot: (low - margin, high + margin) for robot, (low, high) in spans.items()}


def covered(spans: dict | None, robot: str, t: float) -> bool:
    if spans is None:
        return True
    span = spans.get(robot)
    return span is not None and span[0] <= t <= span[1]


def gt_loops(sweep: Path, n_seq: int, spans: dict | None = None):
    loops = defaultdict(list)
    for row in csv.DictReader((sweep / f"ground_truth_loops_nseq_{n_seq}.csv").open()):
        query, tq = row["query_dataset"], float(row["query_timestamp"])
        reference, tr = row["reference_dataset"], float(row["reference_timestamp"])
        if reference == query or not covered(spans, query, tq) or not covered(spans, reference, tr):
            continue
        loops[(query, tq)].append((reference, tr))
    return loops


def best_credit_scores(loops, detections, tau: float) -> np.ndarray:
    """For every GT loop, the highest score of a credited detection (-inf if none).

    detections: (match ds, query ds) -> sorted list of (query time, match time, score)."""
    scores = np.full(len(loops), -np.inf)
    for index, ((query, tq), references) in enumerate(loops.items()):
        best = -np.inf
        for reference, tr in references:
            candidates = detections.get((reference, query), [])
            i = bisect.bisect_left(candidates, (tq - tau, -math.inf, -math.inf))
            while i < len(candidates) and candidates[i][0] <= tq + tau:
                if abs(candidates[i][1] - tr) <= tau:
                    best = max(best, candidates[i][2])
                i += 1
        scores[index] = best
    return scores


def command_score(args) -> None:
    if args.casevpr_threshold is not None:
        OPERATING["CaseVPR"] = args.casevpr_threshold
    if args.salad_threshold is not None:
        OPERATING["SALAD"] = args.salad_threshold
    poses = Poses(args.dataset_root)
    replay = load_verification(args.verified_csv, args.pairs_csv)
    tau = args.recall_tolerance or recall_window(args.sweep, args.n_seq)
    spans = recorded_spans(args.frames_csv, 0.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve_rows, operating_rows, pose_rows = [], [], []
    for n_seq in args.n_seq:
        loops = gt_loops(args.sweep, n_seq, spans)
        detections = [r for r in read_detections(args.sweep, n_seq)
                      if covered(spans, r["second_dataset"], stamp_ns(r["second_image"]) * 1e-9)
                      and covered(spans, r["first_dataset"], stamp_ns(r["first_image"]) * 1e-9)]
        for label, method, mode, payload, _ in (VARIANTS if n_seq else (REFERENCE,)):
            rows = [r for r in detections if r["method"] == method and r["evaluation_mode"] == mode]
            if not rows and method in OPTIONAL:
                continue  # sweep run without CaseNet, or without SALAD in its detection dump
            if method not in OPERATING:
                raise SystemExit(f"{method} detections in {args.sweep}: give its threshold "
                                 f"(--{method.lower()}-threshold)")
            per_stage = {stage: defaultdict(list) for stage, _, _ in STAGES}
            scores, correct, accepted = [], [], {stage: [] for stage, _, _ in STAGES}
            missing = 0
            for row in rows:
                tq, tm = stamp_ns(row["second_image"]) * 1e-9, stamp_ns(row["first_image"]) * 1e-9
                pq, pm = poses.nearest(row["second_dataset"], tq), poses.nearest(row["first_dataset"], tm)
                distance = float(np.linalg.norm(pq[1:4] - pm[1:4]))
                yaw_error = abs(math.remainder(yaw(pq[4:8]) - yaw(pm[4:8]), 2 * math.pi))
                is_correct = distance <= POSITIVE_DISTANCE and yaw_error <= POSITIVE_YAW
                score = float(row["retrieval_score"])
                key = (row["second_dataset"], stamp_ns(row["second_image"]), row["first_dataset"],
                       stamp_ns(row["first_image"]))
                result = replay.get(key)
                if result is None or result["pnp_direction"] == "missing":
                    missing += 1
                    flags = {"unverified": True, "f2d": False, "pnp": False}
                else:
                    flags = {"unverified": True, "f2d": result["f_accepted"] == "1",
                             "pnp": result["verified"] == "1"}
                    if flags["pnp"] and score >= OPERATING[method] - 1e-9:
                        # PnP loop transform and ground truth at the keyframe stamps (errors after the loop).
                        q_gt = poses.nearest(row["second_dataset"], int(result["query_stamp_ns"]) * 1e-9)
                        m_gt = poses.nearest(row["first_dataset"], int(result["match_stamp_ns"]) * 1e-9)
                        est = np.eye(4)
                        est[:3, :] = np.array([float(result[f"T{r}{c}"]) for r in range(3) for c in range(4)]
                                              ).reshape(3, 4)
                        pose_rows.append({
                            "n_seq": n_seq, "variant": label, "correct": int(is_correct),
                            "query_robot": row["second_dataset"], "query_frame": result["query_frame"],
                            "match_robot": row["first_dataset"], "match_frame": result["match_frame"],
                            "pnp_inliers": result["pnp_inliers"], "gt_distance_m": round(distance, 3),
                            "_gt": np.linalg.inv(pose_matrix(q_gt)) @ pose_matrix(m_gt), "_est": est})
                scores.append(score)
                correct.append(is_correct)
                for stage, _, _ in STAGES:
                    accepted[stage].append(flags[stage])
                    if is_correct and flags[stage]:
                        per_stage[stage][(row["first_dataset"], row["second_dataset"])].append((tq, tm, score))
            scores = np.array(scores)
            correct = np.array(correct, dtype=bool)
            credit = {}
            for stage, _, _ in STAGES:
                for value in per_stage[stage].values():
                    value.sort()
                credit[stage] = best_credit_scores(loops, per_stage[stage], tau)
                accepted[stage] = np.array(accepted[stage], dtype=bool)
            points = curve(args.sweep, n_seq, method, mode, "inter", payload)
            for point in points:
                t = point["threshold"]
                above = scores >= t - 1e-9
                out = {"n_seq": n_seq, "variant": label, "threshold": t, "candidates": int(above.sum()),
                       "gt_loops": len(loops),
                       "benchmark_candidates": point["candidates"],
                       # Broadcast of every query, plus one VLC frame (and a JIST bundle for Ours) per
                       # candidate kept here (all of them without --frames-csv).
                       "total_mb": round(point["place_recognition_mb"] + int(above.sum()) * (
                           PAYLOADS[payload][1] + PAYLOADS[payload][2]) / 1e6, 3),
                       "benchmark_recall": round(point["unverified_recall"], 3),
                       "true_candidates": int((above & correct).sum()), "missing_keyframes": missing}
                for stage, _, _ in STAGES:
                    kept = above & accepted[stage]
                    out[f"{stage}_accepted"] = int(kept.sum())
                    out[f"{stage}_true"] = int((kept & correct).sum())
                    out[f"{stage}_precision"] = round(100.0 * (kept & correct).sum() / kept.sum(), 3) \
                        if kept.sum() else float("nan")
                    out[f"{stage}_recall"] = round(100.0 * float(np.mean(credit[stage] >= t - 1e-9)), 3)
                out["pnp_true_yield"] = round(100.0 * out["pnp_true"] / out["true_candidates"], 3) \
                    if out["true_candidates"] else float("nan")
                out["f2d_true_yield"] = round(100.0 * out["f2d_true"] / out["true_candidates"], 3) \
                    if out["true_candidates"] else float("nan")
                curve_rows.append(out)
                if abs(t - OPERATING[method]) < 1e-6:
                    operating_rows.append(out)
    align_pose_errors(pose_rows)
    write_csv(args.output_dir / "curves.csv", curve_rows)
    write_csv(args.output_dir / "operating_points.csv", operating_rows)
    write_csv(args.output_dir / "pose_errors.csv", pose_rows)
    print_operating(operating_rows, tau)
    print_pose_errors(pose_rows)
    plot(args, curve_rows, operating_rows, tau)


def fit_body_rotation(rows: list[dict]) -> np.ndarray:
    """Fit the rotation from ground truth to the SLAM's body frame.

    SB-SLAM's loop transforms are between its VIO body frames (the IMU/camera frame: x right, y down,
    z forward), the ground truth between base frames (x forward, z up). The rotation between the two
    is fitted once (Kabsch) on the translations of the PnP loops whose ground-truth distance is at
    most 5 m, and the ground truth is expressed in the body frame with it (lever arms are ignored)."""
    near = [r for r in rows if np.linalg.norm(r["_gt"][:3, 3]) <= POSITIVE_DISTANCE]
    if not near:
        raise ValueError("No nearby verified loops for body-frame alignment")
    G = np.array([r["_gt"][:3, 3] for r in near])
    E = np.array([r["_est"][:3, 3] for r in near])
    U, _, Vt = np.linalg.svd(G.T @ E)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T  # est ~= R @ gt
    print("Body-from-ground-truth rotation fitted on", len(near), "loops:", np.round(R, 3).tolist())
    return R


def align_pose_errors(rows: list[dict]) -> None:
    """Loop-transform errors against ground truth, in the SLAM's body frame."""
    if not rows:
        return
    B = np.eye(4)
    B[:3, :3] = fit_body_rotation(rows)
    for r in rows:
        gt = B @ r.pop("_gt") @ B.T
        error = np.linalg.inv(gt) @ r.pop("_est")
        r["translation_error_m"] = round(float(np.linalg.norm(error[:3, 3])), 3)
        r["rotation_error_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(error[:3, :3]) - 1) / 2)))), 3)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def operating_label() -> str:
    label = "JIST/Ours 0.8, MixVPR 0.4"
    return label + "".join(f", {m} {OPERATING[m]:.2f}" for m in ("SALAD", "CaseVPR") if m in OPERATING)


def print_operating(rows, tau) -> None:
    print(f"Operating points ({operating_label()}), recall +/-{tau:g} s:")
    print("n_seq variant  MB     cand  true | recall: none   2D    PnP | prec: none   2D    PnP | "
          "true kept: 2D   PnP")
    for r in rows:
        print(f"{r['n_seq']:>5} {r['variant']:7} {r['total_mb']:6.1f} {r['candidates']:5} {r['true_candidates']:5} |"
              f" {r['unverified_recall']:11.1f} {r['f2d_recall']:5.1f} {r['pnp_recall']:5.1f} |"
              f" {r['unverified_precision']:9.1f} {r['f2d_precision']:5.1f} {r['pnp_precision']:5.1f} |"
              f" {r['f2d_true_yield']:9.1f} {r['pnp_true_yield']:5.1f}")


def print_pose_errors(rows) -> None:
    if not rows:
        return
    print("PnP-verified loops at the operating points, error against ground truth (median, p90):")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["n_seq"], r["variant"], r["correct"])].append(r)
    for (n_seq, variant, ok), items in sorted(groups.items()):
        t = np.array([i["translation_error_m"] for i in items])
        a = np.array([i["rotation_error_deg"] for i in items])
        print(f"  n_seq {n_seq:>2} {variant:7} {'true' if ok else 'false'} loops {len(items):4}: "
              f"t {np.median(t):5.2f}/{np.percentile(t, 90):5.2f} m, r {np.median(a):5.2f}/"
              f"{np.percentile(a, 90):5.2f} deg")


def plot(args, curve_rows, operating_rows, tau) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    variants = [v for v in VARIANTS if any(r["variant"] == v[0] for r in curve_rows)]
    colours = {label: colour for label, _, _, _, colour in (*VARIANTS, REFERENCE)}
    n_values = sorted(n for n in args.n_seq if n > 0)
    reference_curve = sorted((r for r in curve_rows if r["n_seq"] == 0), key=lambda r: r["total_mb"])
    reference_op = next((r for r in operating_rows if r["n_seq"] == 0), None)
    stages = [st for st in STAGES if st[0] != "f2d" or args.plot_2d]
    method_labels = [label for label, *_ in variants] + ([REFERENCE[0]] if reference_curve else [])

    def grid(count, columns, width, panel_width, panel_height, legend_rows, **kwargs):
        # Without a page width, one panel_width-wide panel per column; with one, the columns share it.
        rows = math.ceil(count / columns)
        legend_height = 0.2 * legend_rows + 0.1
        size = (width or panel_width * columns, panel_height * rows + legend_height)
        fig, axes = plt.subplots(rows, columns, figsize=size, squeeze=False, **kwargs)
        for axis in axes.ravel()[count:]:
            axis.set_visible(False)
        return fig, axes.ravel(), legend_height / size[1]

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(args.output_dir / f"{name}.{ext}", dpi=200)
        plt.close(fig)

    def legend(fig, methods, styles, ncol, y):
        # (handle, label) pairs. Legends fill column by column, so on two rows interleave the entries to put
        # the methods on the first row and the line styles on the second.
        entries = methods + styles
        if len(entries) > ncol:
            entries = [e for i, m in enumerate(methods) for e in [m] + styles[i:i + 1]] + styles[len(methods):]
        fig.legend(*zip(*entries), loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y))

    def communication_figure(suffix, width):
        # Recall against communication, one panel per n_seq; on a page, one row of up to four panels, else three
        # columns.
        columns = (len(n_values) if len(n_values) <= 4 else 3) if width else len(n_values)
        show_reference = bool(reference_curve) and not args.no_reference_in_communication
        labels = [label for label, *_ in variants] + ([REFERENCE[0]] if show_reference else [])
        count = len(labels) + len(stages) + 1
        ncol = len(labels) if width else count
        fig, axes, bottom = grid(len(n_values), columns, width, 3.2, 2.0 if width else 3.1,
                                 math.ceil(count / ncol), sharex=True, sharey=True)
        for index, (axis, n_seq) in enumerate(zip(axes, n_values)):
            series = [(label, sorted((r for r in curve_rows if r["n_seq"] == n_seq and r["variant"] == label),
                                     key=lambda r: r["total_mb"]),
                       next((r for r in operating_rows if r["n_seq"] == n_seq and r["variant"] == label), None))
                      for label, *_ in variants]
            if show_reference:
                series.append((REFERENCE[0], reference_curve, reference_op))
            for label, pts, op in series:
                for stage, _, style in stages:
                    axis.plot([p["total_mb"] for p in pts], [p[f"{stage}_recall"] for p in pts], style,
                              color=colours[label], lw=1.5 if stage == "pnp" else 1.0)
                if op:
                    axis.plot(op["total_mb"], op["pnp_recall"], "o", color=colours[label], ms=5)
                    axis.plot(op["total_mb"], op["unverified_recall"], "o", mfc="none", color=colours[label], ms=5)
            axis.set_xscale("log")
            # 1-3 ticks in every panel, so the communication guides fall on labelled ticks; thousands of MB
            # written as 1k, 3k.
            axis.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 3)))
            axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"))
            axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            # Two-line titles on narrow panels.
            narrow = bool(width) and width / columns < 2.5
            axis.set_title(f"{n_seq} keyframes{chr(10) if narrow else ' '}per sequence")
            if index + columns >= len(n_values):
                axis.set_xlabel("Communication (MB)")
            if index % columns == 0:
                axis.set_ylabel(f"Recall, $\\pm${tau:g} s (%)")
            for level in GUIDE_RECALLS:
                axis.axhline(level, **GUIDE)
            for mb in GUIDE_MB:
                axis.axvline(mb, **GUIDE)
        if args.recall_min > 0:
            axes[0].set_ylim(args.recall_min, 101)
        # One communication range for every panel, so the guides and ticks line up; tick labels kept on all.
        for axis in axes[:len(n_values)]:
            axis.tick_params(labelbottom=True)
        legend(fig, [(plt.Line2D([], [], color=colours[label], lw=1.5), label) for label in labels],
               [(plt.Line2D([], [], color="0.3", ls=style), name) for _, name, style in stages]
               + [(plt.Line2D([], [], color="0.3", marker="o", ls=""), "Operating threshold")], ncol, 0.0)
        fig.tight_layout(rect=(0, bottom, 1, 1))
        save(fig, f"recall_vs_communication_pnp{suffix}")

    # Operating points against n_seq.
    panels = (("pnp_true_yield", "f2d_true_yield", "True-loop candidates\nkept by PnP (%)"),
              ("pnp_precision", "unverified_precision", "Precision (%)"),
              ("pnp_recall", "unverified_recall", f"Recall, $\\pm${tau:g} s (%)"),
              ("total_mb", None, "Communication (MB)"))

    def length_figure(suffix, width):
        columns = 2 if width else len(panels)
        styles = [(name, style) for _, name, style in stages]
        count = len(method_labels) + len(styles)
        ncol = len(method_labels) if width else count
        legend_rows = math.ceil(count / ncol)
        fig, axes, bottom = grid(len(panels), columns, width, 3.3, 2.1 if width else 3.0, legend_rows + 1)
        for index, (axis, (key, secondary, ylabel)) in enumerate(zip(axes, panels)):
            for label, *_ in variants:
                ops = sorted((r for r in operating_rows if r["variant"] == label), key=lambda r: r["n_seq"])
                x = [r["n_seq"] for r in ops]

                def values(name):
                    # Rates resting on fewer than MIN_COUNT candidates are left out (NaN).
                    count = {"pnp_true_yield": "true_candidates", "f2d_true_yield": "true_candidates",
                             "pnp_precision": "pnp_accepted", "unverified_precision": "candidates"}.get(name)
                    return [r[name] if count is None or r[count] >= MIN_COUNT else float("nan") for r in ops]

                axis.plot(x, values(key), "o-", color=colours[label], ms=4 if width else 6)
                if secondary and (secondary != "f2d_true_yield" or args.plot_2d):
                    axis.plot(x, values(secondary), "o--" if secondary.startswith("f2d") else "o:",
                              color=colours[label], alpha=0.6, ms=4 if width else 6)
            if reference_op:
                axis.axhline(reference_op[key], color=colours[REFERENCE[0]], lw=1.2)
                if secondary and (secondary != "f2d_true_yield" or args.plot_2d):
                    axis.axhline(reference_op[secondary], color=colours[REFERENCE[0]], lw=1.0, ls=":", alpha=0.6)
            axis.set_ylabel(ylabel)
            if index + columns >= len(panels):
                axis.set_xlabel("Keyframes per sequence ($n_{seq}$)")
            axis.set_xticks(n_values)
            # Leave a tick unlabelled when it is not a multiple of 5 and sits within 3 of another (13 by 15).
            axis.set_xticklabels([str(n) if n % 5 == 0 or all(abs(m - n) > 3 for m in n_values if m != n) else ""
                                  for n in n_values])
            if SLAM_N_SEQ in n_values:
                axis.axvline(SLAM_N_SEQ, **GUIDE)
            if key == "total_mb":
                axis.set_yscale("log")
                axis.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        methods = [(plt.Line2D([], [], color=colours[label], marker="o", ms=4, lw=1.5), label)
                   for label, *_ in variants]
        if reference_curve:
            methods.append((plt.Line2D([], [], color=colours[REFERENCE[0]], lw=1.2), REFERENCE[0]))
        legend(fig, methods, [(plt.Line2D([], [], color="0.3", ls=style), name) for name, style in styles], ncol,
               0.22 / fig.get_figheight())
        fig.text(0.5, 0.01, f"Thresholds: {operating_label()}; rates on fewer than {MIN_COUNT} candidates omitted",
                 ha="center", fontsize="small")
        fig.tight_layout(rect=(0, bottom, 1, 1))
        save(fig, f"pnp_vs_sequence_length{suffix}")

    page = {"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7}
    for suffix, width, rc in (("", 0.0, {"legend.fontsize": 8}), ("_page", args.page_width, page)):
        if suffix and not width:
            continue
        with plt.rc_context(rc):
            communication_figure(suffix, width)
            length_figure(suffix, width)


def command_online_pairs(args) -> None:
    """Pairs of the verifications the online loop-closure nodes ran (lcd_geometric_verification_timing.csv)."""
    names = dict(enumerate(args.robot_names))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        out.write("pair_id,query_robot,query_frame,match_robot,match_frame,online_lg,online_mono,online_stereo,"
                  "online_mono_success,online_verified,online_outcome\n")
        count = 0
        for log_dir in args.logs:
            path = log_dir / "lcd_geometric_verification_timing.csv"
            robot_dir = log_dir.parent if log_dir.name == "distributed" else log_dir
            for row in csv.DictReader(path.open()):
                out.write(f"{robot_dir.name}-{row['attempt']},{names[int(row['query_robot'])]},"
                          f"{row['query_pose']},{names[int(row['match_robot'])]},{row['match_pose']},"
                          f"{row['lightglue_matches']},{row['mono_inliers']},{row['stereo_inliers']},"
                          f"{row['mono_success']},{row['verified']},{row['outcome']}\n")
                count += 1
    print(f"{count} online verifications -> {args.output}")


def command_online_compare(args) -> None:
    online = {row["pair_id"]: row for row in csv.DictReader(args.pairs.open())}
    replay = {row["pair_id"]: row for row in csv.DictReader(args.replay.open())}
    rows = [(online[k], replay[k]) for k in online if k in replay and replay[k]["pnp_direction"] != "missing"]
    missing = len(online) - len(rows)
    lg = np.array([[int(o["online_lg"]), int(r["lg_matches"])] for o, r in rows])
    both = [(o, r) for o, r in rows if o["online_mono_success"] == "1" and r["mono_success"] == "1"]
    mono = np.array([[int(o["online_mono"]), int(r["mono_inliers"])] for o, r in both])
    # Online stereo_inliers is the PnP inlier count only for verified loops (a rejected pair keeps
    # the mono inlier count there), so compare inliers on pairs both verified.
    stereo = np.array([[int(o["online_stereo"]), int(r["pnp_inliers"])] for o, r in rows
                       if o["online_verified"] == "1" and r["verified"] == "1"])
    v_online = np.array([o["online_verified"] == "1" for o, _ in rows])
    v_replay = np.array([r["verified"] == "1" for _, r in rows])
    print(f"{len(rows)} online verifications replayed ({missing} without a recorded keyframe)")
    print(f"  LighterGlue matches identical: {np.mean(lg[:, 0] == lg[:, 1]) * 100:.1f}%, "
          f"median |diff| {np.median(np.abs(lg[:, 0] - lg[:, 1])):.0f}")
    if len(mono):
        print(f"  mono inliers (both succeeded, {len(mono)}): median online {np.median(mono[:, 0]):.0f}, "
              f"replay {np.median(mono[:, 1]):.0f}, median |diff| {np.median(np.abs(mono[:, 0] - mono[:, 1])):.0f}")
    if len(stereo):
        print(f"  PnP inliers (both verified, {len(stereo)}): median online {np.median(stereo[:, 0]):.0f}, replay "
              f"{np.median(stereo[:, 1]):.0f}, median |diff| {np.median(np.abs(stereo[:, 0] - stereo[:, 1])):.0f}")
    print(f"  verified online {v_online.sum()}, replay {v_replay.sum()}, both {np.sum(v_online & v_replay)}, "
          f"decision agreement {np.mean(v_online == v_replay) * 100:.1f}%")
    flips = [(o, r) for o, r in rows if (o["online_verified"] == "1") != (r["verified"] == "1")]
    if flips:
        online_inliers = [int(o["online_stereo"]) for o, r in flips if o["online_verified"] == "1"]
        replay_inliers = [int(r["pnp_inliers"]) for o, r in flips if r["verified"] == "1"]
        print(f"  disagreements: {len(flips)}; PnP inliers of the accepted side: online-only "
              f"{sorted(online_inliers)}, replay-only {sorted(replay_inliers)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    pairs = sub.add_parser("pairs", help="write the replay pairs CSV")
    pairs.add_argument("--sweep", type=Path, required=True)
    pairs.add_argument("--n-seq", type=int, nargs="+", required=True)
    pairs.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score", help="score the replayed verification")
    score.add_argument("--sweep", type=Path, required=True)
    score.add_argument("--dataset-root", type=Path, required=True)
    score.add_argument("--n-seq", type=int, nargs="+", required=True)
    score.add_argument("--verified-csv", type=Path, required=True,
                       help="lcd_pnp_verification_example output")
    score.add_argument("--pairs-csv", type=Path,
                       help="The pairs CSV the replay ran on (default: pairs.csv next to --verified-csv)")
    score.add_argument("--recall-tolerance", type=float, default=0.0, help="0: the sweep's own window")
    score.add_argument("--frames-csv", type=Path,
                       help="export_lcd_dataset_frames.py's frames.csv: keep only GT loops and candidates "
                       "whose images lie within the recorded keyframe span of their robots")
    score.add_argument("--recall-min", type=float, default=0.0)
    score.add_argument("--casevpr-threshold", type=float,
                       help="CaseVPR's operating threshold (on its sweep grid); no SLAM run fixes one")
    score.add_argument("--salad-threshold", type=float,
                       help="SALAD's operating threshold (on its sweep grid); no SLAM run fixes one")
    score.add_argument("--plot-2d", action="store_true", help="also draw the 2D check on the keyframe features")
    score.add_argument("--no-reference-in-communication", action="store_true",
                       help="leave the per-keyframe MixVPR reference out of recall_vs_communication_pnp*")
    score.add_argument("--page-width", type=float, default=0.0,
                       help="also write *_page figures laid out for this text width (inches)")
    score.add_argument("--output-dir", type=Path, default=Path("output/lcd_pnp_verification"))
    online_pairs = sub.add_parser("online-pairs", help="pairs of the online verifications, for validation")
    online_pairs.add_argument("--logs", type=Path, nargs="+", required=True,
                              help="<robot>/distributed directories of the SLAM run")
    online_pairs.add_argument("--robot-names", nargs="+", required=True,
                              help="exported robot names in SB-SLAM robot-id order")
    online_pairs.add_argument("--output", type=Path, required=True)
    online_compare = sub.add_parser("online-compare", help="replayed against online verification")
    online_compare.add_argument("--pairs", type=Path, required=True)
    online_compare.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    {"pairs": command_pairs, "score": command_score, "online-pairs": command_online_pairs,
     "online-compare": command_online_compare}[args.command](args)


if __name__ == "__main__":
    main()
