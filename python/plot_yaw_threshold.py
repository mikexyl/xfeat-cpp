#!/usr/bin/env python3
"""The two 30 deg thresholds of the loop-closure evaluation: the heading cutoff and the inlier rotation error.

Reads an all-keyframe benchmark sweep (jist_mixvpr_recall_example with --pr-detections-csv and
--gt-loops-csv) and its PnP replay (lcd_pnp_verification_example), as eval_lcd_pnp_verification.py
does, and draws three panels against the heading (yaw) difference of the two keyframes:

(a) PnP and 2D-check pass rates of every replayed candidate pair that is truly within 5 m, and the
    horizontal field of view two co-located cameras share at that heading difference;
(b) recall after PnP on the ground-truth loops whose smallest heading difference lies in each bin,
    at the operating thresholds;
(c) recall after PnP with the cutoff T in place of 30 deg, for loops and detections alike.

A fourth figure (rotation_inlier_threshold.png/.pdf/.csv) varies the other threshold: the rotation
error, against ground truth, below which a PnP-verified loop counts as an inlier. A loop is an
inlier, as in the paper's SLAM evaluation, when its translation error is below 2 m or 10 % of the
ground-truth translation and its rotation error below the threshold; recall then credits a
ground-truth loop (at the 30 deg heading cutoff) with any inlier within the recall tolerance. The
loop-transform errors come from the replay's PnP transforms, with the body-from-ground-truth
rotation fitted as in eval_lcd_pnp_verification.py.

Ground-truth loops are regenerated from the poses as extractGroundTruthLoops does (1 s samples,
5 m, inter-robot) with any heading difference; the script checks that at the sweep's 30 deg they
are the benchmark's own. The recall rule is the scorer's: a detection within 5 m and the cutoff
credits a loop when both its stamps lie within the recall tolerance of the loop's. In (b), a bin
up to 30 deg is scored at 30 deg, a bin beyond at its upper edge.
"""
import argparse
import csv
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

import eval_lcd_pnp_verification as ev

DISTANCE = 5.0
CUTOFF = 30.0
OPERATING = {"JIST": 0.8, "MixVPR": 0.4}
# (label, method, mode, n_seq or None for --n-seq, colour, line style)
SERIES = (
    ("Ours", "JIST", "frame-argmax", None, "#257de0", "-"),
    ("MixVPR", "MixVPR", "last-frame", None, "#f47230", "-"),
    ("CaseVPR", "CaseVPR", "adaptseq-v2", None, "#00b894", "-"),
    ("MixVPR, every keyframe", "MixVPR", "every-frame", 0, "#191919", "--"),
)
PAIR_EDGES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 60, 90, 180]
LOOP_EDGES = [0, 10, 20, 30, 45, 60, 90, 180]
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def heading_difference(a: float, b: float) -> float:
    return math.degrees(abs(math.remainder(a - b, 2 * math.pi)))


def sampled_trajectory(path: Path, period: float):
    """Pose file -> (t, xyz, yaw) at the benchmark's GT samples (sampleTrajectory)."""
    data = np.loadtxt(path, comments="#")
    data = data[np.argsort(data[:, 0], kind="stable")]
    t = data[:, 0]
    qx, qy, qz, qw = data[:, 4], data[:, 5], data[:, 6], data[:, 7]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    picks, ts = [], t[0]
    while ts <= t[-1]:
        i = int(np.searchsorted(t, ts))
        best = i if i < len(t) else None
        if i > 0 and (best is None or abs(t[i - 1] - ts) < abs(t[best] - ts)):
            best = i - 1
        picks.append(best)
        ts += period
    if t[-1] - t[picks[-1]] > 0.5 * period:
        picks.append(len(t) - 1)
    idx = np.array(picks)
    return t[idx], data[idx, 1:4], yaw[idx]


def ground_truth(args) -> dict:
    """(query robot, query time) -> [(reference robot, reference time, heading difference deg)]."""
    trajectories = {r: sampled_trajectory(args.dataset_root / f"{r}.txt", args.gt_sample_period)
                    for r in args.datasets}
    loops = defaultdict(list)
    for qi, query in enumerate(args.datasets):
        tq, pq, yq = trajectories[query]
        for reference in args.datasets[:qi]:
            tr, pr, yr = trajectories[reference]
            close = np.linalg.norm(pq[:, None, :] - pr[None, :, :], axis=2) <= DISTANCE
            for i, j in zip(*np.nonzero(close)):
                loops[(query, float(tq[i]))].append(
                    (reference, float(tr[j]), heading_difference(yq[i], yr[j])))
    # The benchmark's GT at the sweep's cutoff must come out unchanged.
    bench = defaultdict(set)
    for row in csv.DictReader((args.sweep / f"ground_truth_loops_nseq_{args.n_seq}.csv").open()):
        if row["reference_dataset"] != row["query_dataset"]:
            bench[(row["query_dataset"], round(float(row["query_timestamp"]), 3))].add(
                (row["reference_dataset"], round(float(row["reference_timestamp"]), 3)))
    mine = {}
    for (query, tq), refs in loops.items():
        kept = {(r, round(tr, 3)) for r, tr, y in refs if y <= CUTOFF + 1e-9}
        if kept:
            mine[(query, round(tq, 3))] = kept
    if mine != dict(bench):
        raise SystemExit(f"regenerated GT ({len(mine)} loops) differs from {args.sweep}'s ({len(bench)}): "
                         "check --datasets order, --dataset-root and --gt-sample-period")
    print(f"ground truth: {len(bench)} inter-robot loops at {CUTOFF:g} deg reproduced, "
          f"{len(loops)} at any heading")
    return loops


def detections(args, poses, replay):
    """label -> [(first robot, second robot, t second, t first, distance, heading deg, PnP verified)],
    and label -> {detection index: (translation error m, rotation error deg, GT translation m)} of the
    PnP-verified ones."""
    out, transforms = {}, []
    for label, method, mode, n_seq, _, _ in SERIES:
        n_seq = args.n_seq if n_seq is None else n_seq
        rows = []
        for row in ev.read_detections(args.sweep, n_seq):
            if row["method"] != method or row["evaluation_mode"] != mode \
                    or float(row["retrieval_score"]) < OPERATING[method] - 1e-9:
                continue
            tq, tm = ev.stamp_ns(row["second_image"]) * 1e-9, ev.stamp_ns(row["first_image"]) * 1e-9
            pq, pm = poses.nearest(row["second_dataset"], tq), poses.nearest(row["first_dataset"], tm)
            result = replay.get((row["second_dataset"], ev.stamp_ns(row["second_image"]),
                                 row["first_dataset"], ev.stamp_ns(row["first_image"])))
            verified = result is not None and result["pnp_direction"] != "missing" and result["verified"] == "1"
            if verified:
                # PnP loop transform and ground truth at the keyframe stamps, as the scorer takes them.
                q_gt = poses.nearest(row["second_dataset"], int(result["query_stamp_ns"]) * 1e-9)
                m_gt = poses.nearest(row["first_dataset"], int(result["match_stamp_ns"]) * 1e-9)
                est = np.eye(4)
                est[:3, :] = np.array([float(result[f"T{r}{c}"]) for r in range(3) for c in range(4)]).reshape(3, 4)
                gt = np.linalg.inv(ev.pose_matrix(q_gt)) @ ev.pose_matrix(m_gt)
                transforms.append({"label": label, "index": len(rows), "gt_translation_m": float(
                    np.linalg.norm(gt[:3, 3])), "_gt": gt, "_est": est})
            rows.append((row["first_dataset"], row["second_dataset"], tq, tm,
                         float(np.linalg.norm(pq[1:4] - pm[1:4])),
                         heading_difference(ev.yaw(pq[4:8]), ev.yaw(pm[4:8])), verified))
        if not rows:
            raise SystemExit(f"no {method},{mode} detections at n_seq {n_seq} in {args.sweep}")
        out[label] = rows
    ev.align_pose_errors(transforms)
    errors = defaultdict(dict)
    for t in transforms:
        errors[t["label"]][t["index"]] = (t["translation_error_m"], t["rotation_error_deg"], t["gt_translation_m"])
    return out, errors


def inlier_recall(rows, errors, loops, keys, rotation_threshold, tolerance) -> float:
    """Percentage of the loops `keys` (at the heading cutoff) credited by a PnP-verified inlier."""
    index = defaultdict(list)
    for i, (first, second, tq, tm, _, _, verified) in enumerate(rows):
        if not verified:
            continue
        t_error, r_error, t_gt = errors[i]
        if (t_error < 2.0 or t_error < 0.1 * t_gt) and r_error <= rotation_threshold + 1e-9:
            index[(first, second)].append((tq, tm, 1.0))
    for value in index.values():
        value.sort()
    subset = {k: [(r, tr) for r, tr, y in loops[k] if y <= CUTOFF + 1e-9] for k in keys}
    return 100.0 * float(np.mean(ev.best_credit_scores(subset, index, tolerance) > -np.inf))


def recall(rows, loops, keys, cutoff, tolerance) -> float:
    """Percentage of the loops `keys` credited by a PnP-verified detection within 5 m and `cutoff`."""
    index = defaultdict(list)
    for first, second, tq, tm, distance, heading, verified in rows:
        if verified and distance <= DISTANCE and heading <= cutoff + 1e-9:
            index[(first, second)].append((tq, tm, 1.0))
    for value in index.values():
        value.sort()
    subset = {k: [(r, tr) for r, tr, y in loops[k] if y <= cutoff + 1e-9] for k in keys}
    return 100.0 * float(np.mean(ev.best_credit_scores(subset, index, tolerance) > -np.inf)) if keys else math.nan


def pair_pass_rates(args, poses):
    """Per PAIR_EDGES bin: (pairs, 2D-check rate, PnP rate) of the replayed pairs within 5 m."""
    results = {row["pair_id"]: row for row in csv.DictReader(args.verified_csv.open())}
    counts = np.zeros((len(PAIR_EDGES) - 1, 3))
    verified = []
    for pair in csv.DictReader(args.pairs_csv.open()):
        result = results[pair["pair_id"]]
        if result["pnp_direction"] == "missing":
            continue
        pq = poses.nearest(pair["query_robot"], int(result["query_stamp_ns"]) * 1e-9)
        pm = poses.nearest(pair["match_robot"], int(result["match_stamp_ns"]) * 1e-9)
        if np.linalg.norm(pq[1:4] - pm[1:4]) > DISTANCE:
            continue
        heading = heading_difference(ev.yaw(pq[4:8]), ev.yaw(pm[4:8]))
        b = min(int(np.searchsorted(PAIR_EDGES, heading, side="left")) - 1, len(PAIR_EDGES) - 2)
        b = max(b, 0)
        counts[b] += (1, result["f_accepted"] == "1", result["verified"] == "1")
        if result["verified"] == "1":
            verified.append(heading)
    return counts, np.array(verified)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True, help="in the benchmark's --datasets order")
    parser.add_argument("--verified-csv", type=Path, required=True)
    parser.add_argument("--pairs-csv", type=Path, required=True)
    parser.add_argument("--n-seq", type=int, default=13, help="keyframes per sequence for Ours, MixVPR, CaseVPR")
    parser.add_argument("--casevpr-threshold", type=float, required=True)
    parser.add_argument("--recall-tolerance", type=float, default=5.0)
    parser.add_argument("--gt-sample-period", type=float, default=1.0)
    parser.add_argument("--image-width", type=float, default=640.0)
    parser.add_argument("--focal-length", type=float, default=377.229, help="pixels (Campus D455 left camera)")
    parser.add_argument("--output-dir", type=Path, default=Path("output/lcd_pnp_verification_all_keyframes"))
    args = parser.parse_args()
    OPERATING["CaseVPR"] = args.casevpr_threshold
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loops = ground_truth(args)
    poses = ev.Poses(args.dataset_root)
    replay = ev.load_verification(args.verified_csv, args.pairs_csv)
    rows, errors = detections(args, poses, replay)
    smallest = {k: min(y for _, _, y in refs) for k, refs in loops.items()}

    counts, verified = pair_pass_rates(args, poses)
    loop_bins = list(zip(LOOP_EDGES[:-1], LOOP_EDGES[1:]))
    bin_keys = [[k for k, y in smallest.items() if lo < y <= hi or (lo == 0 and y == 0)] for lo, hi in loop_bins]
    by_bin = {label: [recall(rows[label], loops, keys, max(CUTOFF, hi), args.recall_tolerance)
                      for keys, (lo, hi) in zip(bin_keys, loop_bins)] for label in rows}
    cutoffs = np.arange(5, 181, 5)
    by_cutoff = {label: [recall(rows[label], loops, [k for k, y in smallest.items() if y <= t + 1e-9], t,
                                args.recall_tolerance) for t in cutoffs] for label in rows}

    with (args.output_dir / "yaw_threshold.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "series", "low_deg", "high_deg", "count", "value_percent", "value2_percent"])
        for b, (lo, hi) in enumerate(zip(PAIR_EDGES[:-1], PAIR_EDGES[1:])):
            n, f2d, pnp = counts[b]
            writer.writerow(["a", "pairs within 5 m: PnP, 2D check", lo, hi, int(n),
                             round(100 * pnp / n, 2) if n else "", round(100 * f2d / n, 2) if n else ""])
        for label in rows:
            for (lo, hi), keys, value in zip(loop_bins, bin_keys, by_bin[label]):
                writer.writerow(["b", label, lo, hi, len(keys), round(value, 2), ""])
            for t, value in zip(cutoffs, by_cutoff[label]):
                writer.writerow(["c", label, 0, int(t),
                                 sum(1 for y in smallest.values() if y <= t + 1e-9), round(value, 2), ""])

    hfov = math.degrees(2 * math.atan(args.image_width / 2 / args.focal_length))
    p99 = float(np.percentile(verified, 99))
    print(f"HFOV {hfov:.1f} deg; PnP-verified pairs within 5 m: {len(verified)}, 99 % within {p99:.1f} deg, "
          f"{100 * np.mean(verified > CUTOFF):.1f} % beyond {CUTOFF:g}")
    for b, (lo, hi) in enumerate(zip(PAIR_EDGES[:-1], PAIR_EDGES[1:])):
        n, f2d, pnp = counts[b]
        print(f"  pairs {lo:>3}-{hi:<3} deg: {int(n):6}, 2D {100 * f2d / n:5.1f} %, PnP {100 * pnp / n:5.1f} %")
    print("loops per bin: " + ", ".join(f"{lo}-{hi}: {len(k)}" for (lo, hi), k in zip(loop_bins, bin_keys)))
    for label in rows:
        at = {int(t): v for t, v in zip(cutoffs, by_cutoff[label])}
        print(f"  {label:24} bins " + " ".join(f"{v:5.1f}" for v in by_bin[label])
              + f" | cutoff 10/30/180: {at[10]:.1f} / {at[30]:.1f} / {at[180]:.1f}")

    plot(args, counts, verified, hfov, p99, loop_bins, bin_keys, by_bin, cutoffs, by_cutoff)

    # The inlier rotation-error threshold.
    keys30 = [k for k, y in smallest.items() if y <= CUTOFF + 1e-9]
    thetas = np.unique(np.concatenate([np.geomspace(0.5, 180, 61), [1, 2, 5, 10, CUTOFF]]))
    by_theta = {label: [inlier_recall(rows[label], errors[label], loops, keys30, t, args.recall_tolerance)
                        for t in thetas] for label in rows}
    with (args.output_dir / "rotation_inlier_threshold.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "rotation_threshold_deg", "recall_percent"])
        for label in rows:
            writer.writerows([label, round(float(t), 3), round(v, 2)] for t, v in zip(thetas, by_theta[label]))
    first = SERIES[0][0]
    r_errors = np.array([e[1] for e in errors[first].values()])
    print(f"inlier rotation threshold ({first}: {len(r_errors)} PnP-verified loops, rotation error median "
          f"{np.median(r_errors):.1f}, p90 {np.percentile(r_errors, 90):.1f}, p95 {np.percentile(r_errors, 95):.1f} deg):")
    for label in rows:
        at = {round(float(t), 3): v for t, v in zip(thetas, by_theta[label])}
        picks = [min(at, key=lambda t: abs(t - x)) for x in (2, 5, 10, CUTOFF, 180)]
        print(f"  {label:24} recall at " + ", ".join(f"{t:g}: {at[t]:.1f}" for t in picks)
              + f" | position-based at 30: {by_cutoff[label][list(cutoffs).index(int(CUTOFF))]:.1f}")
    plot_inlier(args, thetas, by_theta, r_errors, first)


def plot(args, counts, verified, hfov, p99, loop_bins, bin_keys, by_bin, cutoffs, by_cutoff) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.solid_capstyle": "round"})
    marker = dict(marker="o", ms=4, mec="white", mew=1.0)

    def frame(axis, xlabel, xmax=180):
        axis.set_xlim(0, xmax)
        axis.set_ylim(0, 100)
        axis.set_xticks(np.arange(0, xmax + 1, 30))
        axis.set_xlabel(xlabel)
        axis.grid(True, color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        axis.axvline(CUTOFF, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)

    def panel_a(axis, title):
        """What verification accepts, against the heading difference of the pair."""
        frame(axis, "Heading difference of the pair (\u00b0)")
        x = np.linspace(0, 180, 361)
        axis.plot(x, 100 * np.clip(1 - x / hfov, 0, 1), color="#9c9c9c", lw=1.4, ls="--",
                  label="Shared view")
        centres = [(lo + hi) / 2 for lo, hi in zip(PAIR_EDGES[:-1], PAIR_EDGES[1:])]
        n = np.maximum(counts[:, 0], 1)
        axis.plot(centres, 100 * counts[:, 1] / n, color=INK_2, lw=1.4, label="2D check", **marker)
        axis.plot(centres, 100 * counts[:, 2] / n, color=INK, lw=1.8, label="PnP", **marker)
        axis.set_ylabel("Pairs within 5 m that pass (%)")
        if title:
            axis.set_title(title, fontsize=8.5, loc="left")
        axis.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.98), handlelength=1.8)
        axis.text(178, 38, f"Horizontal FOV {hfov:.0f}\u00b0\n99 % of PnP-verified\nloops within {p99:.1f}\u00b0",
                  fontsize=6.5, color=INK, ha="right", linespacing=1.3)

    def panel_b(axis, title):
        """Recall by heading difference of the loop, one category per bin."""
        positions = np.arange(len(loop_bins))
        for label, _, _, n_seq, colour, style in SERIES:
            axis.plot(positions, by_bin[label], color=colour, ls=style, lw=1.6 if style == "-" else 1.2,
                      label="MixVPR (every kf)" if n_seq == 0 else f"{label} ({args.n_seq} kf)", **marker)
        axis.set_xticks(positions)
        axis.set_xticklabels([(f"{lo}\u2013{hi}" if hi < 180 else f">{lo}") + f"\n{len(keys)}"
                              for (lo, hi), keys in zip(loop_bins, bin_keys)], fontsize=6)
        axis.set_xlim(-0.4, len(loop_bins) - 0.6)
        axis.set_ylim(0, 100)
        axis.grid(True, color=GRID, lw=0.6)
        axis.set_axisbelow(True)
        edge = next(i for i, (lo, hi) in enumerate(loop_bins) if hi > CUTOFF) - 0.5
        axis.axvline(edge, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
        axis.set_xlabel("Heading difference of the loop (\u00b0), loops per bin")
        axis.set_ylabel("Recall after PnP (%)")
        if title:
            axis.set_title(title, fontsize=8.5, loc="left")
        axis.legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=1.8)

    def panel_c(axis, title):
        """Recall against the cutoff."""
        frame(axis, "Ground-truth heading cutoff (\u00b0)")
        ends = []
        i30 = list(cutoffs).index(int(CUTOFF))
        for label, _, _, n_seq, colour, style in SERIES:
            axis.plot(cutoffs, by_cutoff[label], color=colour, ls=style, lw=1.6 if style == "-" else 1.2)
            axis.plot([CUTOFF], [by_cutoff[label][i30]], "o", color=colour, ms=4, mec="white", mew=1.0, zorder=3)
            ends.append((by_cutoff[label][-1], label, colour))
        ends.sort()  # direct labels at the right end, nudged apart
        placed = []
        for value, label, colour in ends:
            y = value if not placed or value - placed[-1] >= 5.5 else placed[-1] + 5.5
            placed.append(y)
            axis.text(185, y, label.replace(", every keyframe", "\nevery kf"), fontsize=6, color=INK, va="center")
            axis.plot([180, 184], [value, y], color=colour, lw=0.6, clip_on=False)
        ratios = [by_cutoff[label][-1] / by_cutoff[label][i30] for label in by_cutoff]
        axis.text(105, 10, f"30\u00b0 \u2192 180\u00b0: \u00d7{min(ratios):.2f}\u2013{max(ratios):.2f}\nfor every method",
                  fontsize=6.5, color=INK, ha="center")
        axis.text(CUTOFF + 3, 97, "paper", fontsize=6.5, color=INK, va="top")
        axis.set_ylabel("Recall after PnP (%)")
        axis.set_title(title, fontsize=8.5, loc="left")

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": (1, 1.2, 1)})
    panel_a(axes[0], "(a) What verification accepts")
    panel_b(axes[1], "(b) Loops found, by heading")
    panel_c(axes[2], "(c) Recall vs. the cutoff")
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"yaw_threshold.{ext}", dpi=300)
    plt.close(fig)
    # Panels (a) and (b) on their own, untitled, for a caption to describe.
    for name, draw in (("a", panel_a), ("b", panel_b)):
        fig, axis = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
        draw(axis, None)
        for ext in ("png", "pdf"):
            fig.savefig(args.output_dir / f"yaw_threshold_{name}.{ext}", dpi=300)
        plt.close(fig)
    print(f"wrote {args.output_dir / 'yaw_threshold.png'} (.pdf, .csv) and yaw_threshold_a/_b (.png, .pdf)")


def plot_inlier(args, thetas, by_theta, r_errors, first) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axis = plt.subplots(figsize=(3.4, 2.6), constrained_layout=True)
    for label, _, _, n_seq, colour, style in SERIES:
        axis.plot(thetas, by_theta[label], color=colour, ls=style, lw=1.6 if style == "-" else 1.2,
                  label="MixVPR (every kf)" if n_seq == 0 else f"{label} ({args.n_seq} kf)")
        i30 = int(np.argmin(np.abs(thetas - CUTOFF)))
        axis.plot([CUTOFF], [by_theta[label][i30]], "o", color=colour, ms=4, mec="white", mew=1.0, zorder=3)
    axis.set_xscale("log")
    axis.set_xlim(thetas[0], thetas[-1])
    axis.set_xticks([0.5, 1, 2, 5, 10, 30, 90, 180])
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axis.set_ylim(0, 100)
    axis.grid(True, color=GRID, lw=0.6)
    axis.set_axisbelow(True)
    axis.axvline(CUTOFF, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
    axis.set_xlabel("Inlier rotation-error threshold (\u00b0)")
    axis.set_ylabel("Recall after PnP (%)")
    axis.legend(frameon=False, fontsize=6.5, loc="lower left", bbox_to_anchor=(0.23, 0.02), handlelength=1.8)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"rotation_inlier_threshold.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {args.output_dir / 'rotation_inlier_threshold.png'} (.pdf, .csv)")


if __name__ == "__main__":
    main()
