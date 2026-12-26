"""Preview the response PR grid with the same retrieval protocol as the communication figure.

Campus inputs come from campus_all_loops.py, including Fig. 7's saved threshold sweep.
Reproduce the GrAco runs and the preview from xfeat_hier_vpr with the following commands.

    python python/prepare_graco_vio_pr.py
    bash scripts/run_graco_vio_pr.sh
    root=output/causal_pr_preview
    vocab=$HOME/workspaces/sb_slam_ros2_ws/src/Kimera-Multi-LCD/vocab/mit_voc.yml
    mkdir -p "$root/check"
    output/orb_bow_campus/campus_orb_bow "$vocab" "$root/manifest.txt" "$root/orb" --all-pairs
    output/orb_bow_campus/campus_orb_bow "$vocab" "$root/manifest.txt" "$root/check"
    python python/plot_causal_pr.py
"""

from collections import defaultdict
from pathlib import Path

import campus_all_loops as joint
import numpy as np
import plot_campus_orb_bow as pc
import plot_ieee_vpr as vpr
from campus_all_loops import ev, fc, orb, score
from matplotlib import pyplot as plt

ROOT = Path("output/causal_pr_preview")
GRACO = ROOT / "graco"


def graco_bow(n):
    """Rank all earlier sequences by raw DBoW2 score, keeping one winner per robot."""
    rows = [r.split() for r in (ROOT / "manifest.txt").read_text().splitlines() if int(r.split()[0]) == n]
    _, robot, stamp, elapsed = np.asarray([r[:4] for r in rows], dtype=np.int64).T
    queries = [r for r in score.read_csv(ROOT / "orb/queries.csv") if int(r["n_seq"]) == n]
    assert [(int(r["robot"]), int(r["stamp_ns"])) for r in queries] == list(zip(robot, stamp))
    values = np.fromfile(ROOT / f"orb/pairs_{n}.f64", dtype=np.float64)
    size = len(rows)
    assert len(values) == size * (size - 1) // 2 and np.isfinite(values).all()
    matrix = np.zeros((size, size))
    matrix[np.tril_indices(size, -1)] = values
    matrix += matrix.T
    order = elapsed.argsort(kind="stable")
    remote = {}
    matches = []
    for j, q in enumerate(order):
        prior = order[:j]
        for r in range(6):
            eligible = prior[robot[prior] == r]
            if r == robot[q]:
                eligible = eligible[stamp[q] - stamp[eligible] >= joint.LOCAL_GAP]
            if eligible.size == 0:
                continue
            i = eligible[matrix[q, eligible].argmax()]
            value = float(matrix[q, i])
            if value <= 0:
                continue
            if r != robot[q]:
                remote[robot[q], stamp[q], r, stamp[i]] = value
            a, b = sorted((f"ground-{robot[k] + 1:02}", int(stamp[k])) for k in (i, q))
            matches.append((b + a, value))
    check = {
        tuple(int(row[k]) for k in ("later_robot", "later_ns", "earlier_robot", "earlier_ns")): float(
            row["bow_score"]
        )
        for row in score.read_csv(ROOT / "check/retrieval.csv")
        if int(row["n_seq"]) == n
    }
    assert remote.keys() == check.keys() and all(abs(remote[k] - check[k]) < 1e-12 for k in check)
    return matches


def graco_data(n, scope="all"):
    loops, groups, baseline = (defaultdict(list) for _ in range(3))
    for r in score.read_csv(GRACO / f"ground_truth_loops_nseq_{n}.csv"):
        loops[r["query_dataset"], float(r["query_timestamp"])].append(
            (r["reference_dataset"], float(r["reference_timestamp"]))
        )
    for r in score.read_csv(GRACO / f"detections_nseq_{n}.csv"):
        name = joint.NAMES.get((r["method"], r["evaluation_mode"]))
        if not name:
            continue
        q, m = r["second_dataset"], r["first_dataset"]
        tq, tm = (ev.stamp_ns(r[p + "_image"]) for p in ("second", "first"))
        if q == m and tq - tm < joint.LOCAL_GAP:
            continue
        groups[name].append(((q, tq, m, tm), float(r["retrieval_score"])))
    for r in score.read_csv(GRACO / f"pr_nseq_{n}.csv"):
        name = joint.NAMES.get((r["method"], r["evaluation_mode"]))
        if name and r["evaluation_scope"] == scope and r["verification_stage"] == "off":
            baseline[name].append(r)
    groups[orb.LABEL] = graco_bow(n)
    return loops, groups, baseline


def measure(dataset, n, name, items, loops, poses, ref):
    """Pair precision and distinct ground-truth query recall, before verification."""
    ref = sorted(ref, key=lambda r: float(r["threshold"]), reverse=True)
    if ref:
        cuts = np.array([float(r["threshold"]) for r in ref])
    else:
        assert name == orb.LABEL and dataset == "GrAco"
        cuts = np.unique([0.0, 1.0] + [v for _, v in items])[::-1]
    assert np.all(np.diff(cuts) < 0)
    cutoffs = cuts if name == orb.LABEL else cuts - 1e-9

    def count(scores):
        return len(scores) - np.sort(scores).searchsorted(cutoffs)

    local, remote, correct = [], [], []
    for k, v in items:
        q, tq, m, tm = k
        (local if q == m else remote).append(v)
        if score.within_gt_limits(poses.nearest(q, tq * 1e-9), poses.nearest(m, tm * 1e-9)):
            correct.append((k, v))
    intra, inter = count(local), count(remote)
    total = intra + inter
    tp = count([v for _, v in correct])
    hit = count(fc.credit(loops, correct))
    assert np.all(tp <= total) and np.all(hit <= len(loops)) and np.all(np.diff(hit) >= 0)
    if dataset == "Campus":
        for i, r in enumerate(ref):
            assert float(r["recall_tolerance_s"]) == fc.TAU == 1.0
            assert (len(loops), intra[i], inter[i], hit[i], fc.pct(int(hit[i]), len(loops))) == (
                int(r["gt_loops"]),
                int(r["intra_candidates"]),
                int(r["inter_candidates"]),
                int(r["unverified_credited"]),
                float(r["unverified_recall"]),
            ), (n, name, i)
    elif ref:
        assert len(ref) == 60
        for i, r in enumerate(ref):
            actual = (len(loops), total[i], tp[i], hit[i])
            expected = tuple(
                int(r[k])
                for k in (
                    "ground_truth_loops",
                    "predicted_positives",
                    "correct_predicted_positives",
                    "detected_ground_truth_loops",
                )
            )
            assert actual == expected, (n, name, i, cuts[i], actual, expected)
    return [
        {
            "dataset": dataset,
            "n_seq": n,
            "method": pc.DISPLAY if name == orb.LABEL else name,
            "threshold": cut,
            "intra_candidates": intra[i],
            "inter_candidates": inter[i],
            "correct_pairs": tp[i],
            "credited_queries": hit[i],
            "gt_queries": len(loops),
            "recall": 100.0 * hit[i] / len(loops),
            "precision": 100.0 * tp[i] / total[i] if total[i] else np.nan,
        }
        for i, cut in enumerate(cuts)
    ]


def compute(dataset, *, inter_only=False, directory=ROOT):
    poses = ev.Poses(orb.IMAGES if dataset == "Campus" else Path("/data/graco"))
    raw = defaultdict(list)
    if dataset == "Campus":
        source = directory if inter_only else joint.OUT
        for row in score.read_csv(source / "inlier_curves_1s.csv"):
            raw[int(row["n_seq"]), row["variant"]].append(row)
    result = []
    for n in fc.LENGTHS:
        if dataset == "Campus":
            loops, groups = joint.ground_truth(n), joint.detections(n)
            baseline = {name: raw[n, name] for name in groups}
        else:
            loops, groups, baseline = graco_data(n, "inter" if inter_only else "all")
        if inter_only:
            loops = ev.gt_loops(fc.SWEEP if dataset == "Campus" else GRACO, n)
            assert len(loops) == (1406 if dataset == "Campus" else 193)
            groups = {key: [(k, v) for k, v in items if k[0] != k[2]] for key, items in groups.items()}
        else:
            assert len(loops) == (1734 if dataset == "Campus" else 195)
        assert set(groups) == set(joint.NAMES.values()) | {orb.LABEL}
        for name, items in groups.items():
            series = measure(dataset, n, name, items, loops, poses, baseline[name])
            result.extend(series)
            if name == "Ours":
                (point,) = [r for r in series if abs(r["threshold"] - fc.OP) < 1e-7]
                print(
                    dataset,
                    n,
                    "Ours@0.8 R {:.3f} P {:.3f}".format(point["recall"], point["precision"]),
                    flush=True,
                )
    if dataset == "Campus":
        assert len(result) == sum(map(len, raw.values()))
    print(dataset, len(result), "thresholds, maximum recall", max(r["recall"] for r in result))
    ev.write_csv(directory / f"{dataset.lower()}_pr.csv", result)
    return result


def pr_series(rows):
    series = defaultdict(list)
    for r in rows:
        if np.isfinite(r["precision"]):
            series[r["dataset"], r["n_seq"], r["method"]].append(r)
    return series


def draw_pr_row(row, lengths, dataset, series, *, column=False, limit=65):
    for axis, n in zip(row, lengths):
        for name in pc.METHODS:
            data = series[dataset, n, name]
            x, y = zip(*[(r["recall"], r["precision"]) for r in data])
            if name == pc.DISPLAY:
                pc.draw_orb(axis, x, y)
            else:
                op = None
                if name == "Ours":
                    (op,) = [
                        (r["recall"], r["precision"]) for r in data if abs(r["threshold"] - fc.OP) < 1e-7
                    ]
                vpr.draw(axis, name, x, y, op, methods=pc.METHODS)
        axis.axhline(vpr.GUIDE_PRECISION, **vpr.GUIDE)
    row[0].set(
        xticks=[0, 30, 60] if column else [0, 20, 40, 60],
        yticks=[0, 25, 50, 75, 100],
        xlim=(-0.8, limit),
        ylim=(-1, 103),
    )


def draw(rows, path=ROOT / "fig6_causal_pr"):
    series = pr_series(rows)
    limit = max(65, 5 * np.ceil((max(r["recall"] for r in rows) + 1) / 5))
    with plt.rc_context(vpr.STYLE):
        fig, axes = vpr.grid(fc.LENGTHS, pr=True, column=False)
        for row, dataset in zip(axes, vpr.DATASETS):
            row[0].set_ylabel(f"{dataset}\nPrecision (%)", labelpad=2)
            draw_pr_row(row, fc.LENGTHS, dataset, series, limit=limit)
        vpr.legend(fig, pr=True, column=False, methods=pc.METHODS)
        for handle in fig.legends[0].get_lines():
            if handle.get_label() == pc.DISPLAY:
                handle.set(linewidth=pc.ORB_WIDTH)
        fig.canvas.draw()
        assert len(series) == 2 * len(fc.LENGTHS) * len(pc.METHODS)
        assert all(len(ax.lines) == len(pc.METHODS) + 2 for ax in axes.flat)
        for leg in fig.legends:
            bounds = leg.get_window_extent()
            assert bounds.xmin >= 0 and bounds.xmax <= fig.bbox.xmax
        vpr.save_plot(fig, path)


if __name__ == "__main__":
    draw(compute("Campus") + compute("GrAco"))
