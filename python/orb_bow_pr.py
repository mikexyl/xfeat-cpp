#!/usr/bin/env python3
"""All-pairs ORB + DBoW2 precision–recall for Campus and GrAco Ground."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from campus_orb_bow import ROOT, ROBOTS, comm, ev, fc, score

DATASETS = {"campus": sorted(ROBOTS), "graco": [f"ground-{i:02}" for i in range(1, 7)]}
EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def source(dataset):
    return Path("output") / f"pr_all_{dataset}_t1"


def seconds(ns):
    # Same long-double conversion as imageTimestampSeconds in the benchmark.
    return (np.asarray(ns, dtype=np.longdouble) * np.longdouble("1e-9")).astype(float)


def prepare():
    for dataset, robots in DATASETS.items():
        folder = ROOT / "pr" / dataset
        folder.mkdir(parents=True, exist_ok=True)
        root = Path("/data") / dataset
        poses = ev.Poses(root)
        limits = {n: comm.query_counts(source(dataset) / f"pr_nseq_{n}.log") for n in fc.LENGTHS}
        with (folder / "manifest.txt").open("w") as manifest:
            for rid, robot in enumerate(robots):
                path = root / f"{robot}_images" / "camera_left_image_raw"
                files = sorted(p for p in path.iterdir() if p.suffix.lower() in EXT)
                ns = np.array([int(p.stem) for p in files], dtype=np.int64)
                times = seconds(ns)
                gt = poses.get(robot)[:, 0]
                pos = gt.searchsorted(times)
                delta = np.minimum(abs(gt[np.maximum(pos-1, 0)]-times),
                                   abs(gt[np.minimum(pos, len(gt)-1)]-times))
                # Campus discards unposed images before sampling. GrAco keeps every fifth image.
                idx = (np.flatnonzero(delta <= 0.06) if dataset == "campus" else np.arange(len(ns)))[::5]
                if dataset == "graco":
                    assert np.max(delta[idx]) <= 0.02
                for n in fc.LENGTHS:
                    last = idx[n-1::n]
                    assert len(last) == limits[n][robot], (dataset, n, robot, len(last), limits[n][robot])
                    for i in last:
                        print(n, rid, ns[i], ns[i]-ns[0], files[i], file=manifest)
        print(dataset, {n: sum(c.values()) for n, c in limits.items()})


def ground_truth(dataset, n):
    loops = defaultdict(list)
    path = source(dataset) / f"ground_truth_loops_nseq_{n}.csv"
    for r in score.read_csv(path):
        loops[r["query_dataset"], float(r["query_timestamp"])].append(
            (r["reference_dataset"], float(r["reference_timestamp"])))
    return loops


def geometry(dataset, n, folder):
    """Classify all pairs by the endpoint poses. Keep dataset order for query credit."""
    queries = [r for r in score.read_csv(folder/"queries.csv") if int(r["n_seq"]) == n]
    names = [DATASETS[dataset][int(r["robot"])] for r in queries]
    ns = np.array([int(r["stamp_ns"]) for r in queries])
    t = seconds(ns)
    poses = ev.Poses(Path("/data")/dataset)
    # The C++ nearest-pose lookup chooses the later timestamp on an exact tie.
    def nearest(name, stamp):
        trajectory = poses.get(name)
        i = np.searchsorted(trajectory[:, 0], stamp)
        if i == len(trajectory) or (i > 0 and stamp-trajectory[i-1, 0] < trajectory[i, 0]-stamp):
            i -= 1
        return trajectory[i]
    gt = np.stack([nearest(name, stamp) for name, stamp in zip(names, t)])
    yaw = np.array([ev.yaw(row[4:8]) for row in gt])
    robot = np.array([int(r["robot"]) for r in queries])
    assert names == sorted(names)
    count = len(queries)
    shape = count*(count-1)//2
    values = np.fromfile(folder/f"pairs_{n}.f64", dtype=np.float64)
    assert len(values) == shape and np.isfinite(values).all()
    assert values.min() >= 0 and values.max() <= 1.0000001
    eligible, correct = np.zeros(shape, bool), np.zeros(shape, bool)
    index = defaultdict(list)
    for j in range(1, count):
        sl = slice(j*(j-1)//2, j*(j+1)//2)
        eligible[sl] = (robot[:j] != robot[j]) | (t[j]-t[:j] >= 30.)
        d = gt[:j, 1:4]-gt[j, 1:4]
        close = np.sum(d*d, axis=1) <= 25.
        heading = abs((yaw[:j]-yaw[j]+np.pi) % (2*np.pi)-np.pi) <= np.pi/6
        correct[sl] = eligible[sl] & close & heading
        for i in np.flatnonzero(correct[sl]):
            index[names[i], names[j]].append((t[j], t[i], values[sl.start+i]))
    for group in index.values():
        group.sort()

    # Regression check using JIST detections from the original all-pairs experiment.
    prior = fc.choices(dataset+"_paper", n)
    for r in prior:
        i, j = int(r["first_sequence"]), int(r["second_sequence"])
        assert i < j and eligible[j*(j-1)//2+i]
        assert fc.pair(r, "last") == (names[j], ns[j], names[i], ns[i])
        assert int(r["last_positive"]) == correct[j*(j-1)//2+i]
    loops = ground_truth(dataset, n)
    saved = comm.sweep_rows(source(dataset), n, "JIST", "last-frame", "all", "off")
    op, = [r for r in saved if float(r["threshold"]) == fc.OP]
    baseline_hits = fc.credit(loops, ((fc.pair(r, "last"), 1.) for r in prior if int(r["last_positive"])))
    actual = (int(eligible.sum()), len(loops), len(prior), sum(int(r["last_positive"]) for r in prior),
              int(np.isfinite(baseline_hits).sum()))
    expected = tuple(int(op[k]) for k in ("candidate_pairs", "ground_truth_loops", "predicted_positives",
                                          "correct_predicted_positives", "detected_ground_truth_loops"))
    if actual != expected:
        raise ValueError((dataset, n, actual, expected))
    credit = ev.best_credit_scores(loops, index, fc.TAU)
    return np.sort(values[eligible]), np.sort(values[correct]), np.sort(credit)


def sweep(dataset, n, folder, marker):
    scores, correct, best = geometry(dataset, n, folder)
    # Save the exact PR path compactly. Between two successive true detections only
    # precision can change, so just store the endpoints of those vertical segments.
    pos = scores.searchsorted(correct, side="right")
    cuts = np.unique(np.r_[scores[-1], correct, scores[pos[pos < len(scores)]], marker, 0.])[::-1]
    predicted = len(scores)-scores.searchsorted(cuts)
    positive = len(correct)-correct.searchsorted(cuts)
    detected = len(best)-best.searchsorted(cuts)
    assert np.all(positive <= predicted) and np.all(np.diff(detected) >= 0)
    assert detected[-1] == np.isfinite(best).sum()
    rows = []
    for threshold, total, tp, hits in zip(cuts, predicted, positive, detected):
        rows.append(dict(dataset=dataset, n_seq=n, threshold=float(threshold),
                         candidate_pairs=len(scores), ground_truth_loops=len(best),
                         predicted_positives=int(total), correct_predicted_positives=int(tp),
                         detected_ground_truth_loops=int(hits), recall=float(hits/len(best)),
                         precision=float(tp/total) if total else float("nan"),
                         marker=int(threshold == marker)))
    selected, = [r for r in rows if r["marker"]]
    print(f'{dataset} {n}: {len(scores)} eligible pairs, threshold {marker:.6g}, '
          f'{selected["correct_predicted_positives"]}/{selected["predicted_positives"]} correct, '
          f'{selected["detected_ground_truth_loops"]}/{len(best)} queries credited, '
          f'precision {100*selected["precision"]:.2f}%, recall {100*selected["recall"]:.2f}%')
    return rows


def evaluate():
    output = ROOT/"mit"
    markers = {int(r["n_seq"]): float(r["threshold"]) for r in score.read_csv(output/"points.csv")
               if r["point"] == "raw_at_ours_cap"}
    rows = []
    for dataset in DATASETS:
        for n in fc.LENGTHS:
            rows.extend(sweep(dataset, n, output/"pr"/dataset, markers[n]))
    ev.write_csv(output/"pr_curves.csv", rows)
    ev.write_csv(output/"pr_points.csv", [r for r in rows if r["marker"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else evaluate)()
