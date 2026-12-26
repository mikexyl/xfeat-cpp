"""Index the GrAco Ground VIO images from the six-robot SB-SLAM run for causal PR."""

import csv
from pathlib import Path

ROOT = Path("output/causal_pr_preview")
LOGS = Path(
    "/data/sbslam-incremental-ablation/inputs/g123456/"
    "vpi-cuda-jist08-refine-opengv-pose3-cbs45822dd-q0p3-nosync-nofilter-20260811_120250_+0300"
)
SOURCE = Path("/data/graco")


def link(path, target):
    if not target.is_file():
        raise FileNotFoundError(target)
    if not path.is_symlink():
        path.symlink_to(target)
    if path.resolve() != target.resolve():
        raise ValueError(path)


def prepare():
    (ROOT / "orb").mkdir(parents=True, exist_ok=True)
    with (ROOT / "manifest.txt").open("w") as manifest:
        for i in range(1, 7):
            robot = f"ground-{i:02}"
            folder = f"{robot}_images/camera_left_image_raw"
            images = ROOT / "graco_kf" / folder
            images.mkdir(parents=True, exist_ok=True)
            link(images.parent.parent / f"{robot}.txt", SOURCE / f"{robot}.txt")
            with (LOGS / f"g{i}/distributed/kimera_distributed_keyframes.csv").open() as f:
                rows = list(csv.DictReader(f))
            stamps = [int(r["keyframe_stamp_ns"]) for r in rows]
            assert [int(r["keyframe_id"]) for r in rows] == list(range(len(rows)))
            assert stamps == sorted(set(stamps))
            for t in stamps:
                link(images / f"{t}.png", SOURCE / folder / f"{t}.png")
            assert sorted(int(f.stem) for f in images.iterdir()) == stamps
            print(robot, len(stamps), "exact VIO keyframe stamps")
            for n in (10, 15, 20, 30):
                for t in stamps[n - 1 :: n]:
                    print(n, i - 1, t, t - stamps[0], images / f"{t}.png", file=manifest)


if __name__ == "__main__":
    prepare()
