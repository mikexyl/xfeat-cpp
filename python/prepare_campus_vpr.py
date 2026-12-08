#!/usr/bin/env python3
"""Extract campus color images and convert robot GT for the VPR benchmark."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


ROBOTS = (
    "acl_jackal",
    "acl_jackal2",
    "hathor",
    "sparkal1",
    "sparkal2",
    "thoth",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campus-root", type=Path, default=Path("/data/campus"))
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Benchmark dataset root; defaults to --campus-root",
    )
    parser.add_argument("--ground-truth-set", default="1014")
    parser.add_argument("--robots", nargs="+", choices=ROBOTS, default=list(ROBOTS))
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep already extracted JPEG files with a complete end marker",
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs must be positive")
    return args


def read_and_convert_ground_truth(source: Path, destination: Path) -> tuple[int, int, int]:
    rows: list[tuple[int, float, float, float, float, float, float, float]] = []
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(line for line in stream if not line.startswith("#"))
        for row in reader:
            if not row:
                continue
            timestamp_ns = int(row[0])
            x, y, z, qw, qx, qy, qz = map(float, row[1:8])
            rows.append((timestamp_ns, x, y, z, qx, qy, qz, qw))
    if not rows:
        raise RuntimeError(f"Ground-truth file has no poses: {source}")
    if any(current[0] <= previous[0] for previous, current in zip(rows, rows[1:])):
        raise RuntimeError(f"Ground-truth timestamps are not strictly increasing: {source}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        stream.write("# timestamp_seconds x y z qx qy qz qw\n")
        for timestamp_ns, x, y, z, qx, qy, qz, qw in rows:
            stream.write(
                f"{timestamp_ns / 1e9:.9f} {x:.17g} {y:.17g} {z:.17g} "
                f"{qx:.17g} {qy:.17g} {qz:.17g} {qw:.17g}\n"
            )
    return rows[0][0], rows[-1][0], len(rows)


def extract_images(
    bag_path: Path,
    robot: str,
    image_dir: Path,
    first_pose_ns: int,
    last_pose_ns: int,
    resume: bool,
) -> tuple[int, int, int]:
    image_dir.mkdir(parents=True, exist_ok=True)
    typestore = get_typestore(Stores.ROS1_NOETIC)
    expected_topic = f"/{robot}/forward/color/image_raw/compressed"
    written = 0
    existing = 0
    outside_pose_range = 0
    with Reader(bag_path) as reader:
        connections = [
            connection
            for connection in reader.connections
            if connection.topic == expected_topic
            and connection.msgtype == "sensor_msgs/msg/CompressedImage"
        ]
        if len(connections) != 1:
            raise RuntimeError(
                f"Expected one compressed color connection {expected_topic} in {bag_path}, "
                f"found {len(connections)}"
            )
        for connection, _, rawdata in reader.messages(connections=connections):
            message = typestore.deserialize_ros1(rawdata, connection.msgtype)
            timestamp_ns = (
                int(message.header.stamp.sec) * 1_000_000_000
                + int(message.header.stamp.nanosec)
            )
            if timestamp_ns < first_pose_ns or timestamp_ns > last_pose_ns:
                outside_pose_range += 1
                continue
            image_path = image_dir / f"{timestamp_ns}.jpg"
            if resume and image_path.is_file() and image_path.stat().st_size > 2:
                with image_path.open("rb") as stream:
                    stream.seek(-2, 2)
                    if stream.read(2) == b"\xff\xd9":
                        existing += 1
                        continue
            image_path.write_bytes(bytes(message.data))
            written += 1
    if written + existing == 0:
        raise RuntimeError(f"No in-range images were extracted from {bag_path}")
    return written, existing, outside_pose_range


def prepare_robot(
    robot: str,
    campus_root: Path,
    output_root: Path,
    gt_root: Path,
    resume: bool,
) -> str:
    bag_path = campus_root / f"10_14_{robot}.bag"
    gt_path = gt_root / f"{robot}_gt_odom.csv"
    if not bag_path.is_file():
        raise FileNotFoundError(f"Bag not found: {bag_path}")
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth not found: {gt_path}")

    pose_path = output_root / f"{robot}.txt"
    first_pose_ns, last_pose_ns, pose_count = read_and_convert_ground_truth(
        gt_path, pose_path
    )
    image_dir = output_root / f"{robot}_images" / "camera_left_image_raw"
    written, existing, outside = extract_images(
        bag_path,
        robot,
        image_dir,
        first_pose_ns,
        last_pose_ns,
        resume,
    )
    return (
        f"{robot}: poses={pose_count}, images={written + existing} "
        f"(written={written}, existing={existing}, outside-GT={outside})"
    )


def main() -> None:
    args = parse_args()
    output_root = args.output_root or args.campus_root
    gt_root = args.campus_root / "ground_truth" / args.ground_truth_set
    with ThreadPoolExecutor(max_workers=min(args.jobs, len(args.robots))) as executor:
        futures = {
            executor.submit(
                prepare_robot,
                robot,
                args.campus_root,
                output_root,
                gt_root,
                args.resume,
            ): robot
            for robot in args.robots
        }
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
