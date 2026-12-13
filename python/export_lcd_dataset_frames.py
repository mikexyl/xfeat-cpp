#!/usr/bin/env python3
"""Export SB-SLAM loop-closure recordings (lcd_dataset.rrd) to flat binary frame files.

The recordings (written by Kimera-VIO-ROS2's LcdDatasetRecorder) hold, for every keyframe,
exactly what the loop-closure node receives: XFeat keypoints, fp16 descriptors, bearing
vectors, stereo depths, T_base_cam and the odometry pose. Reading them needs the Rerun 0.45
Python SDK (Python >= 3.11) and Kimera-VIO-ROS2's scripts/lcd_dataset.py, which this script
imports. examples/lcd_pnp_verification_example.cpp reads the files it writes.

    python export_lcd_dataset_frames.py --reader-dir <kimera_vio_ros>/scripts \
        --output-dir /data/campus_lcd hathor=hathor.rrd sparkal1=sparkal1.rrd ...

Each robot is loaded on its own (one recording per call) and written to
<output-dir>/<name>.lcdf, all little-endian:

    header: b"LCDF", u32 version (1), u32 robot_id, u32 frame_count,
            u32 name_length, name bytes, u32 width, u32 height, f64[9] K (row-major)
    frame:  i64 frame_id, i64 stamp_ns, u32 N, u32 D, u32 G,
            f32[N*2] keypoints (pixels), f16[N*D] descriptors, f32[N*3] versors,
            f32[N] depths (0 = none), f64[16] T_base_cam (row-major),
            u8 has_odom, f64[16] odom_T_body (row-major, zeros without a pose),
            f32[G] place-recognition descriptor (G = 0 without one)

<output-dir>/frames.csv lists every exported keyframe (loop_closure_input: 1 if it reached the loop-closure
node, 0 for a VIO-only keyframe of an all-keyframes recording). With --images-dir, the keyframe images are
also written as <images-dir>/<name>_images/camera_left_image_raw/<stamp_ns>.<jpg|png>, the dataset
layout of jist_mixvpr_recall_example, so the benchmark can run on the SLAM's own keyframes.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np


def write_images(images_dir: Path, name: str, robot) -> int:
    out = images_dir / f"{name}_images" / "camera_left_image_raw"
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for frame in robot.frames.values():
        if frame.image is None:
            continue
        extension = "png" if frame.image_media_type and "png" in frame.image_media_type else "jpg"
        (out / f"{frame.stamp_ns}.{extension}").write_bytes(frame.image)
        count += 1
    return count


def write_robot(out_path: Path, name: str, robot, index_rows: list) -> None:
    frames = [robot.frames[k] for k in sorted(robot.frames)]
    width, height = robot.resolution if robot.resolution else (0, 0)
    K = robot.image_from_camera if robot.image_from_camera is not None else np.zeros((3, 3))
    with out_path.open("wb") as f:
        encoded = name.encode()
        f.write(b"LCDF")
        f.write(struct.pack("<IIII", 1, robot.robot_id, len(frames), len(encoded)))
        f.write(encoded)
        f.write(struct.pack("<II", int(width), int(height)))
        f.write(np.asarray(K, dtype="<f8").reshape(9).tobytes())
        for frame in frames:
            n = len(frame.keypoints)
            d = frame.descriptors.shape[1] if frame.descriptors.ndim == 2 else 0
            g = robot.global_descriptors.get(frame.frame_id)
            g = np.zeros(0, dtype="<f4") if g is None else np.asarray(g, dtype="<f4").reshape(-1)
            f.write(struct.pack("<qqIII", frame.frame_id, frame.stamp_ns, n, d, g.size))
            f.write(np.asarray(frame.keypoints, dtype="<f4").reshape(n * 2).tobytes())
            f.write(np.asarray(frame.descriptors, dtype="<f2").reshape(n * d).tobytes())
            f.write(np.asarray(frame.versors, dtype="<f4").reshape(n * 3).tobytes())
            f.write(np.asarray(frame.depths, dtype="<f4").reshape(n).tobytes())
            f.write(np.asarray(frame.T_base_cam, dtype="<f8").reshape(16).tobytes())
            has_odom = frame.odom_T_body is not None
            f.write(struct.pack("<B", int(has_odom)))
            odom = frame.odom_T_body if has_odom else np.zeros((4, 4))
            f.write(np.asarray(odom, dtype="<f8").reshape(16).tobytes())
            f.write(g.tobytes())
            index_rows.append((name, robot.robot_id, frame.frame_id, frame.stamp_ns, n,
                               float(np.mean(frame.depths >= 1e-3)) if n else 0.0,
                               int(has_odom), g.size, int(getattr(frame, "loop_closure_input", True))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reader-dir", type=Path, required=True,
                        help="directory holding Kimera-VIO-ROS2's lcd_dataset.py")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, help="also write the keyframe images here")
    parser.add_argument("recordings", nargs="+", help="NAME=PATH.rrd, one per robot")
    args = parser.parse_args()

    sys.path.insert(0, str(args.reader_dir))
    from lcd_dataset import load  # noqa: E402

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list = []
    for item in args.recordings:
        name, _, path = item.partition("=")
        if not path:
            parser.error(f"expected NAME=PATH, got {item}")
        data = load([path])
        if len(data.robots) != 1:
            raise SystemExit(f"{path}: expected one robot, found {sorted(data.robots)}")
        robot = next(iter(data.robots.values()))
        write_robot(args.output_dir / f"{name}.lcdf", name, robot, index_rows)
        if args.images_dir is not None:
            write_images(args.images_dir, name, robot)
        counts = [len(f.keypoints) for f in robot.frames.values()]
        print(f"{name}: robot {robot.robot_id}, {len(robot.frames)} keyframes, "
              f"median {int(np.median(counts)) if counts else 0} keypoints, "
              f"{len(robot.global_descriptors)} place-recognition descriptors", flush=True)
        del data, robot
    with (args.output_dir / "frames.csv").open("w") as f:
        f.write("robot_name,robot_id,frame_id,stamp_ns,keypoints,depth_fraction,has_odom,"
                "global_dim,loop_closure_input\n")
        for row in index_rows:
            f.write(",".join(str(v) for v in row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
