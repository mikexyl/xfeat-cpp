#!/usr/bin/env python3
"""Extract GRACO ground left-camera images for the VPR benchmark.

The GRACO ground bags (ROS1, bag format 2.0) carry /camera_left/image_raw as
sensor_msgs/Image. Every image is written losslessly as

    <output-root>/<sequence>_images/camera_left_image_raw/<stamp_ns>.png

named by its header stamp, which is the layout read by
jist_mixvpr_recall_example and eval_casevpr_seq2frame.py. The trajectories
(<sequence>.txt, "t x y z qx qy qz qw") ship with the dataset and are used as
they are; the script only checks that they cover the extracted images.

The bags are read with the Python standard library (uncompressed or bz2
chunks); OpenCV encodes the PNGs:

    pixi run -e export python python/prepare_graco_vpr.py --graco-root /data/graco --jobs 6
"""

from __future__ import annotations

import argparse
import bisect
import bz2
import os
import shutil
import struct
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SEQUENCES = tuple(f"ground-0{index}" for index in range(1, 7))
BAG_MAGIC = b"#ROSBAG V2.0\n"
OP_MESSAGE_DATA = 0x02
OP_BAG_HEADER = 0x03
OP_CHUNK = 0x05
OP_CONNECTION = 0x07
IMAGE_TYPE = "sensor_msgs/Image"
CHANNELS = {"mono8": 1, "rgb8": 3, "bgr8": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graco-root", type=Path, default=Path("/data/graco"), help="Folder with <sequence>.bag")
    parser.add_argument("--output-root", type=Path, help="Benchmark dataset root; defaults to --graco-root")
    parser.add_argument("--sequences", nargs="+", default=list(SEQUENCES))
    parser.add_argument("--topic", default="/camera_left/image_raw")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep images that already exist (they are written atomically, so existing files are complete)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="Sequences extracted in parallel")
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Stop after this many images per sequence, for testing; 0 extracts all",
    )
    args = parser.parse_args()
    if args.jobs <= 0 or args.max_images < 0:
        parser.error("--jobs must be positive and --max-images non-negative")
    return args


def parse_header(buffer: bytes) -> dict[str, bytes]:
    fields: dict[str, bytes] = {}
    offset = 0
    while offset < len(buffer):
        (length,) = struct.unpack_from("<I", buffer, offset)
        offset += 4
        name, separator, value = buffer[offset : offset + length].partition(b"=")
        if not separator:
            raise ValueError("Malformed ROS bag header field")
        fields[name.decode()] = value
        offset += length
    return fields


def read_record(stream) -> tuple[dict[str, bytes], bytes] | None:
    prefix = stream.read(4)
    if not prefix:
        return None
    if len(prefix) != 4:
        raise EOFError("Truncated ROS bag record")
    (header_length,) = struct.unpack("<I", prefix)
    header = parse_header(stream.read(header_length))
    (data_length,) = struct.unpack("<I", stream.read(4))
    data = stream.read(data_length)
    if len(data) != data_length:
        raise EOFError("Truncated ROS bag record")
    return header, data


def chunk_records(data: bytes):
    offset = 0
    while offset < len(data):
        (header_length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        header = parse_header(data[offset : offset + header_length])
        offset += header_length
        (data_length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        yield header, data[offset : offset + data_length]
        offset += data_length


def bag_messages(bag_path: Path, topic: str):
    """Yield the serialized messages of one topic in file order."""
    with bag_path.open("rb") as stream:
        if stream.read(len(BAG_MAGIC)) != BAG_MAGIC:
            raise RuntimeError(f"{bag_path} is not a ROS bag 2.0 file")
        bag_header = read_record(stream)
        if bag_header is None or bag_header[0]["op"][0] != OP_BAG_HEADER:
            raise RuntimeError(f"{bag_path} has no bag header record")
        (index_position,) = struct.unpack("<Q", bag_header[0]["index_pos"])
        connections: dict[int, str] = {}
        while stream.tell() < index_position:
            record = read_record(stream)
            if record is None:
                break
            header, data = record
            if header["op"][0] != OP_CHUNK:
                continue
            compression = header["compression"].decode()
            if compression == "bz2":
                data = bz2.decompress(data)
            elif compression != "none":
                raise RuntimeError(f"{bag_path} uses unsupported chunk compression '{compression}'")
            for record_header, payload in chunk_records(data):
                operation = record_header["op"][0]
                if operation == OP_CONNECTION and record_header["topic"].decode() == topic:
                    message_type = parse_header(payload).get("type", b"").decode()
                    if message_type != IMAGE_TYPE:
                        raise RuntimeError(f"{topic} in {bag_path} has type {message_type}, not {IMAGE_TYPE}")
                    connections[struct.unpack("<I", record_header["conn"])[0]] = topic
                elif operation == OP_MESSAGE_DATA and struct.unpack("<I", record_header["conn"])[0] in connections:
                    yield payload


def decode_image(payload: bytes):
    """Return (stamp_ns, image) from a serialized sensor_msgs/Image."""
    import numpy as np

    _, seconds, nanoseconds, frame_length = struct.unpack_from("<IIII", payload, 0)
    offset = 16 + frame_length
    height, width, encoding_length = struct.unpack_from("<III", payload, offset)
    offset += 12
    encoding = payload[offset : offset + encoding_length].decode()
    offset += encoding_length
    _, step, data_length = struct.unpack_from("<BII", payload, offset)
    offset += 9
    if encoding not in CHANNELS:
        raise RuntimeError(f"Unsupported image encoding '{encoding}'")
    channels = CHANNELS[encoding]
    if data_length != height * step or step < width * channels:
        raise RuntimeError(f"Inconsistent image buffer: {width}x{height}, step {step}, {data_length} bytes")
    rows = np.frombuffer(payload, dtype=np.uint8, count=data_length, offset=offset).reshape(height, step)
    image = rows[:, : width * channels].reshape(height, width, channels) if channels > 1 else rows[:, :width]
    if encoding == "rgb8":
        image = image[:, :, ::-1]
    return seconds * 1_000_000_000 + nanoseconds, image


def read_pose_times(pose_path: Path) -> list[float]:
    times = []
    with pose_path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if fields and not fields[0].startswith("#"):
                times.append(float(fields[0]))
    if any(current < previous for previous, current in zip(times, times[1:])):
        raise RuntimeError(f"Pose timestamps are not sorted: {pose_path}")
    return times


def extract_sequence(sequence: str, graco_root: Path, output_root: Path, topic: str, resume: bool, max_images: int) -> str:
    import cv2

    bag_path = graco_root / f"{sequence}.bag"
    pose_source = graco_root / f"{sequence}.txt"
    if not bag_path.is_file():
        raise FileNotFoundError(f"Bag not found: {bag_path}")
    if not pose_source.is_file():
        raise FileNotFoundError(f"Trajectory not found: {pose_source}")
    output_root.mkdir(parents=True, exist_ok=True)
    pose_path = output_root / f"{sequence}.txt"
    if pose_path.resolve() != pose_source.resolve():
        shutil.copyfile(pose_source, pose_path)
    image_dir = output_root / f"{sequence}_images" / "camera_left_image_raw"
    image_dir.mkdir(parents=True, exist_ok=True)
    for leftover in image_dir.glob("*.part"):
        leftover.unlink()

    started = time.monotonic()
    stamps: set[int] = set()
    written = kept = 0
    size = None
    for payload in bag_messages(bag_path, topic):
        stamp_ns, image = decode_image(payload)
        if stamp_ns in stamps:
            raise RuntimeError(f"Duplicate image stamp {stamp_ns} in {bag_path}")
        stamps.add(stamp_ns)
        size = (image.shape[1], image.shape[0])
        destination = image_dir / f"{stamp_ns}.png"
        if resume and destination.is_file():
            kept += 1
        else:
            encoded, buffer = cv2.imencode(".png", image)
            if not encoded:
                raise RuntimeError(f"PNG encoding failed for {destination}")
            partial = destination.with_suffix(".part")
            partial.write_bytes(buffer.tobytes())
            os.replace(partial, destination)
            written += 1
        if max_images and len(stamps) >= max_images:
            break
    if not stamps:
        raise RuntimeError(f"No {topic} images in {bag_path}")

    pose_times = read_pose_times(pose_path)
    worst_gap = 0.0
    for stamp_ns in stamps:
        stamp = stamp_ns * 1e-9
        index = bisect.bisect_left(pose_times, stamp)
        gaps = [abs(pose_times[i] - stamp) for i in (index - 1, index) if 0 <= i < len(pose_times)]
        worst_gap = max(worst_gap, min(gaps))
    first, last = min(stamps) * 1e-9, max(stamps) * 1e-9
    return (
        f"{sequence}: {len(stamps)} images {size[0]}x{size[1]} (written={written}, kept={kept}), "
        f"{first:.3f}-{last:.3f} s, poses {pose_times[0]:.3f}-{pose_times[-1]:.3f} s, "
        f"largest image-to-pose gap {1e3 * worst_gap:.1f} ms, {time.monotonic() - started:.0f} s"
    )


def main() -> None:
    args = parse_args()
    output_root = args.output_root or args.graco_root
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(args.sequences))) as executor:
        futures = {
            executor.submit(
                extract_sequence,
                sequence,
                args.graco_root,
                output_root,
                args.topic,
                args.resume,
                args.max_images,
            ): sequence
            for sequence in args.sequences
        }
        for future in as_completed(futures):
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
