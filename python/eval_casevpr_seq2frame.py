#!/usr/bin/env python3
"""Evaluate CaseVPR's official seq2frame pipeline with the benchmark's GT and PR rules.

The official CaseVPR implementation (thirdparty/CaseVPR, pinned to aaf7dc2, the last
release whose model code loads the published casevpr_*.pth weights) is run
unchanged through its LoopDetector, using the default pipeline of its
scripts/configs/batch_tests.json: the CaseNet hierarchical encoder
(hvpr_casevpr_322) for sequence retrieval followed by AdaptSeq-V2 frame matching
(seq_desc_adaptseq_v2). Every retained image produces at most one matched image
per reference database.

Two kinds of database are evaluated:

- inter: for every dataset pair (i < j), dataset i is the reference traversal and
  dataset j the query traversal, exactly as CaseVPR's scripts/eval.py runs a test
  (first loop -> checkpoint -> second loop with seperate_ds=True).
- intra: each dataset is run through LoopDetector's online single-traversal mode.
  The only adaptation is the exclusion window: CaseVPR excludes the most recent
  3*ds sequences, which is far shorter than the benchmark's same-run rule, so
  both the sequence retrieval and the AdaptSeq-V2 search are restricted to images
  at least --min-time-separation seconds older than the query.

Frame selection reproduces jist_mixvpr_recall_example: every --n-skip-th image of
<dataset-root>/<name>_images/camera_left_image_raw, optionally after discarding
images without a GT pose within --pose-max-dt. The detections are then scored by
jist_mixvpr_recall_example --external-detections-csv, so GT extraction, pose
lookup, correctness and recall assignment are identical to the JIST, MixVPR and
SALAD curves. The PR rows use n_seq=0 because CaseVPR is evaluated per retained
image, like the framewise MixVPR reference (see --n-seq below for windows matched
to the grouped methods).

Run in the pixi casevpr environment:

    pixi run -e casevpr python python/eval_casevpr_seq2frame.py --dataset-root /data/graco

--implementation tensorrt runs the C++ port instead
(build/examples/casevpr_seq2frame_example: CaseNet as TensorRT engines and
CaseVPR's back-end in C++, xfeat::CaseVprTRT and xfeat::CaseVprBackend) with
the same frame selection and databases, and scores its detections the same way.
It needs neither PyTorch nor the CaseVPR checkout:

    pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt

--n-seq N (tensorrt only) spreads CaseNet's 5-frame window over the last N
retained images with the JIST frame offsets of jist_mixvpr_recall_example, so
CaseVPR sees the same time span as the grouped methods at n_seq = N. Every
retained image is still a query. The rows are written at n_seq = N; since they
run CaseNet at every image, the plotter does not draw them in its grouped panels:

    for n in 5 10 15 30; do
      pixi run python python/eval_casevpr_seq2frame.py --implementation tensorrt --n-seq $n \
        --merge-into output/jist_mixvpr_pr/pr_sweep_results.csv
    done

--group-queries (with --n-seq N) runs CaseVPR the way the grouped methods run:
CaseNet runs once per non-overlapping group of N retained images, on the 5
images at the JIST offsets inside the group, the database holds those groups,
and each group is one query. Those rows use evaluation mode seq2frame-group, so
they sit next to the every-image seq2frame rows at the same n_seq.

--network jist (with --group-queries) runs the same per-group back-end on JIST's
sequence and frame descriptors, so JIST is evaluated under CaseVPR's matching
strategy; the rows are JIST,seq2frame-group.

--decision-variants (with --group-queries) splits seq2frame's decision rule. One
back-end run writes every retrieved candidate of each query
(casevpr_candidates*.csv), and four detection sets are scored from it, without
merging: the reported best candidate or all matching_k candidates, ranked by the
path score (1 - tf/ds) or by the retrieved sequence similarity. The frames of
each candidate are unchanged. Modes: seq2frame-group (best, path),
seq2frame-group-seqscore, seq2frame-group-all and seq2frame-group-all-seqscore.

Both implementations write method CaseVPR and mode seq2frame, so --merge-into
replaces the CaseVPR rows of the run's mode at the run's n_seq with whichever
ran last.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
NO_DETECTION_IDS = {"NO LOOP DETECTED!", "NOT A KEY FRAME!"}

# Default pipeline settings of CaseVPR's scripts/configs/batch_tests.json.
OFFICIAL_BACKEND_PARAMS = {
    "ds": "5",
    "thresh_out": "100",
    "stp_gap": "14",
    "matching_K": "5",
    "matching_KK": "4",
    "dist_cos_thres": 1,
    "search_nonkeyframe": True,
    "sim": "cos",
}


@dataclass
class Pose:
    timestamp: float
    x: float
    y: float
    z: float


@dataclass
class Frame:
    image: Path
    timestamp: float
    pose: Pose


@dataclass
class Detection:
    database: str
    first_dataset: str
    second_dataset: str
    first_image: Path
    second_image: Path
    tf_value: float
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/graco"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ground-01", "ground-02", "ground-03", "ground-04", "ground-05", "ground-06"],
    )
    parser.add_argument("--n-skip", type=int, default=5)
    parser.add_argument("--pose-max-dt", type=float, default=0.02)
    parser.add_argument("--skip-unposed-images", action="store_true")
    parser.add_argument("--positive-distance", type=float, default=5.0)
    parser.add_argument("--positive-yaw-degrees", type=float, default=30.0)
    parser.add_argument("--min-time-separation", type=float, default=30.0)
    parser.add_argument("--gt-sample-period", type=float, default=1.0)
    parser.add_argument(
        "--recall-tolerance",
        type=float,
        default=0.0,
        help="seconds a detection may lie from a GT loop at both endpoints and still credit it; "
        "0 = --gt-sample-period (the paper's SLAM evaluation uses 5)",
    )
    parser.add_argument("--temporal-match-tolerance", type=float, default=5.0)
    parser.add_argument("--threshold-count", type=int, default=40)
    parser.add_argument(
        "--databases",
        nargs="+",
        choices=("inter", "intra"),
        default=["inter", "intra"],
        help="Reference databases to evaluate; both are needed for the pooled 'all' scope",
    )
    parser.add_argument(
        "--implementation",
        choices=("python", "tensorrt"),
        default="python",
        help="python: the official CaseVPR code; tensorrt: the C++ port (casevpr_seq2frame_example)",
    )
    parser.add_argument(
        "--n-seq",
        type=int,
        default=0,
        help="tensorrt: spread the CaseNet window over this many retained images and write the rows at this "
        "n_seq; 0 = CaseVPR's own window of consecutive images (rows at n_seq=0)",
    )
    parser.add_argument(
        "--group-queries",
        action="store_true",
        help="with --n-seq: run CaseNet once per non-overlapping group of n_seq images (5 images inside it) "
        "and query once per group (evaluation mode seq2frame-group)",
    )
    parser.add_argument(
        "--decision-variants",
        action="store_true",
        help="with --group-queries: score seq2frame's best or all candidates, ranked by path score or sequence "
        "similarity (four PR CSVs, not merged)",
    )
    parser.add_argument(
        "--report-pair",
        choices=("last", "path-best"),
        default="last",
        help="tensorrt with --n-seq: last = CaseVPR's pair at the query's last frame; path-best = the AdaptSeq-V2 "
        "path's pair with the smallest cosine distance, so both ends can move (mode suffix -path-best)",
    )
    parser.add_argument(
        "--network",
        choices=("casevpr", "jist"),
        default="casevpr",
        help="tensorrt with --group-queries: jist runs the per-group back-end on JIST descriptors (method JIST)",
    )
    parser.add_argument(
        "--jist-engine",
        type=Path,
        default=Path("onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine"),
        help="--network jist: JIST engine with a frame_descriptors output",
    )
    parser.add_argument("--casevpr-root", type=Path, default=Path("thirdparty/CaseVPR"))
    parser.add_argument("--checkpoint", type=Path, default=Path("onnx_model/casevpr_322.pth"))
    parser.add_argument("--model", default="hvpr_casevpr_322", help="CaseVPR hvpr_encoders entry")
    parser.add_argument("--backend", default="seq_desc_adaptseq_v2", help="CaseVPR sequence back-end")
    parser.add_argument(
        "--executable",
        type=Path,
        default=Path("build/examples/jist_mixvpr_recall_example"),
        help="Benchmark executable used to score the detections",
    )
    parser.add_argument(
        "--casevpr-executable",
        type=Path,
        default=Path("build/examples/casevpr_seq2frame_example"),
        help="tensorrt: the C++ CaseVPR executable",
    )
    parser.add_argument(
        "--backbone-engine",
        type=Path,
        default=Path("onnx_model/trt/casevpr_322_backbone_fp16.engine"),
        help="tensorrt: CaseNet backbone engine (python/convert_casevpr_to_tensorrt.py)",
    )
    parser.add_argument(
        "--encoder-engine",
        type=Path,
        default=Path("onnx_model/trt/casevpr_322_encoder_fp32.engine"),
        help="tensorrt: CaseNet sequence encoder engine",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="default: output/casevpr_seq2frame (python) or output/casevpr_seq2frame_trt (tensorrt)",
    )
    parser.add_argument(
        "--merge-into",
        type=Path,
        help="Consolidated PR CSV (for example output/jist_mixvpr_pr/pr_sweep_results.csv) whose CaseVPR rows "
        "are replaced by this run",
    )
    parser.add_argument("--max-frames", type=int, default=0, help="Limit frames per dataset for testing; 0 = all")
    parser.add_argument(
        "--recompute-reference",
        action="store_true",
        help="Rerun CaseVPR's first loop even when its reference checkpoint exists",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Reuse <output-dir>/casevpr_detections.csv and only rerun scoring and merging",
    )
    args = parser.parse_args()
    if args.n_skip <= 0 or args.threshold_count < 2 or args.max_frames < 0:
        parser.error("--n-skip and --threshold-count must be positive and --max-frames non-negative")
    if args.recall_tolerance < 0.0:
        parser.error("--recall-tolerance must be non-negative")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("--datasets must be unique")
    if args.implementation == "tensorrt" and args.recompute_reference:
        parser.error("--recompute-reference only applies to --implementation python")
    if args.n_seq != 0 and (args.implementation != "tensorrt" or args.n_seq < 5):
        parser.error("--n-seq needs --implementation tensorrt and must be 0 or at least 5 (the CaseNet window)")
    if args.group_queries and args.n_seq == 0:
        parser.error("--group-queries needs --n-seq")
    if args.report_pair != "last" and (args.implementation != "tensorrt" or args.n_seq == 0):
        parser.error("--report-pair path-best needs --implementation tensorrt and --n-seq")
    if args.network == "jist" and not args.group_queries:
        parser.error("--network jist needs --implementation tensorrt and --group-queries")
    if args.decision_variants and (not args.group_queries or args.merge_into):
        parser.error("--decision-variants needs --group-queries and does not merge")
    if args.output_dir is None:
        suffix = "_trt" if args.implementation == "tensorrt" else ""
        args.output_dir = Path(f"output/casevpr_seq2frame{suffix}")
    return args


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


# ---------------------------------------------------------------------------
# Frame selection, matching jist_mixvpr_recall_example.
# ---------------------------------------------------------------------------


def image_timestamp_seconds(path: Path) -> float:
    stem = path.stem
    value = int(stem) if stem.isdigit() else float(stem)
    return value * 1.0e-9 if value > 1.0e12 else float(value)


def read_poses(path: Path) -> list[Pose]:
    poses = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 8:
                continue
            try:
                values = [float(field) for field in fields[:8]]
            except ValueError:
                continue
            poses.append(Pose(values[0], values[1], values[2], values[3]))
    if not poses:
        raise RuntimeError(f"Pose file has no valid rows: {path}")
    poses.sort(key=lambda pose: pose.timestamp)
    return poses


def nearest_pose(poses: list[Pose], timestamps: list[float], timestamp: float) -> tuple[Pose, float]:
    index = bisect.bisect_left(timestamps, timestamp)
    best = poses[index] if index < len(poses) else None
    if index > 0:
        previous = poses[index - 1]
        if best is None or abs(previous.timestamp - timestamp) < abs(best.timestamp - timestamp):
            best = previous
    return best, best.timestamp - timestamp


def select_frames(args: argparse.Namespace, name: str) -> list[Frame]:
    image_dir = args.dataset_root / f"{name}_images" / "camera_left_image_raw"
    if not image_dir.is_dir():
        raise RuntimeError(f"Image directory does not exist: {image_dir}")
    images = sorted(
        (path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name,
    )
    if not images:
        raise RuntimeError(f"No images found in: {image_dir}")
    poses = read_poses(args.dataset_root / f"{name}.txt")
    pose_times = [pose.timestamp for pose in poses]

    aligned = []
    for image in images:
        timestamp = image_timestamp_seconds(image)
        pose, dt = nearest_pose(poses, pose_times, timestamp)
        if args.skip_unposed_images and abs(dt) > args.pose_max_dt:
            continue
        aligned.append((image, timestamp, pose, dt))

    frames = []
    for image, timestamp, pose, dt in aligned[:: args.n_skip]:
        if abs(dt) > args.pose_max_dt:
            raise RuntimeError(
                f"Nearest pose is {dt} s from image {image}, exceeding --pose-max-dt; "
                "pass --skip-unposed-images to discard such images"
            )
        if "," in str(image):
            raise RuntimeError(f"Image paths must not contain commas: {image}")
        frames.append(Frame(image, timestamp, pose))
    if args.max_frames:
        frames = frames[: args.max_frames]
    return frames


def casevpr_dataset_name(name: str, frames: list[Frame], args: argparse.Namespace) -> str:
    """Name used for CaseVPR's checkpoint and feature caches; changes with the frame selection."""
    digest = hashlib.sha1()
    digest.update(args.model.encode())
    for frame in frames:
        digest.update(str(frame.image.resolve()).encode())
        digest.update(b"\n")
    return f"xfeatbench_{name}_{digest.hexdigest()[:10]}"


# ---------------------------------------------------------------------------
# CaseVPR.
# ---------------------------------------------------------------------------


def import_casevpr(args: argparse.Namespace):
    casevpr_root = project_path(args.casevpr_root).resolve()
    if not (casevpr_root / "src" / "casevpr" / "loop_detector.py").is_file():
        raise RuntimeError(
            f"CaseVPR sources not found at {casevpr_root}; run git submodule update --init thirdparty/CaseVPR"
        )
    for path in (casevpr_root / "src", casevpr_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    import casevpr.loop_detector as loop_detector
    from scripts.configs.model_configs import hvpr_encoders

    if args.model not in hvpr_encoders:
        raise RuntimeError(f"Unknown CaseVPR hvpr encoder {args.model!r}; known: {sorted(hvpr_encoders)}")
    checkpoint = project_path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise RuntimeError(f"CaseVPR checkpoint is not readable: {checkpoint}")
    # CaseVPR silently keeps random weights when ckpt_path is missing, so point it
    # at the verified absolute path; model_configs joins relative paths to its root.
    hvpr_encoders[args.model]["ckpt_path"] = str(checkpoint)
    return loop_detector, casevpr_root


def verify_loaded_weights(loop_detector_instance, checkpoint: Path) -> None:
    import torch

    reference = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    loaded = loop_detector_instance.seq_encoder.hvpr_model.state_dict()
    if set(reference) != set(loaded):
        raise RuntimeError("CaseVPR model parameters do not match the checkpoint keys")
    for key in ("pool.encoder.layers.0.linear1.weight", "encoder.blocks.11.adapter.D_fc2.weight"):
        if not torch.equal(reference[key], loaded[key].cpu()):
            raise RuntimeError(f"CaseVPR parameter {key} was not loaded from {checkpoint}")


def make_time_excluded_backend(base):
    """CaseVPR's back-end with the online-mode exclusion widened to a time window.

    Only the single-traversal search changes: sequence retrieval and AdaptSeq-V2
    see database images that are at least ``min_time_separation`` seconds older
    than the query, in addition to CaseVPR's own most-recent-3*ds exclusion.
    The difference matrix is still updated on every frame exactly as upstream.

    The row limit is passed to AdaptSeq-V2 as ``search_range``. Upstream leaves
    it at None in online mode, and seqBackEnd.__getMatches then returns None
    instead of dispatching, so the unmodified online mode crashes on its first
    search with this back-end.
    """
    import faiss
    import numpy as np

    class TimeExcludedSeqBackEnd(base):
        frame_times: list[float] = []
        min_time_separation = 30.0

        def _row_time(self, row):
            return self.frame_times[int(self.timestamps[row]) - 1]

        def _seqBackEnd__searchSeqDesc(self):
            self._skip_search = True
            if self.fix_search_range or self.seq_vectors is None:
                raise RuntimeError("TimeExcludedSeqBackEnd only supports CaseVPR's online single-traversal mode")
            query_time = self.frame_times[int(self.timestamps[-1]) - 1]
            row_count = len(self.vectors_database)
            row_times = [self._row_time(row) for row in range(row_count)]
            eligible_rows = bisect.bisect_right(row_times, query_time - self.min_time_separation)
            eligible_rows = min(eligible_rows, row_count - self.matching_ds)
            official_sequence_limit = len(self.seq_vectors) - 3 * self.matching_ds
            eligible_sequences = 0
            while (
                eligible_sequences < official_sequence_limit
                and self.seqID_to_imgID[eligible_sequences] < eligible_rows
            ):
                eligible_sequences += 1
            # Same minimum matrix size as seqBackEnd.isDready(), applied to the searchable rows.
            minimum_rows = self.stp_gap * self.matching_K + self.matching_ds * 2 + 14
            if eligible_rows <= minimum_rows or eligible_sequences < self.matching_K:
                self.retrieved_img_indices_seq = None
                return "NO LOOP DETECTED!", None, False

            self._skip_search = False
            self._eligible_rows = eligible_rows
            index = faiss.IndexFlatL2(self.seq_vectors[0].shape[0])
            index.add(np.array(self.seq_vectors[:eligible_sequences]))
            _, prediction = index.search(self.seq_vectors[-1][np.newaxis, :], self.matching_K)
            retrieved_img_idx = self.seqID_to_imgID[prediction[0, 0]]
            retrieved_id = self.timestamps[retrieved_img_idx]
            self.possible_blocks = []
            self.retrieved_img_indices_seq = []
            for sequence in prediction[0]:
                block_end = min(self.seqID_to_imgID[sequence] + self.stp_gap // 2 + 1, eligible_rows - 1)
                block_start = max(self.seqID_to_imgID[sequence] - self.frontend_seqlen - self.stp_gap // 2 + 1, 0)
                self.possible_blocks.append([block_start, block_end])
                self.retrieved_img_indices_seq.append(self.seqID_to_imgID[sequence])
            return retrieved_id, retrieved_img_idx, False

        def _seqBackEnd__searchImgDesc(self):
            if self._skip_search:
                if self.D is None:
                    self.D = self._seqBackEnd__getDifferenceMatrix(self.vectors_cache, self.vectors_database)
                else:
                    self.D = self._seqBackEnd__updateDifferenceMatrix(
                        self.vectors_cache, self.vectors_database, replace_mode=self.replace_mode
                    )
                self.DD = self.D
                return "NO LOOP DETECTED!", False
            # With fix_search_range False, search_range is only read by the
            # matching code, not by the difference-matrix update.
            saved = self.search_range
            self.search_range = self._eligible_rows
            try:
                return base._seqBackEnd__searchImgDesc(self)
            finally:
                self.search_range = saved

    return TimeExcludedSeqBackEnd


def read_image(path: Path):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image


def backend_params(args: argparse.Namespace, backend_name: str, search_nonkeyframe: bool) -> dict:
    params = dict(OFFICIAL_BACKEND_PARAMS)
    params["backend_name"] = backend_name
    params["seq_gt"] = False
    params["search_nonkeyframe"] = search_nonkeyframe
    # Only used for CaseVPR's own TP/FP log; the benchmark applies its own GT.
    params["positive_dist"] = max(1, int(round(args.positive_distance)))
    return params


def free_gpu_memory() -> None:
    """Return memory of the previous LoopDetector (each one loads its own CaseNet)."""
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def progress(label: str, index: int, total: int, start: float) -> None:
    if (index + 1) % 250 == 0 or index + 1 == total:
        rate = (index + 1) / max(time.monotonic() - start, 1e-9)
        print(f"    {label}: {index + 1}/{total} ({rate:.1f} frames/s)", flush=True)


class CaseVprRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.loop_detector, self.casevpr_root = import_casevpr(args)
        self.checkpoint = project_path(args.checkpoint).resolve()
        self.weights_verified = False
        self.matching_ds = int(OFFICIAL_BACKEND_PARAMS["ds"])

    def _check_weights(self, instance) -> None:
        if not self.weights_verified:
            verify_loaded_weights(instance, self.checkpoint)
            self.weights_verified = True

    def _reference_checkpoint(self, casevpr_name: str) -> Path:
        dist = str(OFFICIAL_BACKEND_PARAMS["dist_cos_thres"]).replace(".", "")
        return self.casevpr_root / "output" / "ckpts" / f"{self.args.model}-distcos{dist}-{casevpr_name}.pkl"

    def first_loop(self, casevpr_name: str, frames: list[Frame]) -> None:
        """CaseVPR scripts/eval.py first loop: log the reference traversal and save its checkpoint."""
        checkpoint = self._reference_checkpoint(casevpr_name)
        if checkpoint.is_file() and not self.args.recompute_reference:
            print(f"  Reference checkpoint exists: {checkpoint.name}", flush=True)
            return
        backend = "seq_desc" if "seq_desc" in self.args.backend else "seqslam"
        instance = self.loop_detector.LoopDetector(
            casevpr_name,
            casevpr_name,
            True,
            model_name=self.args.model,
            seqbackend_params=backend_params(self.args, backend, False),
            save_feature_cache=True,
            debug=False,
            save_result_every_frame=False,
            showConsole=False,
            only_log_vectors=True,
        )
        self._check_weights(instance)
        start = time.monotonic()
        for index, frame in enumerate(frames):
            instance.callback(read_image(frame.image), (frame.pose.x, frame.pose.y))
            progress("reference loop", index, len(frames), start)
        instance.saveResult()
        instance.saveSeqCheckpoint()
        del instance
        free_gpu_memory()

    def _search(self, instance, frames: list[Frame], label: str, use_cache: bool):
        """Feed frames to a LoopDetector and collect (query index, reference index, tf_value)."""
        matches = []
        start = time.monotonic()
        for index, frame in enumerate(frames):
            retrieved_id, _ = instance.callback(
                read_image(frame.image), (frame.pose.x, frame.pose.y), use_cache=use_cache
            )
            if retrieved_id not in NO_DETECTION_IDS:
                backend = instance.seq_backend
                row = int(backend.retrieved_seq_indices[0][-1])
                if backend.timestamps[row] != retrieved_id:
                    raise RuntimeError("CaseVPR retrieved id does not match its retrieved database row")
                tf_value = float(backend.score.min())
                matches.append((index, int(retrieved_id) - 1, tf_value))
            progress(label, index, len(frames), start)
        return matches

    def second_loop(self, reference_name: str, query_name: str, query_frames: list[Frame]):
        """CaseVPR scripts/eval.py second loop with seperate_ds=True."""
        instance = self.loop_detector.LoopDetector(
            reference_name,
            query_name,
            False,
            model_name=self.args.model,
            seqbackend_params=backend_params(self.args, self.args.backend, True),
            save_seq=False,
            test_name="xfeatbench",
            seperate_ds=True,
            debug=False,
            save_retrieval=False,
            save_feature_cache=True,
            save_result_every_frame=False,
            showConsole=False,
        )
        self._check_weights(instance)
        matches = self._search(instance, query_frames, "query loop", use_cache=True)
        instance.saveResult()
        del instance
        free_gpu_memory()
        return matches

    def online_loop(self, casevpr_name: str, frames: list[Frame]):
        """LoopDetector's single-traversal mode with the time-based exclusion window."""
        base = self.loop_detector.seqBackEnd
        excluded = make_time_excluded_backend(base)
        self.loop_detector.seqBackEnd = excluded
        try:
            instance = self.loop_detector.LoopDetector(
                casevpr_name,
                casevpr_name,
                True,
                model_name=self.args.model,
                seqbackend_params=backend_params(self.args, self.args.backend, True),
                save_feature_cache=True,
                debug=False,
                save_result_every_frame=False,
                showConsole=False,
                only_log_vectors=False,
            )
        finally:
            self.loop_detector.seqBackEnd = base
        if not isinstance(instance.seq_backend, excluded):
            raise RuntimeError("Failed to install the time-excluded CaseVPR back-end")
        instance.seq_backend.frame_times = [frame.timestamp for frame in frames]
        instance.seq_backend.min_time_separation = self.args.min_time_separation
        self._check_weights(instance)
        # Reuses features cached when this dataset was a query traversal.
        matches = self._search(instance, frames, "online loop", use_cache=True)
        del instance
        free_gpu_memory()
        return matches

    def score(self, tf_value: float) -> float:
        # AdaptSeq-V2 sums ds cosine distances along the matched path (lower is better);
        # report the mean cosine similarity along that path instead.
        return 1.0 - tf_value / self.matching_ds


# ---------------------------------------------------------------------------
# Detections, scoring and merging.
# ---------------------------------------------------------------------------


DETECTION_FIELDS = [
    "database",
    "first_dataset",
    "second_dataset",
    "first_image",
    "second_image",
    "tf_value",
    "score",
]


def write_detections(path: Path, detections: list[Detection]) -> None:
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(DETECTION_FIELDS)
        for detection in detections:
            writer.writerow(
                [
                    detection.database,
                    detection.first_dataset,
                    detection.second_dataset,
                    detection.first_image,
                    detection.second_image,
                    f"{detection.tf_value:.9g}",
                    f"{detection.score:.9g}",
                ]
            )


def run_detection(args: argparse.Namespace, detections_path: Path) -> None:
    runner = CaseVprRunner(args)
    frames = {}
    names = {}
    print("Frame selection (same rules as jist_mixvpr_recall_example)", flush=True)
    for name in args.datasets:
        frames[name] = select_frames(args, name)
        names[name] = casevpr_dataset_name(name, frames[name], args)
        print(f"  {name:<12} {len(frames[name]):6d} frames  -> CaseVPR dataset {names[name]}", flush=True)

    detections: list[Detection] = []
    start = time.monotonic()
    if "inter" in args.databases:
        for first_index, reference in enumerate(args.datasets):
            for query in args.datasets[first_index + 1 :]:
                print(f"\n[inter] reference {reference} <- query {query}", flush=True)
                runner.first_loop(names[reference], frames[reference])
                for query_index, reference_index, tf_value in runner.second_loop(
                    names[reference], names[query], frames[query]
                ):
                    detections.append(
                        Detection(
                            "inter",
                            reference,
                            query,
                            frames[reference][reference_index].image,
                            frames[query][query_index].image,
                            tf_value,
                            runner.score(tf_value),
                        )
                    )
    if "intra" in args.databases:
        for name in args.datasets:
            print(f"\n[intra] online loop over {name}", flush=True)
            for query_index, reference_index, tf_value in runner.online_loop(names[name], frames[name]):
                reference_frame = frames[name][reference_index]
                query_frame = frames[name][query_index]
                if query_frame.timestamp - reference_frame.timestamp < args.min_time_separation:
                    raise RuntimeError("Time-excluded CaseVPR search returned a match inside the exclusion window")
                detections.append(
                    Detection(
                        "intra",
                        name,
                        name,
                        reference_frame.image,
                        query_frame.image,
                        tf_value,
                        runner.score(tf_value),
                    )
                )
    if not detections:
        raise RuntimeError("CaseVPR produced no detections")
    write_detections(detections_path, detections)
    print(
        f"\nWrote {len(detections)} CaseVPR detections to {detections_path} "
        f"({time.monotonic() - start:.0f} s)",
        flush=True,
    )


def run_tensorrt_detection(args: argparse.Namespace, detections_path: Path, output_dir: Path) -> None:
    """Write the detections CSV with the C++ port; it applies the same frame selection."""
    executable = project_path(args.casevpr_executable)
    if not executable.is_file():
        raise SystemExit(f"CaseVPR executable not found: {executable} (build with TensorRT available)")
    command = [
        str(executable),
        "--dataset-root",
        str(args.dataset_root),
        "--datasets",
        *args.datasets,
        "--databases",
        *args.databases,
        "--n-skip",
        str(args.n_skip),
        "--pose-max-dt",
        str(args.pose_max_dt),
        "--max-frames",
        str(args.max_frames),
        "--min-time-separation",
        str(args.min_time_separation),
        "--backbone-engine",
        str(project_path(args.backbone_engine)),
        "--encoder-engine",
        str(project_path(args.encoder_engine)),
        # Descriptors are reused while the frame selection and engines are unchanged.
        "--descriptor-cache-dir",
        str(output_dir / "descriptors"),
        "--output",
        str(detections_path),
        "--n-seq",
        str(args.n_seq),
    ]
    if args.skip_unposed_images:
        command.append("--skip-unposed-images")
    if args.group_queries:
        command.append("--group-queries")
    if args.decision_variants:
        command.append("--all-candidates")
    command.extend(["--network", args.network, "--jist-engine", str(project_path(args.jist_engine))])
    command.extend(["--report-pair", args.report_pair])
    process = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if process.returncode != 0:
        raise RuntimeError(f"{executable.name} failed with exit code {process.returncode}")


def file_suffix(args: argparse.Namespace) -> str:
    suffix = f"_nseq{args.n_seq}" if args.n_seq else ""
    return (suffix + ("_group" if args.group_queries else "") + ("_jist" if args.network == "jist" else "")
            + ("_pathbest" if args.report_pair == "path-best" else ""))


def method_name(args: argparse.Namespace) -> str:
    return "JIST" if args.network == "jist" else "CaseVPR"


def evaluation_mode(args: argparse.Namespace) -> str:
    mode = "seq2frame-group" if args.group_queries else "seq2frame"
    return mode + ("-path-best" if args.report_pair == "path-best" else "")


def score_detections(
    args: argparse.Namespace,
    detections_path: Path,
    output_dir: Path,
    mode: str | None = None,
    suffix: str | None = None,
) -> Path:
    mode = mode or evaluation_mode(args)
    suffix = file_suffix(args) if suffix is None else suffix
    pr_path = output_dir / f"pr_casevpr_seq2frame{suffix}.csv"
    log_path = output_dir / f"pr_casevpr_seq2frame{suffix}.log"
    command = [
        str(project_path(args.executable)),
        "--dataset-root",
        str(args.dataset_root),
        "--datasets",
        *args.datasets,
        "--n-skip",
        str(args.n_skip),
        # Only written to the PR rows; scoring is per detection.
        "--n-seq",
        str(args.n_seq),
        "--positive-distance",
        str(args.positive_distance),
        "--positive-yaw-degrees",
        str(args.positive_yaw_degrees),
        "--min-time-separation",
        str(args.min_time_separation),
        "--gt-sample-period",
        str(args.gt_sample_period),
        "--recall-tolerance",
        str(args.recall_tolerance),
        "--temporal-match-tolerance",
        str(args.temporal_match_tolerance),
        "--pose-max-dt",
        str(args.pose_max_dt),
        "--pr-threshold-count",
        str(args.threshold_count),
        "--external-detections-csv",
        str(detections_path),
        "--external-method",
        method_name(args),
        "--external-evaluation-mode",
        mode,
        "--pr-curve-csv",
        str(pr_path),
        "--gt-loops-csv",
        str(output_dir / "ground_truth_loops.csv"),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    print(log_path.read_text(encoding="utf-8", errors="replace"), end="", flush=True)
    if process.returncode != 0:
        raise RuntimeError(f"Scoring failed with exit code {process.returncode}; see {log_path}")
    return pr_path


def merge(pr_path: Path, consolidated: Path, ground_truth: Path, n_seq: int, method: str, mode: str) -> None:
    # The consolidated sweep keeps the GT loops it was scored against next to
    # it; equal denominators alone would not prove the same GT set.
    sweep_ground_truth = consolidated.parent / "ground_truth_loops.csv"
    if sweep_ground_truth.is_file() and sweep_ground_truth.read_bytes() != ground_truth.read_bytes():
        raise RuntimeError(
            f"{ground_truth} differs from {sweep_ground_truth}; run CaseVPR with the same "
            "datasets, --n-skip, pose and GT options as the consolidated sweep"
        )
    with pr_path.open(newline="", encoding="utf-8") as source:
        new_rows = list(csv.DictReader(source))
    with consolidated.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        rows = [
            row
            for row in reader
            if (row["method"], int(row["n_seq"]), row["evaluation_mode"]) != (method, n_seq, mode)
        ]
    if fieldnames != list(new_rows[0]):
        raise RuntimeError(
            f"{consolidated} has columns {fieldnames}, which differ from the CaseVPR rows; "
            "rerun the consolidated sweep with the current benchmark first"
        )
    gt_counts = {
        (row["evaluation_scope"], row["ground_truth_loops"]) for row in rows
    } | {(row["evaluation_scope"], row["ground_truth_loops"]) for row in new_rows}
    if len({scope for scope, _ in gt_counts}) != len(gt_counts):
        raise RuntimeError(f"GT denominators differ between {consolidated} and {pr_path}")
    rows.extend(new_rows)
    rows.sort(
        key=lambda row: (
            int(row["n_seq"]),
            row["method"],
            row["evaluation_mode"],
            row["evaluation_scope"],
            -float(row["threshold"]),
        )
    )
    temporary = consolidated.with_suffix(consolidated.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, consolidated)
    print(f"Merged {len(new_rows)} {method} {mode} rows (n_seq={n_seq}) into {consolidated}", flush=True)


def summarize(pr_path: Path, n_seq: int, method: str, mode: str) -> None:
    with pr_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    print(f"\n{method} {mode} summary (n_seq={n_seq})")
    for scope in ("all", "intra", "inter"):
        scoped = [row for row in rows if row["evaluation_scope"] == scope]
        f1 = [float(row["f1"]) for row in scoped if math.isfinite(float(row["f1"]))]
        recall_at_precision = [
            float(row["recall"])
            for row in scoped
            if math.isfinite(float(row["precision"])) and float(row["precision"]) >= 0.95
        ]
        print(
            f"  {scope:<5}  GT loops {scoped[0]['ground_truth_loops']:>6}  "
            f"max F1 {max(f1, default=float('nan')):.3f}  "
            f"max recall {max(float(row['recall']) for row in scoped):.3f}  "
            f"recall@P>=0.95 {max(recall_at_precision, default=0.0):.3f}"
        )


# --decision-variants: (candidates kept, score ranked by, mode and file suffix).
DECISION_VARIANTS = (
    ("best", "path", ""),
    ("best", "sequence", "-seqscore"),
    ("all", "path", "-all"),
    ("all", "sequence", "-all-seqscore"),
)


def derive_variant(candidates_path: Path, detections_path: Path, keep: str, score: str) -> int:
    """Write one decision variant of a --all-candidates CSV as a plain detections CSV."""
    columns = ["database", "first_dataset", "second_dataset", "first_image", "second_image", "tf_value", "score"]
    count = 0
    with candidates_path.open(newline="", encoding="utf-8") as source, detections_path.open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(columns)
        for row in csv.DictReader(source):
            if keep == "best" and row["best"] != "1":
                continue
            values = [row[column] for column in columns]
            if score == "sequence":
                values[-1] = row["sequence_similarity"]
            writer.writerow(values)
            count += 1
    return count


def run_decision_variants(args: argparse.Namespace, output_dir: Path) -> None:
    candidates_path = output_dir / f"casevpr_candidates{file_suffix(args)}.csv"
    if args.score_only:
        if not candidates_path.is_file():
            raise SystemExit(f"--score-only needs {candidates_path}")
    else:
        run_tensorrt_detection(args, candidates_path, output_dir)
    for keep, score, mode_suffix in DECISION_VARIANTS:
        mode = evaluation_mode(args) + mode_suffix
        suffix = file_suffix(args) + mode_suffix.replace("-", "_")
        detections_path = output_dir / f"casevpr_detections{suffix}.csv"
        count = derive_variant(candidates_path, detections_path, keep, score)
        print(f"{mode}: {count} detections ({keep} candidates, {score} score)", flush=True)
        pr_path = score_detections(args, detections_path, output_dir, mode=mode, suffix=suffix)
        summarize(pr_path, args.n_seq, method_name(args), mode)


def main() -> None:
    args = parse_args()
    args.dataset_root = args.dataset_root.resolve()
    output_dir = project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detections_path = output_dir / f"casevpr_detections{file_suffix(args)}.csv"
    if not project_path(args.executable).is_file():
        raise SystemExit(f"Benchmark executable not found: {project_path(args.executable)}")
    if args.decision_variants:
        run_decision_variants(args, output_dir)
        return

    if args.score_only:
        if not detections_path.is_file():
            raise SystemExit(f"--score-only needs {detections_path}")
    elif args.implementation == "tensorrt":
        run_tensorrt_detection(args, detections_path, output_dir)
    else:
        run_detection(args, detections_path)
    pr_path = score_detections(args, detections_path, output_dir)
    summarize(pr_path, args.n_seq, method_name(args), evaluation_mode(args))
    if args.merge_into:
        consolidated = project_path(args.merge_into)
        backup = consolidated.with_suffix(consolidated.suffix + ".bak")
        shutil.copyfile(consolidated, backup)
        merge(
            pr_path,
            consolidated,
            output_dir / "ground_truth_loops.csv",
            args.n_seq,
            method_name(args),
            evaluation_mode(args),
        )


if __name__ == "__main__":
    main()
