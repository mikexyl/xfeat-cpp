#!/usr/bin/env python3
"""Run the original GPU/OpenGV verifier in small batches. Never skip a failed pair."""
import argparse
import csv
import signal
import subprocess

from eval_frame_choices import OUT, OP, LENGTHS, REPLAY, choices, pair, replay_key

BATCH = OUT / "batches"
SIZE = 4000


def replay(header, rows, name, resume):
    source = BATCH / f"pairs_{name}.csv"
    target = BATCH / f"verified_{name}.csv"
    log = BATCH / f"replay_{name}.log"
    content = header + "".join(rows)
    if resume and target.exists() and source.exists() and source.read_text() == content:
        data = target.read_text().splitlines(keepends=True)
        if len(data) == 1 + len(rows):
            print(f"Reusing batch {name}", flush=True)
            return data

    source.write_text(content)
    with log.open("w") as f:
        result = subprocess.run([
            "build/examples/lcd_pnp_verification_example", "--frames-dir", str(REPLAY),
            "--pairs", str(source), "--output", str(target), "--lighterglue-engine",
            "onnx_model/lg_320x224_dyn_min1_fp16.engine", "--max-stamp-offset", "0.001",
            "--ransac", "opengv", "--threads", "12"],
            stdout=f, stderr=subprocess.STDOUT)
    if result.returncode == -signal.SIGSEGV and len(rows) > 1:
        print(f"Splitting {name} ({len(rows)} pairs) after verifier crash", flush=True)
        mid = len(rows) // 2
        left = replay(header, rows[:mid], name + "a", resume)
        right = replay(header, rows[mid:], name + "b", resume)
        return left + right[1:]
    result.check_returncode()
    print(name, log.read_text().strip().splitlines()[-1], flush=True)
    data = target.read_text().splitlines(keepends=True)
    if len(data) != 1 + len(rows):
        raise ValueError(f"Incomplete batch {name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse complete batches with matching input files")
    args = parser.parse_args()
    BATCH.mkdir(exist_ok=True)
    priority = {pair(r, p) for n in LENGTHS for r in choices("replay", n)
                if float(r["sequence_score"]) >= OP for p in ("middle", "rank2")}
    header, *data = (OUT / "pairs.csv").read_text().splitlines(keepends=True)
    operating, rest = [], []
    for line, row in zip(data, csv.DictReader([header] + data)):
        (operating if replay_key(row) in priority else rest).append(line)
    output = replay(header, operating, "op", args.resume)
    for i in range(0, len(rest), SIZE):
        output.extend(replay(header, rest[i:i + SIZE], str(i // SIZE), args.resume)[1:])
    if len(output) != len(data) + 1:
        raise ValueError("Replay output has missing or extra rows")
    (OUT / "verified.csv").write_text("".join(output))


if __name__ == "__main__":
    main()
