#!/usr/bin/env python3
"""Convert a Megatron/MoC console log into a per-iteration CSV.

Extracts the metrics emitted by ``megatron.training.training_log``. Fields
that are not present in a given log are left empty.
"""
import csv
import os
import re
import sys

COLUMNS = [
    "epoch", "step", "loss", "acc", "compute_time", "diff_capture_time",
    "train_time", "diff_save_time", "tick_time", "base_time",
    "checkpoint_time", "gc_time", "total_time",
]


def _get(pattern, line, default=""):
    match = re.search(pattern, line)
    return match.group(1) if match else default


def parse_line(line):
    if "iteration" not in line or "consumed samples" not in line:
        return None
    step = _get(r"iteration\s+(\d+)/\s*\d+", line)
    if not step:
        return None
    return {
        "epoch": "",
        "step": step,
        "loss": _get(r"lm loss:\s*([\d.Ee+-]+)", line),
        "acc": _get(r"acc:\s*([\d.Ee+-]+)", line),
        "compute_time": _get(r"compute_time:\s*([\d.Ee+-]+)", line),
        "diff_capture_time": _get(r"diff_capture_time:\s*([\d.Ee+-]+)", line),
        "train_time": _get(r"train_time:\s*([\d.Ee+-]+)", line),
        "diff_save_time": _get(r"diff_save_time:\s*([\d.Ee+-]+)", line),
        "tick_time": _get(r"tick_time:\s*([\d.Ee+-]+)", line),
        "base_time": _get(r"base_time:\s*([\d.Ee+-]+)", line),
        "checkpoint_time": _get(r"checkpoint_time:\s*([\d.Ee+-]+)", line),
        "gc_time": _get(r"gc_time:\s*([\d.Ee+-]+)", line),
        "total_time": _get(r"total_time:\s*([\d.Ee+-]+)", line),
    }


def parse_log(path):
    rows = []
    with open(path, "r", errors="replace") as handle:
        for line in handle:
            row = parse_line(line)
            if row is not None:
                rows.append(row)
    return rows


def main():
    if len(sys.argv) < 2:
        print("usage: log_to_csv.py <logfile> [outdir]")
        sys.exit(1)
    logpath = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(logpath)
    os.makedirs(outdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(logpath))[0]
    outpath = os.path.join(outdir, base + ".csv")
    rows = parse_log(logpath)
    if not rows:
        print("no iteration rows found")
        sys.exit(1)
    with open(outpath, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(outpath)


if __name__ == "__main__":
    main()
