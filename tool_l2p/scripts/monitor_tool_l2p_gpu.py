#!/usr/bin/env python3
"""Record per-epoch, per-process GPU memory for a running L2P-Tool job.

This is intentionally independent of the training process.  It is also the
audit fallback for runs started with accelerate 1.13, whose ``reduce`` helper
silently sums values when given the unsupported reduction name ``max``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path


EPOCH_RE = re.compile(r"EPOCH (base|task1|task2|task3) (\d+)/\d+")
TRAIN_RE = re.compile(r"TRAIN (base|task1|task2|task3): source=")


def read_position(log_path: Path) -> tuple[str | None, int | None, set[tuple[str, int]]]:
    text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    completed = {(m.group(1), int(m.group(2))) for m in EPOCH_RE.finditer(text)}
    starts = list(TRAIN_RE.finditer(text))
    if not starts:
        return None, None, completed
    stage = starts[-1].group(1)
    stage_completed = [epoch for found_stage, epoch in completed if found_stage == stage]
    return stage, (max(stage_completed, default=0) + 1), completed


def process_memory_mib(pids: set[int]) -> dict[str, int]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory,gpu_uuid",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(command, text=True)
    result: dict[str, int] = {}
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            continue
        try:
            pid, memory = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        if pid in pids:
            result[fields[2]] = memory
    return result


def discover_rank_pids(run_dir: Path) -> set[int]:
    """Find only Accelerate workers for this run, excluding its launcher."""
    result: set[int] = set()
    for process_dir in Path("/proc").glob("[0-9]*"):
        try:
            command = (process_dir / "cmdline").read_bytes().replace(b"\0", b" ")
            environment = (process_dir / "environ").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if (
            b"run_tool_l2p.py" in command
            and (b"train-all" in command or b"train-incremental" in command)
            and str(run_dir).encode() in command
            and any(value.startswith(b"LOCAL_RANK=") for value in environment)
        ):
            result.add(int(process_dir.name))
    return result


def write_snapshot(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    processes = parser.add_mutually_exclusive_group(required=True)
    processes.add_argument("--pids", type=int, nargs="+")
    processes.add_argument("--discover-run-workers", action="store_true")
    parser.add_argument("--expected-workers", type=int, default=2)
    parser.add_argument("--discovery-timeout", type=float, default=3600.0)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    args.run_dir = args.run_dir.resolve()
    output_path = args.run_dir / "gpu_memory_observed.json"
    if args.discover_run_workers:
        deadline = time.monotonic() + args.discovery_timeout
        pids: set[int] = set()
        while len(pids) < args.expected_workers and time.monotonic() < deadline:
            pids = discover_rank_pids(args.run_dir)
            if len(pids) < args.expected_workers:
                time.sleep(min(args.interval, 5.0))
        if len(pids) != args.expected_workers:
            raise RuntimeError(
                f"Expected {args.expected_workers} rank workers, discovered {sorted(pids)}"
            )
        discovery = "LOCAL_RANK workers discovered from /proc cmdline/environ"
    else:
        pids = set(args.pids)
        discovery = "rank PIDs supplied explicitly"
    existing = {}
    if output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
    payload = {
        "method": "nvidia-smi process used_gpu_memory sampled independently",
        "pid_discovery": discovery,
        "sampling_interval_seconds": args.interval,
        "rank_pids": sorted(pids),
        "started_at": existing.get("started_at", datetime.now().isoformat()),
        "monitor_restarted_at": datetime.now().isoformat(),
        "completed_epochs": existing.get("completed_epochs", {}),
        "current_epoch": None,
    }
    current_key: tuple[str, int] | None = None
    current = None
    previously_completed: set[tuple[str, int]] = set()

    while any(Path(f"/proc/{pid}").exists() for pid in pids):
        stage, epoch, completed = read_position(args.run_dir / "train.log")
        key = (stage, epoch) if stage is not None and epoch is not None else None
        if key != current_key:
            if current_key is not None and current is not None:
                previous_key = f"{current_key[0]}:{current_key[1]}"
                if current_key in completed:
                    payload["completed_epochs"][previous_key] = current
                else:
                    payload["interrupted_epoch"] = current
            current_key = key
            current = (
                {
                    "stage": stage,
                    "epoch": epoch,
                    "monitor_started_at": datetime.now().isoformat(),
                    "per_gpu_uuid_peak_mib": {},
                    "samples": 0,
                }
                if key is not None
                else None
            )
        try:
            observed = process_memory_mib(pids)
        except (OSError, subprocess.SubprocessError):
            observed = {}
        if current is not None:
            peaks = current["per_gpu_uuid_peak_mib"]
            for uuid, memory in observed.items():
                peaks[uuid] = max(peaks.get(uuid, 0), memory)
            current["samples"] += 1
            current["last_sample_at"] = datetime.now().isoformat()
            current["latest_per_gpu_uuid_mib"] = observed
            payload["current_epoch"] = current
        newly_completed = completed - previously_completed
        if newly_completed:
            payload["last_log_completed_epochs"] = [
                f"{stage_name}:{epoch_number}"
                for stage_name, epoch_number in sorted(newly_completed)
            ]
        previously_completed = completed
        payload["updated_at"] = datetime.now().isoformat()
        write_snapshot(output_path, payload)
        time.sleep(args.interval)

    _, _, completed = read_position(args.run_dir / "train.log")
    if current_key is not None and current is not None:
        key_text = f"{current_key[0]}:{current_key[1]}"
        if current_key in completed:
            payload["completed_epochs"][key_text] = current
        else:
            payload["interrupted_epoch"] = current
    payload["current_epoch"] = None
    payload["stopped_at"] = datetime.now().isoformat()
    write_snapshot(output_path, payload)


if __name__ == "__main__":
    main()
