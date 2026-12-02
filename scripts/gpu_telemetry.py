#!/usr/bin/env python3
"""Content-free NVIDIA showcase capture and terminal view (no extra packages)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.gpu_telemetry import GPUSampler, PHASES, terminal_line


MAX_LINE_BYTES = 64 * 1024


def viewer_sample(value):
    """Normalize untrusted JSON before passing it to the trusted renderer."""
    def number(item, integer=False):
        if type(item) not in (int, float):
            return None
        if not 0 <= item <= 1e15 or not math.isfinite(item):
            return None
        return int(item) if integer and item == int(item) else (None if integer else item)

    def choice(item, allowed, default=None):
        return item if isinstance(item, str) and item in allowed else default

    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        return None
    elapsed = number(value.get("elapsed_s"))
    if elapsed is None:
        return None
    activity = value.get("activity")
    activity = activity if isinstance(activity, dict) else {}
    counters = {}
    for phase in PHASES:
        counts = activity.get(phase)
        counts = counts if isinstance(counts, dict) else {}
        counters[phase] = {key: number(counts.get(key), integer=True) or 0
                           for key in ("active", "completed")}
    devices = value.get("devices")
    normalized = []
    for device in devices[:32] if isinstance(devices, list) else []:
        if not isinstance(device, dict):
            continue
        index = number(device.get("index"), integer=True)
        if index is None:
            continue
        label = device.get("name")
        normalized.append({
            "index": index,
            "name": "".join(c for c in label if c.isprintable())[:100] if isinstance(label, str) else "GPU",
            **{key: number(device.get(key)) for key in (
                "utilization_pct", "memory_used_mib", "memory_total_mib", "temperature_c")},
            "pstate": choice(device.get("pstate"), {f"P{i}" for i in range(16)}),
            "health": choice(device.get("health"), {
                "limited", "ecc_errors", "no_ecc_errors_reported"}, "limited"),
        })
    return {"elapsed_s": elapsed, "devices": normalized, "activity": counters,
            "status": choice(value.get("status"), {
                "ok", "invalid_output", "no_devices", "unavailable", "timeout", "query_failed"},
                "invalid_output")}


def open_follow_file(path):
    """Open a regular file, refusing symlinks in every path component."""
    parts = Path(os.path.abspath(path)).parts
    directory = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("Regular telemetry file required")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
    finally:
        os.close(directory)


async def follow(args) -> None:
    """Read growing JSONL without a sampler; bound records and yield at EOF."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + args.duration
    pending = b""
    dropping = False
    with await asyncio.to_thread(open_follow_file, args.follow) as stream:
        while loop.time() < deadline:
            chunk = await asyncio.to_thread(stream.readline, MAX_LINE_BYTES + 1)
            if not chunk:
                await asyncio.sleep(min(0.1, max(0, deadline - loop.time())))
                continue
            if not dropping:
                if len(pending) + len(chunk) > MAX_LINE_BYTES:
                    pending = b""
                    dropping = True
                else:
                    pending += chunk
            if chunk.endswith(b"\n"):
                if not dropping:
                    try:
                        sample = viewer_sample(json.loads(pending))
                    except (ValueError, UnicodeError, RecursionError):
                        sample = None
                    if sample is not None:
                        print(terminal_line(sample), flush=True)
                pending = b""
                dropping = False


async def capture(args) -> None:
    with GPUSampler(args.output, args.interval, args.max_samples, present=True) as sampler:
        if args.local_call:
            # The existing validator includes synthetic transcripts in its return
            # value and normal application logs. Neither enters telemetry output.
            previous_disable = logging.root.manager.disable
            logging.disable(max(previous_disable, logging.CRITICAL))
            try:
                from scripts.validate_local_audio_call import validate
                report = await validate(args.timeout)
                print(f"Synthetic call: {report['completed_turns']} turns; "
                      f"latency_s={[turn['latency_s'] for turn in report['turns']]}")
            finally:
                logging.disable(previous_disable)
        else:
            await asyncio.to_thread(sampler.stop_event.wait, args.duration)
    if sampler.error:
        raise RuntimeError(sampler.error)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New JSONL path; parent must exist")
    mode.add_argument("--follow", type=Path, help="View an existing live app JSONL; no sampler")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds, minimum 0.5")
    parser.add_argument("--max-samples", type=int, default=3600, help="Bound capture size")
    parser.add_argument("--duration", type=float, default=30, help="Standalone capture seconds")
    parser.add_argument("--local-call", action="store_true", help="Run synthetic STT/LLM/TTS call in this process")
    parser.add_argument("--timeout", type=float, default=180, help="Synthetic call response timeout")
    args = parser.parse_args()
    if args.follow is not None and args.local_call:
        parser.error("--follow is incompatible with --local-call")
    if not 0 < args.duration <= 86400 or not 0 < args.timeout <= 3600:
        parser.error("duration must be in (0, 86400]; timeout in (0, 3600]")
    try:
        asyncio.run(follow(args) if args.follow is not None else capture(args))
    except KeyboardInterrupt:
        return 130
    except Exception:
        # Never print an inference exception, which may contain caller content.
        message = ("Viewer failed; verify an existing regular telemetry file."
                   if args.follow is not None else
                   "Capture failed; verify GPU access, inference setup and a new writable output path.")
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())