#!/usr/bin/env python3
"""Compare warmed synthetic call latency with sampling off/on; export numbers only."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.gpu_telemetry import GPUSampler


def summarize(runs: list[dict], limit_pct: float) -> dict:
    groups = {enabled: [latency for run in runs if run["sampling"] == enabled
                        for latency in run["turn_latency_s"]] for enabled in (False, True)}
    off, on = (statistics.median(groups[enabled]) for enabled in (False, True))
    delta = (on / off - 1) * 100
    return {"scope": "warmed synthetic local audio; not PSTN or a capacity claim",
            "runs": runs, "off_median_s": off, "on_median_s": on,
            "median_change_pct": delta, "limit_pct": limit_pct,
            "within_limit": delta <= limit_pct}


async def compare(args) -> dict:
    from scripts.validate_local_audio_call import validate

    previous_disable = logging.root.manager.disable
    logging.disable(max(previous_disable, logging.CRITICAL))
    try:
        # Exclude first-use model loading/JIT and startup from both conditions.
        await validate(args.timeout)
        runs = []
        for pair in range(args.pairs):
            # Reverse order every pair to reduce thermal/cache ordering bias.
            for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
                if enabled:
                    with GPUSampler(args.output_dir / f"pair-{pair}-on.jsonl", args.interval) as sampler:
                        report = await validate(args.timeout)
                    if sampler.error:
                        raise RuntimeError("telemetry_write_failed")
                else:
                    report = await validate(args.timeout)
                if report["completed_turns"] != 2 or not report["call_stop_processed"]:
                    raise RuntimeError("incomplete_synthetic_call")
                # Deliberately reconstruct, never export the validator report:
                # its other fields include synthetic transcript/reply content.
                runs.append({"pair": pair, "sampling": enabled,
                             "turn_latency_s": [float(turn["latency_s"]) for turn in report["turns"]]})
        summary = summarize(runs, args.limit_pct)
        target = args.output_dir / "overhead.json"
        # Same restrictive, exclusive artifact policy as telemetry captures.
        import os
        with os.fdopen(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600),
                       "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, allow_nan=False)
            file.write("\n")
        return summary
    finally:
        logging.disable(previous_disable)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Existing private directory, unused filenames")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit-pct", type=float, default=5.0)
    args = parser.parse_args()
    if not 2 <= args.pairs <= 20 or not 0.5 <= args.interval <= 60 or not 0 < args.timeout <= 3600:
        parser.error("Require 2..20 pairs, interval 0.5..60 seconds, timeout (0, 3600]")
    if not 0 <= args.limit_pct <= 100:
        parser.error("limit-pct must be 0..100")
    try:
        summary = asyncio.run(compare(args))
    except Exception:
        print("Validation failed; check inference setup and unused output paths.", file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in summary.items() if key != "runs"}, indent=2))
    return 0 if summary["within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())