#!/usr/bin/env python3
"""Read-only host/container GPU visibility checks; never install or start services."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_check(label: str, command: list[str]) -> bool:
    """Run one bounded diagnostic and report failure without a traceback."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: {label}: {exc}", file=sys.stderr)
        return False
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        print(f"FAIL: {label}: {detail}", file=sys.stderr)
        return False
    print(f"PASS: {label}")
    if result.stdout.strip():
        print(result.stdout.strip())
    return True


def preflight() -> bool:
    """Check all available host prerequisites, including daemon connectivity."""
    checks = [
        ("nvidia-smi", "Host NVIDIA device/driver", ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        ("nvidia-ctk", "NVIDIA Container Toolkit", ["nvidia-ctk", "--version"]),
        ("docker", "Docker daemon", ["docker", "version", "--format", "{{.Server.Version}}"]),
        ("docker", "Docker Compose v2", ["docker", "compose", "version"]),
    ]
    passed = True
    for executable, label, command in checks:
        if shutil.which(executable) is None:
            print(f"BLOCKED: {label}: {executable} is not installed/on PATH", file=sys.stderr)
            passed = False
        elif not run_check(label, command):
            passed = False
    return passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Check the host without accessing containers")
    args = parser.parse_args(argv)
    if not preflight():
        print("Runtime validation remains blocked. See Documentation/NVIDIA.md for setup.", file=sys.stderr)
        return 1
    if args.preflight_only:
        return 0

    compose = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml"),
               "-f", str(ROOT / "docker-compose.gpu.yml")]
    checks = [
        ("Ollama container NVIDIA visibility", compose + ["exec", "-T", "ollama", "nvidia-smi"]),
        ("Application container NVIDIA visibility", compose + ["exec", "-T", "app", "nvidia-smi"]),
        ("Application CTranslate2 CUDA visibility", compose + ["exec", "-T", "app", "python", "-c",
         'import ctranslate2; n=ctranslate2.get_cuda_device_count(); print("CUDA devices:", n); assert n > 0']),
        ("Application CUDA/cuDNN runtime compatibility", compose + ["exec", "-T", "app", "python",
         "benchmarks/cuda_compat_checker.py", "--require-whisper", "--check-dependencies"]),
    ]
    # Run every container check even if one fails, so both services are diagnosed.
    results = [run_check(label, command) for label, command in checks]
    if not all(results):
        return 1
    print("Container GPU visibility passed. Model inference/restart/live-call validation is still required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())