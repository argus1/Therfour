"""Run one trusted, non-daemonizing local benchmark under shared ownership.

Use --help. No shell, cloud, container, model lifecycle, or ingress actions.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.runtime_guard import RuntimeBusy, RuntimeCoordinator


def _seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0 < number <= 7200:
        raise argparse.ArgumentTypeError("timeout must be finite, >0 and <=7200 seconds")
    return number


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _run(args: argparse.Namespace) -> int:
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    try:
        with RuntimeCoordinator(args.state_dir).benchmark_window(args.drain_timeout) as lease:
            previous_mask = signal.pthread_sigmask(
                signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT},
            )
            try:
                process = subprocess.Popen(
                    args.command, shell=False, start_new_session=True,
                    # Ordinary child pins ownership if supervisor dies.
                    pass_fds=lease.filenos(),
                )
                try:
                    # Pending cancellation now lands inside process cleanup.
                    signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
                    try:
                        result = process.wait(timeout=args.timeout)
                        return result if result >= 0 else 128 - result
                    except subprocess.TimeoutExpired:
                        print("benchmark deadline exceeded", file=sys.stderr)
                        return 124
                finally:
                    # Repeated cancellation cannot interrupt group cleanup.
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                    # Child inherited the temporary mask, so enforce cleanup
                    # with unmaskable SIGKILL, also after normal leader exit.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
    except RuntimeBusy as exc:
        print(f"runtime closed: {exc}", file=sys.stderr)
        return 75
    except OSError as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 126
    except KeyboardInterrupt:
        return 130


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--timeout", required=True, type=_seconds,
                        help="benchmark wall seconds, >0 and <=7200 (excludes drain)")
    parser.add_argument("--drain-timeout", type=float, default=300,
                        help="call drain seconds, 0..300; default 300")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="-- executable argument ... (no shell expansion)")
    args = parser.parse_args(argv)
    if args.command and args.command[0] == "--":
        args.command.pop(0)
    if not args.command:
        parser.error("a benchmark executable is required after --")
    if not math.isfinite(args.drain_timeout) or not 0 <= args.drain_timeout <= 300:
        parser.error("--drain-timeout must be finite and between 0 and 300")

    # A separate supervisor owns the deadline/locks even if the outer CLI is
    # SIGKILLed. It is not a cloud watchdog, service manager, or hostile-code sandbox.
    child = os.fork()
    if child == 0:
        os._exit(_run(args))

    def forward(signum: int, frame: object) -> None:
        try:
            os.kill(child, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    _, status = os.waitpid(child, 0)
    return os.waitstatus_to_exitcode(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)


if __name__ == "__main__":
    raise SystemExit(main())