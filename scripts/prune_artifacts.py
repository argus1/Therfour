"""Prune synthetic artifacts/log exports by age and aggregate size.

Dry run by default. Examples (retention policy in shared-runtime-topology.md):
  prune_artifacts.py --root benchmarks/results/sandbox --root reports --max-age-days 30 --max-bytes 1073741824 --apply
  prune_artifacts.py --root /var/log/therfour-exports --max-age-days 7 --max-bytes 0 --apply

Only regular files below each root are removed. Symlinks are never followed or
removed, files modified within --active-grace-s are treated as in use, and roots
must be existing non-symlink directories that are not filesystem/home roots.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time

GIB = 1024 ** 3


@dataclass(frozen=True)
class Candidate:
    path: Path
    size: int
    mtime: float


def _validate_root(path: Path) -> Path:
    if ".." in path.parts:
        raise ValueError(f"{path}: parent traversal is not allowed")
    absolute = Path(os.path.abspath(path))
    if absolute == Path(absolute.anchor) or absolute == Path.home() or len(absolute.parts) < 3:
        raise ValueError(f"{path}: refusing a filesystem, home or top-level root")
    if absolute.is_symlink() or not absolute.is_dir():
        raise ValueError(f"{path}: root must be an existing non-symlink directory")
    return absolute


def _scan(root: Path) -> list[Candidate]:
    files: list[Candidate] = []
    for directory, subdirs, names in os.walk(root, followlinks=False):
        subdirs[:] = [d for d in subdirs if not os.path.islink(os.path.join(directory, d))]
        for name in names:
            path = Path(directory, name)
            info = path.lstat()
            if path.is_symlink() or not path.is_file():
                continue
            files.append(Candidate(path, info.st_size, info.st_mtime))
    return files


def plan(
    roots: list[Path], *, max_age_days: float, max_bytes: int, active_grace_s: float,
    now: float | None = None,
) -> tuple[list[Candidate], int]:
    """Return (files to delete, retained bytes after deletion)."""
    now = time.time() if now is None else now
    files = sorted((f for root in roots for f in _scan(root)), key=lambda f: f.mtime)
    deletable_after = now - active_grace_s
    doomed: list[Candidate] = []
    kept: list[Candidate] = []
    cutoff = now - max_age_days * 86400
    for file in files:
        if file.mtime < cutoff and file.mtime < deletable_after:
            doomed.append(file)
        else:
            kept.append(file)
    total = sum(f.size for f in kept)
    if max_bytes > 0:
        for file in list(kept):  # oldest first
            if total <= max_bytes:
                break
            if file.mtime >= deletable_after:
                continue  # active output: never removed to satisfy the size cap
            doomed.append(file)
            kept.remove(file)
            total -= file.size
    return doomed, total


def apply(doomed: list[Candidate], roots: list[Path]) -> int:
    removed = 0
    for file in doomed:
        try:
            file.path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    for root in roots:
        for directory, _, _ in os.walk(root, topdown=False, followlinks=False):
            if Path(directory) != root:
                try:
                    os.rmdir(directory)  # only succeeds when empty
                except OSError:
                    pass
    return removed


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, type=Path)
    parser.add_argument("--max-age-days", type=_positive, default=30)
    parser.add_argument("--max-bytes", type=int, default=GIB,
                        help="aggregate cap across roots; 0 disables (default 1 GiB)")
    parser.add_argument("--active-grace-s", type=float, default=300,
                        help="never delete files modified this recently (default 300)")
    parser.add_argument("--apply", action="store_true", help="delete; default is a dry run")
    args = parser.parse_args(argv)
    if args.max_bytes < 0 or args.active_grace_s < 0:
        parser.error("--max-bytes and --active-grace-s must be >= 0")
    try:
        roots = [_validate_root(root) for root in args.root]
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2

    doomed, retained = plan(roots, max_age_days=args.max_age_days, max_bytes=args.max_bytes,
                            active_grace_s=args.active_grace_s)
    freed = sum(f.size for f in doomed)
    verb = "removing" if args.apply else "would remove"
    print(f"{verb} {len(doomed)} file(s), {freed} bytes; {retained} bytes retained")
    for file in doomed:
        print(f"  {file.path}")
    if args.apply:
        apply(doomed, roots)
    if args.max_bytes and retained > args.max_bytes:
        print("warning: active files keep the total above the cap", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
