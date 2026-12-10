from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import time

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prune_artifacts", Path(__file__).resolve().parents[1] / "scripts" / "prune_artifacts.py"
)
prune = importlib.util.module_from_spec(_SPEC)
sys.modules["prune_artifacts"] = prune
_SPEC.loader.exec_module(prune)

DAY = 86400


def _file(path: Path, size: int, age_days: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    stamp = time.time() - age_days * DAY
    os.utime(path, (stamp, stamp))
    return path


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "area" / "sandbox"
    path.mkdir(parents=True)
    return path


def test_dry_run_deletes_nothing(root, capsys):
    old = _file(root / "old.json", 10, 40)

    assert prune.main(["--root", str(root)]) == 0

    assert old.exists()
    assert "would remove 1" in capsys.readouterr().out


def test_age_limit_removes_only_old_files_and_empty_dirs(root):
    old = _file(root / "run1" / "old.json", 10, 31)
    fresh = _file(root / "run2" / "fresh.json", 10, 29)

    assert prune.main(["--root", str(root), "--apply"]) == 0

    assert not old.exists() and not old.parent.exists()
    assert fresh.exists()


def test_size_cap_removes_oldest_first(root):
    oldest = _file(root / "a", 600, 5)
    middle = _file(root / "b", 600, 3)
    newest = _file(root / "c", 600, 1)

    assert prune.main(["--root", str(root), "--max-bytes", "1000", "--apply"]) == 0

    assert not oldest.exists() and not middle.exists() and newest.exists()


def test_cap_is_aggregate_across_roots(tmp_path):
    first = tmp_path / "x" / "one"
    second = tmp_path / "x" / "two"
    old = _file(first / "a", 600, 4)
    new = _file(second / "b", 600, 1)

    assert prune.main(["--root", str(first), "--root", str(second),
                       "--max-bytes", "1000", "--apply"]) == 0

    assert not old.exists() and new.exists()


def test_active_files_are_never_deleted_and_flag_cap_breach(root, capsys):
    active = _file(root / "active.wav", 2000, 0)

    assert prune.main(["--root", str(root), "--max-bytes", "1000", "--apply"]) == 3

    assert active.exists()
    assert "above the cap" in capsys.readouterr().err


def test_log_policy_without_size_cap(root):
    old = _file(root / "app.log.1", 5000, 8)
    kept = _file(root / "app.log", 5000, 6)

    assert prune.main(["--root", str(root), "--max-age-days", "7", "--max-bytes", "0",
                       "--apply"]) == 0

    assert not old.exists() and kept.exists()


def test_symlinks_are_not_followed_or_removed(root, tmp_path):
    outside = _file(tmp_path / "outside" / "keep.txt", 10, 90)
    (root / "link").symlink_to(outside)
    (root / "dirlink").symlink_to(outside.parent, target_is_directory=True)

    assert prune.main(["--root", str(root), "--apply"]) == 0

    assert outside.exists()
    assert (root / "link").is_symlink() and (root / "dirlink").is_symlink()


@pytest.mark.parametrize("bad", ["/", "/tmp", str(Path.home())])
def test_refuses_dangerous_roots(bad, capsys):
    assert prune.main(["--root", bad, "--apply"]) == 2
    assert "refused" in capsys.readouterr().err


def test_refuses_symlink_root_and_traversal(root, tmp_path, capsys):
    link = tmp_path / "area" / "linkroot"
    link.symlink_to(root, target_is_directory=True)

    assert prune.main(["--root", str(link)]) == 2
    assert prune.main(["--root", str(root / ".." / "sandbox")]) == 2


@pytest.mark.parametrize("args", [["--max-age-days", "0"], ["--max-age-days", "nan"],
                                  ["--max-bytes", "-1"]])
def test_rejects_invalid_limits(root, args):
    with pytest.raises(SystemExit):
        prune.main(["--root", str(root), *args])
