"""Linux, same-host advisory admission; never unlink the persistent lock files.

All participants must use the same private directory on a local filesystem.
No model lifecycle, readiness, billing, or cloud enforcement is performed here.
"""

from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
import math
import os
from pathlib import Path
import stat
import time
from typing import Iterator
import weakref


class RuntimeBusy(RuntimeError):
    """Admission denied, including unsafe/unavailable coordination state."""


_leases: weakref.WeakSet[RuntimeLease] = weakref.WeakSet()


class RuntimeLease:
    """Exclusive ownership until release; do not transfer a lease across fork."""

    def __init__(self, descriptors: list[int]) -> None:
        self._descriptors = descriptors
        self._pid = os.getpid()
        _leases.add(self)

    def release(self) -> None:
        """Idempotently close ownership descriptors (also on context exit)."""
        descriptors, self._descriptors = self._descriptors, []
        for descriptor in reversed(descriptors):
            # Closing, rather than LOCK_UN, cannot unlock a parent's fork copy.
            os.close(descriptor)

    def filenos(self) -> tuple[int, ...]:
        """For the trusted CLI supervisor's explicit subprocess inheritance only."""
        if self._pid != os.getpid() or not self._descriptors:
            raise RuntimeBusy("lease is released or belongs to another process")
        return tuple(self._descriptors)

    def __enter__(self) -> RuntimeLease:
        self.filenos()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


def _after_fork() -> None:
    for lease in list(_leases):
        lease.release()


os.register_at_fork(after_in_child=_after_fork)


def _private_directory(path: Path) -> int:
    """Walk using directory FDs: no symlinks in any path component."""
    descriptor = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for index, part in enumerate(path.parts[1:]):
            if part == "..":
                raise RuntimeBusy("parent traversal is not allowed")
            final = index == len(path.parts) - 2
            if final:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
            child = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = child
        info = os.fstat(descriptor)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise RuntimeBusy("state directory must be owned by this uid and mode 0700")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


class RuntimeCoordinator:
    """One active call OR benchmark, with benchmark-priority draining.

    acquire_call() is synchronous/nonblocking. benchmark_window() holds the
    exclusive gate while waiting up to 300 seconds for the workload lock.
    Unsafe state and contention raise RuntimeBusy, never grant ownership.
    """

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = Path(os.path.abspath(state_dir))
        # Reject traversal before abspath normalizes it.
        if ".." in Path(state_dir).parts:
            raise RuntimeBusy("parent traversal is not allowed")
        try:
            descriptor = _private_directory(self.state_dir)
            self._identity = self._directory_identity(descriptor)
            os.close(descriptor)
        except OSError as exc:
            raise RuntimeBusy("cannot establish private runtime state") from exc

    @staticmethod
    def _directory_identity(descriptor: int) -> tuple[int, int]:
        info = os.fstat(descriptor)
        return info.st_dev, info.st_ino

    def _open_lock(self, name: str) -> int:
        directory = _private_directory(self.state_dir)
        descriptor = None
        try:
            if self._directory_identity(directory) != self._identity:
                raise RuntimeBusy("state directory was replaced; refuse admission")
            descriptor = os.open(
                name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                0o600, dir_fd=directory,
            )
            info = os.fstat(descriptor)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
                raise RuntimeBusy("lock must be a private, single-link regular file")
            result, descriptor = descriptor, None
            return result
        finally:
            if descriptor is not None:
                os.close(descriptor)
            os.close(directory)

    def _lock(self, name: str, *, shared: bool = False) -> int:
        descriptor = self._open_lock(name)
        try:
            fcntl.flock(descriptor, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    def acquire_call(self) -> RuntimeLease:
        descriptors: list[int] = []
        try:
            # Keep shared gate through workload acquisition: no check-then-lock race.
            gate = self._lock("gate.lock", shared=True)
            descriptors.append(gate)
            descriptors.append(self._lock("workload.lock"))
            os.close(descriptors.pop(0))
            return RuntimeLease(descriptors)
        except BaseException as exc:
            for descriptor in reversed(descriptors):
                os.close(descriptor)
            if isinstance(exc, OSError):
                raise RuntimeBusy("call admission unavailable") from exc
            raise

    @contextmanager
    def benchmark_window(self, drain_timeout_s: float = 300) -> Iterator[RuntimeLease]:
        """Reject new calls immediately; drain or fail without running a job.

        Other benchmark requests fail immediately, rather than queue. The body
        must bound its own execution. Releasing this guard is NOT readiness or
        authorization to reopen external ingress.
        """
        if (isinstance(drain_timeout_s, bool) or not math.isfinite(drain_timeout_s)
                or not 0 <= drain_timeout_s <= 300):
            raise ValueError("drain_timeout_s must be finite and between 0 and 300")
        descriptors: list[int] = []
        lease = None
        try:
            descriptors.append(self._lock("gate.lock"))
            deadline = time.monotonic() + drain_timeout_s
            while True:
                try:
                    descriptors.append(self._lock("workload.lock"))
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EAGAIN, errno.EACCES):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeBusy("active call did not drain before deadline") from exc
                    time.sleep(min(0.02, remaining))
            lease = RuntimeLease(descriptors)
            descriptors = []
        except OSError as exc:
            raise RuntimeBusy("benchmark admission unavailable") from exc
        else:
            yield lease
        finally:
            if lease is not None:
                lease.release()
            for descriptor in reversed(descriptors):
                os.close(descriptor)