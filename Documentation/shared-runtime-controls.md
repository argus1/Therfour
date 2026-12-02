# Shared local runtime controls (#16 partial implementation)

Implements the local ownership portion of the [topology](shared-runtime-topology.md)
and [ADR](ADR-shared-runtime.md). **Not deployment acceptance, cloud enforcement,
real-call evidence, readiness automation, or a monthly budget controller.**

## Parent integration API

[RuntimeCoordinator](../app/services/runtime_guard.py) accepts `state_dir: str | Path`.
Use one dedicated, persistent **local Linux filesystem** directory, the same
underlying directory for every app worker and benchmark process/container on the
single shared host. Containers need an explicitly approved shared bind mount and
the same numeric UID. Separate directories, container writable layers, machines,
NFS/CIFS, or lock files copied between hosts are unsupported.

- `acquire_call()` is synchronous and nonblocking: returns a `RuntimeLease` or
  raises `RuntimeBusy`. Hold the lease for the **entire actual call**, including
  inference, transfer teardown, disconnect and failure cleanup, not just the
  inbound HTTP handler. Release on every completion/cancellation path.
- `RuntimeLease.release()` is idempotent; `with coordinator.acquire_call(): ...`
  releases on exit. Do not fork/transfer a lease. Fork children close inherited
  Python leases without unlocking the parent's copy. Explicit CLI exec inheritance
  is separate. Never call `filenos()` in normal integration; it exists only for
  the trusted benchmark supervisor.
- `with coordinator.benchmark_window(drain_timeout_s=300) as lease: ...` first
  exclusively locks admission, then waits for the existing call. New calls and
  other benchmark requests fail immediately while draining or running. Drain
  accepts finite 0..300 seconds; uses a monotonic deadline. A drain timeout raises
  `RuntimeBusy` without starting the context body. The body must bound its own
  execution; the API is not an asynchronous timer/watchdog.
- Unsafe/unavailable coordination state also raises `RuntimeBusy`. Parent routes
  must deny admission on that exception, not silently use an in-process fallback.
  Unexpected exceptions must likewise deny admission. Bound authenticated calls
  to five minutes in the parent integration (not implemented by this module).

Call acquisition holds a shared **gate** until it has the exclusive **workload**
lock. Benchmarks hold both exclusive locks for the complete window. All lock
operations are Linux `fcntl.flock`; no stale PID sentinel, lock-file deletion,
PID recycling, or timeout-based ownership stealing. Kernel process exit closes
descriptors and releases ownership. Ordinary exec closes descriptors unless the
CLI deliberately passes them to its benchmark child. A hung live owner remains
closed: never delete its lock files to force admission.

## Local benchmark CLI

[Wrapper](../scripts/shared_runtime.py): invoke with the configured environment's
Python, script path, `--state-dir PATH --timeout SECONDS [--drain-timeout SECONDS]`,
then `-- EXECUTABLE ARG ...`. An explicit benchmark timeout is mandatory, finite,
greater than zero and at most 7200 seconds; drain defaults to 300 and cannot exceed
300. Timeout is benchmark execution time, **excluding drain and OS cleanup**;
this is not a two-hour host-session limit. For a booked session, choose a smaller
timeout including setup/drain/cleanup headroom and the externally enforced deadline.

Exactly one command is started, directly as an argv list with `shell=False`.
Arguments are literal; no interpolation, shell expansion, command strings, model
startup, service stopping, container orchestration, volume deletion, cloud API,
provider calls, or remote caller control is performed. Operators select an
approved synthetic benchmark executable/arguments; explicitly invoking a shell
or unsafe program is outside this trusted-operator contract, not sandboxed.

A local supervisor owns the locks and deadline separately from the outer CLI.
Killing the outer CLI does not cancel the supervisor's deadline. SIGINT/SIGTERM
are forwarded to the supervisor for cleanup; deadline/cancellation kills the benchmark process
group before releasing ownership. Background children in that group are also
killed after normal leader exit. Lock descriptors are explicitly passed to the
benchmark so an ordinary still-running child pins ownership if the supervisor
dies. Use only trusted **non-daemonizing** programs: a program that closes those
FDs and escapes the process group can defeat this cooperative guard. Killing the
supervisor itself removes the local deadline; no claim of kill-proof enforcement
is made. Kernel-stuck processes can delay cleanup beyond the requested timeout.
Cleanup uses SIGKILL rather than promising graceful benchmark shutdown. The child
inherits blocked SIGINT/SIGTERM across spawn; use the supervisor to cancel it.
An external cloud stop watchdog remains mandatory and blocked/unimplemented here.

Exit statuses: child's normal status; 124 execution timeout; 75 busy/drain/unsafe
state; 126 executable/OS failure; 130 supervisor interruption; 2 CLI validation
failure. Child signal exits map to 128 + signal. This tool never retries a job
without ownership. Output streams are inherited, not retained as call evidence.

## Filesystem and failure model

The final state directory is created mode 0700 (its parent must already exist).
Existing directories must be mode 0700 and owned by the effective UID. Every path
component is opened without following symlinks. Lock files are created 0600 and
must be owned, regular, single-link files; symlinks, FIFOs, hardlinks and unsafe
modes are rejected, not repaired automatically. A restrictive umask can cause a
safe refusal; provision the exact required modes deliberately.

Keep `gate.lock` and `workload.lock` permanently; empty files are intentional.
Never unlink, rename, rotate, restore or replace the directory/files while any
participant exists. An existing coordinator detects directory inode replacement,
but no advisory file-lock protocol can defend against a malicious same-UID/root
operator replacing lock inodes or a participant bypassing the protocol. Protect
ancestors from untrusted rename/write access. Failures close acquired descriptors;
exceptions, crashed owners and failed benchmark launches do not leave PID debris.

Lock release makes admission *eligible*; it does **not** certify inference
readiness or reopen ingress. On benchmark/operator/watchdog/readiness failure,
the separately managed ingress maintenance deny **must remain closed**. No
persistent readiness state, edge firewall/proxy controller, app route integration,
or automatic crash recovery decision is provided in these four files.

## Explicit approved operator sequence

1. Obtain approval for the shared host, external caller handling and booked UTC
   window. Check the external controller's remaining 20-hour monthly allowance
   and <=2-hour session stop deadline. If unavailable, **do not start**. No local
   append-only ledger is included: workload time cannot establish total EC2 time.
2. Explicitly close public ingress/new external calls using approved maintenance
   controls; arrange provider/caller disconnect behavior. Guard rejection alone
   does not inform an external caller. Keep the app alive to drain its current
   call, bounded by five minutes; deadline wins over drain.
3. Use an approved operator integration to acquire `benchmark_window()` and,
   **inside that held window**, stop the app after drain and unload/stop competing
   model services. Preserve the shared lock mount and supervisor. The simple CLI
   runs only its supplied command; it does not pretend these transitions happen
   automatically. A separately reviewed operator driver may perform them inside
   the API context. Do not launch an unguarded job or delete persistent volumes.
4. Run exactly one bounded synthetic benchmark on that host. On failure keep
   ingress closed, inspect the owner/job, and perform approved cleanup. Do not
   start a second host or force-remove locks. The hard external stop deadline
   overrides cleanup/drain and can disconnect calls.
5. Explicitly restart approved model/app services after benchmark cleanup. Verify
   disk headroom, GPU/device/fallback observations, Ollama/model availability,
   and a bounded synthetic STT/LLM/TTS turn. `/health` alone is not readiness.
   Keep ingress denied until all checks pass and the operator explicitly approves
   reopening. No automatic reopen on context exit or wrapper success.

## Validation boundary

[Synthetic tests](../tests/test_runtime_guard.py) exercise process races, gate
drain, timeout, exceptions, owner/drainer death, reacquisition, safe filesystem
modes/types, literal CLI argv, subprocess failure, bounded cleanup, and outer CLI
death. They do not prove cloud provisioning, AWS stop scheduling, monthly hours,
real telephony behavior, model capacity/readiness, ingress isolation, or resilience
to hostile/root processes. Parent route/config/security changes belong to the
separate integration owner; this module does not claim they are installed.