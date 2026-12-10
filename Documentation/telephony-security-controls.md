# Opt-in Twilio application security controls

This implements the application-only sandbox boundary for issue 16. It does not
deploy or authorize public telephony. Asterisk is already implemented, remains
independent, and its routes/default behavior are unchanged. No listener, provider
account, number purchase, cloud resource, model download, or outbound call creation
is introduced. Private synthetic profile credentials stay blank.

## Explicit configuration

`TELEPHONY_SANDBOX_ENABLED=false` preserves existing behavior. **Do not expose
those default Twilio routes publicly.** Enable only in a separately reviewed
credentialed test configuration with one application worker/replica:

- `TELEPHONY_PUBLIC_ORIGIN`: exact HTTPS origin, no path/trailing slash,
  credentials, query, or fragment. WSS uses the same authority. Do not copy Host
  or forwarded headers into this setting. TLS termination must preserve paths
  and raw query bytes without adding a deployment prefix or rewrite.
- `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN`: dedicated approved test identity,
  supplied privately; blank credentials reject requests.
- `TELEPHONY_APPROVED_CALLERS`: comma-separated exact E.164 controlled callers.
  Empty/malformed entries grant no access.
- `TELEPHONY_ALLOW_ANY_CALLER` (default `false`): demo-only. When `true` the
  approved-caller list is not consulted; any signed request whose `From` is a
  well-formed E.164 number is admitted (`anonymous`/blocked IDs are not). Signature,
  AccountSid, rate limit, call cap/timeout and the transfer allowlists still apply.
  Turn it off again after the event; calls cost Twilio and GPU time.
- `TELEPHONY_OUTBOUND_ALLOWLIST`: exact E.164 controlled test destinations.
  Empty denies all transfers. This is an **intersection** with the existing
  custom-target/catalog policy, not a way to enable otherwise-disabled transfers.
- `TELEPHONY_CALL_TIMEOUT_S`: 1–300 seconds from webhook admission, default 300.
  `TELEPHONY_START_TIMEOUT_S`: 1–30 seconds to supply a start frame, default 10.
- Frame default 16 KiB (maximum 64 KiB); decoded audio default 6,400 bytes
  (maximum 8,000); form body default 16 KiB (maximum 64 KiB), at most 100 fields.
  Aggregate decoded audio per stream is capped at 8,000 bytes times the configured
  call-duration limit. The wrapper does not add a receive queue.
- `TELEPHONY_TEST_OPENER`: a non-production disclosure, XML escaped; the default
  explicitly says this is an automated test, not a live support service.

## Enforced behavior

Both POST endpoints authenticate all form fields using the real Twilio HMAC-SHA1
algorithm, including raw URL query bytes. The SDK computes the signature;
constant-time comparison requires exactly the configured URL, without its usual
optional-port fallback. Only form-encoded POSTs are accepted. Duplicate identity
fields, wrong AccountSid, non-allowlisted From, or malformed CallSid are rejected.
Debug does not bypass authentication. Header Host, Forwarded and X-Forwarded-*
never determine a public URL or signature input.

The WebSocket upgrade is signed against the exact configured **HTTPS handshake
URL** (the HTTP request underlying WSS), including its raw query. No HTTPS/WSS,
port, or trailing-slash guessing/fallback is attempted. Validate actual provider
canonicalization at the TLS edge before live use; mismatches stay rejected.
Invalid upgrades are rejected before acceptance. A valid upgrade alone is not
session admission: before constructing CallSession, require a valid start frame
with the approved AccountSid/CallSid, consistent MZ StreamSid, expected mulaw/8k/
mono format and an unpredictable server-issued custom `admission` parameter from
the signed inbound TwiML. Each grant accepts one stream; duplicate attachment,
identity changes, malformed JSON/base64, oversized/binary frames and mismatched
stream IDs are rejected before pipeline delivery. Session close/timeout joins
call tasks and cancels buffers/timers using the existing session cleanup.

Up to `TELEPHONY_MAX_CONCURRENT_CALLS` pending/active call slots (default 1,
maximum 8) are reserved **per process**, each for that call's full configured
lifetime, even after disconnect or during a transfer's socket gap. Every call has
its own grant, stream token and ownership record keyed by CallSid. Webhook
retries of the same CallSid before the first start reuse its grant; a call beyond
the cap is rejected with 409. Consumed CallSids are remembered for the process
lifetime, capped at 1,024; cache exhaustion fails closed instead of evicting
replay protection. The per-source rate limit is unchanged. Restart loses these
records. This is deliberately conservative: a completed test call can occupy its
slot until its original deadline.

Raising the cap is only an admission change. Whisper (`WHISPER_NUM_WORKERS`),
Ollama (`OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_QUEUE`, both honored by the telephony
Compose profile and kept at 1 by the private synthetic profile) and Piper
(`PIPER_INPROCESS_ENABLED`, `PIPER_USE_CUDA`, `TTS_EXECUTOR_WORKERS`) default to
the previous single-call settings. A safe number of simultaneous callers has not
been measured on the T4 host; run `scripts/call_load_test.py` there with the
deployed settings and raise the cap only as far as its p95 turn latency and
failure counts allow. Non-sandbox `/calls/stream` still has no call cap.

Callbacks additionally require an owned, pending successful transfer and a
detached stream; they rotate the stream token without extending the deadline.
A direct/unsolicited, replayed, expired or unowned callback is rejected, including
when ordinary post-transfer reopen settings would return a graceful Hangup.

Emergency shortcodes 911/988, all SIP URIs, decorated/non-E.164 numbers and any
unapproved destination are denied before historical emergency shortcuts, catalog
checks, TwiML construction or provider mutation. The final Twilio call-update
boundary independently verifies active call ownership and parses/allowlists the
entire TwiML, rejecting Redirect, nested Number/Sip, recording/extra attributes,
external callback URLs, DTD/entity declarations and arbitrary verbs. Approved
Dial receives bounded ringing/connected-leg limits, and provider updates set a
total-call `time_limit` no greater than the configured 300-second ceiling. Only
the existing inbound call can be updated; no `calls.create()` path exists here.
The transfer harness is disabled in sandbox mode, even with debug enabled.

Media/inference uses an absolute application deadline, including callback reopens;
closing a Connect stream falls through to Hangup. Provider enforcement of the
total-call update limit and ringing/announcement timing still require live
acceptance evidence; these tests are not a carrier-level five-minute guarantee.
Authentication rejections contain no request identities, tokens or signatures;
new media errors omit exception details, and provider update errors are redacted.

## Remaining deployment/acceptance gates

- Host-wide call/benchmark coordination and admission across processes/providers
  remain the shared runtime guard's responsibility. This patch does not import
  that not-yet-present module or claim distributed exclusion. Use one worker and
  do not run Asterisk/Twilio/benchmark workloads concurrently without the guard.
- TLS certificate/proxy routing and upgrade support, private backend/admin/model
  endpoints, provider account/caller approval, secret injection, source/global
  attempt rate limits, socket/HTTP receive timeouts and transport-level queue/
  message caps remain deployment gates. App frame checks run after ASGI receives
  a frame and are not a substitute for server/proxy memory limits.
- Existing inference services log transcripts/model output. Complete log/content
  redaction, rotation/retention and consent review before any real caller; this
  module is not a workspace-wide logging remediation.
- Real signed callbacks/WSS upgrade canonicalization, reconnect/failure timing,
  audible disclosure, interruption, controlled-destination transfer, actual call
  termination and host-wide benchmark exclusion remain unvalidated. Never test
  emergency/public support destinations. Synthetic tests make no provider calls.
