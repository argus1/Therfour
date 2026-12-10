# Optional Riva evaluation — issue #11

> Deployment update (2026-11-30): a shared Ohio L40S host is now provisioned;
> see the [runtime record](EC2-NIM-runtime.md). The local demo host remains
> unsupported. Real Speech NIM inference still requires confirmed rights/access
> and server deployment; no live smoke/quality result is implied.

## Decision: NO-GO for the current demo host

Reviewed 2026-11-30, before enabling this experiment for an event. Keep the
existing faster-whisper / Piper / F5 stack. No event-freeze date was supplied;
this decision must be reviewed before any future freeze if circumstances change.
Stop **local server deployment and model experimentation** here: do not upgrade
the shared CUDA environment, evict the demo models, accept license terms, pull
large images, or try unsupported server builds to make this experiment work.
The optional CPU-side client prototype is not a production-readiness claim.

### Requirements and observed blockers

| Area | Vendor requirement / finding | Demo host / decision |
| --- | --- | --- |
| Current x86 server | Speech NIM ASR/TTS: compute capability >=8.0, >=16 GB VRAM; Linux, driver >=535, Docker >=23.0.1 (model-specific exceptions apply) | RTX 2080 Ti, Turing sm75, 11,264 MiB total, 9,001 MiB free at inspection; hardware blocked |
| Latest SDK | Riva 2.26 SDK is L4T/Jetson Thor, JetPack 7.x, not a current x86 workstation release | This x86 host cannot use that release |
| Legacy SDK | Riva 2.19 listed Turing development support and recommended 16+ GB VRAM | Not evidence of support for current NIMs; legacy image/model access, licensing and co-residency unverified; do not pursue before demo |
| Containers | Separate GPU server containers, models and caches; NGC account/API key with Catalog permissions for pulls/downloads | Only existing application/Ollama workloads running; no Riva image, localhost:50051 connection refused; no server deployed |
| Software / storage | Container owns its TensorRT/CUDA stack; model cache/engine storage varies by selected image/profile | Driver 595.99.02; ~64 GB disk free (96% used); avoid large pulls; do not mix container libraries into application venv |
| Licensing | Riva EULA points to NVIDIA AI Enterprise terms; Quick Start asks for trial license; NGC authentication is not proof of deployment rights | No evidence of an approved entitlement/terms review for this event; owner must confirm evaluation/demo/production and model-specific rights, expiry, redistribution and offline use before deployment |

Sources checked (live documentation; pin image tag/digest and model profile on resumption):

- [Riva SDK support matrix](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/support-matrix/support-matrix.html)
- [Riva Quick Start](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/quick-start-guide.html)
- [ASR NIM hardware/model/language matrix](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/asr.html)
- [TTS NIM hardware/model/voice matrix](https://docs.nvidia.com/nim/speech/latest/reference/support-matrix/tts.html)
- [NGC access setup](https://docs.nvidia.com/nim/speech/latest/get-started/ngc-access-setup.html)
- [Riva EULA reference](https://docs.nvidia.com/deeplearning/riva/user-guide/docs/reference/eula.html)
- [NVIDIA AI Enterprise terms](https://www.nvidia.com/en-us/data-center/products/nvidia-ai-enterprise/eula/)

### Models / languages for a future approved host

Use a gRPC-capable **offline** ASR profile, not a streaming-only or HTTP-only
model. Example: Parakeet Spanish/English (`parakeet-ctc-0.6b-es`, `mode=ofl`),
with Magpie multilingual TTS. Both list English and Spanish (`en-US`, `es-US`);
confirm actual loaded locale/voice catalogs rather than assuming every Riva
model supports every language. The documented Magpie batch_size=8 GPU footprint
is 12.58 GB alone; ASR Spanish/English offline is 5.2 GB (vendor figures, **not
measurements on this host**). Co-residency with the core stack needs separate
capacity validation; 16 GB is a minimum hardware gate, not a combined budget.
Persian/Cantonese are not established by this proposed model pair.

## Optional client prototype (disabled by default)

- [Client dependency](../requirements-riva.txt): nvidia-riva-client 2.19.0,
   CPU-side protobuf/gRPC only. Install alongside application requirements in a
   separate evaluation environment, not the serving demo environment. Compatibility
   with a future server release remains a resume-gate check.
- [Transport adapter](../app/services/riva.py): lazy SDK import, unary offline
   Recognize/Synthesize calls with actual gRPC deadlines, per-request channel
   cleanup, finite mono input checks and nonempty/non-silent PCM16 output checks.
   ASR receives the existing 16 kHz float32 input; TTS requests the canonical
   22,050 Hz output and returns float32 PCM. No new public API or container service.
- [Settings](../.env.example): set STT_PRIMARY_BACKEND=riva and/or TTS_BACKEND=riva
   only after the resume gate. ASR and TTS endpoints are independent host:port
   settings (50051 / 50052); RIVA_USE_SSL and RIVA_SSL_CERT configure server TLS.
   This prototype targets a private trusted endpoint; it does not implement hosted
   API token authentication. No audio is sent to NVIDIA cloud services implicitly.
- Language selection is explicit, default English; RIVA_LANGUAGE_CODES must
   match deployed locales. Unsupported languages fail over, never silently request
   English from Riva. RIVA_TTS_VOICES selects per-locale server voices; existing
   Piper/F5 voice aliases and speed options are not forwarded to Riva. When no
   voice is configured, telemetry says server-default:locale, not a guessed voice.
- ASR always falls back through the existing Whisper → optional Sherpa chain on
   errors/empty/low-quality text. TTS always retains Piper fallback for Riva, **even
   when the generic TTS_FALLBACK_BACKEND=none**. Call sessions use sticky TTS
   fallback after the first Riva failure. Models/binaries and language coverage
   of these fallback services must be provisioned independently.
- RIVA_TIMEOUT_S defaults to 1 second (allowed >0 to 10 seconds). This bounds
   the RPC, not total decode/synthesis time, queueing or audible dead air. Buffered
   unary audio avoids playing partial failed Riva output; zero-interruption
   playback is not proven. Defaults and existing production backend choices are
   unchanged; the client package is not part of base requirements or Docker builds.

## Evidence status

| Evidence | Status |
| --- | --- |
| Local Riva server deployment | BLOCKED: unsupported hardware; entitlement not established |
| Riva English + Spanish real-model smoke | NOT RUN; mocked adapter tests are not model validation |
| Multilingual Riva vs faster-whisper WER / latency | NOT RUN; no Riva endpoint |
| Multilingual Riva vs Piper / F5 listening quality / latency | NOT RUN; no Riva endpoint |
| Caller-visible interruption-free failover | NOT VALIDATED on live media/PSTN; bounded automatic software fallback is testable, but adds RPC timeout + fallback synthesis/decode latency |

Prior baseline evidence remains in [Whisper validation](Whisper-NVIDIA.md),
[F5 validation](F5-CUDA.md), and [stage-separated benchmarks](Inference-benchmarks.md).
Do not treat prior baseline timings, mocks, or vendor performance tables as
measured Riva comparisons. Leave live-comparison and interruption-free acceptance
items open until an approved endpoint and actual measurements exist.

### Executed CPU-safe validation, 2026-11-30

- [Tests](../tests/test_riva.py): 25 passing with the actual pinned client made
   available only via an isolated temporary installation. English/Spanish requests
   traverse real generated protobufs and a loopback gRPC server, with **synthetic
   responses, not Riva inference**. Real transport deadline cancellation and
   UNAVAILABLE status exercise both application fallback paths. Other tests cover
   missing SDK, unsupported language, low-quality/empty ASR, malformed/silent TTS,
   PCM normalization, voice telemetry, session stickiness and unchanged defaults.
- Without the optional client: 21 passed, 4 transport tests skipped. Thus normal
   application installation does not acquire a new required dependency.
- Broad regression: 663 passed, 2 deselected after an initial full run with
   663 passed / 2 failed. The excluded tests are existing tests outside the Riva
   paths: the OpenAI streaming test uses an AsyncMock for a synchronous context
   manager factory; the reference-audio benchmark test attempts to load an absent
   Piper model before its expected transcript error. Neither was modified here.
   Standard Piper voice configuration was supplied via environment to override
   the host's custom dotenv voice catalog. Existing audioop deprecation warning.
- Changed Python files have no reported editor diagnostics; git diff --check
   passes. No server image/model download, CUDA dependency change, running-service
   restart, commit or push was performed.
- Pinned SDK inspection caught an API difference: Auth 2.19 uses ssl_cert, unlike
   current upstream ssl_root_cert. The adapter was verified against the installed
   2.19 wheel and real generated requests rather than assumed from main-branch docs.

## Spanish support on the shipping stack (no Riva)

Spanish is implemented with the existing stack so it does not depend on Riva:
faster-whisper `small` (language auto-detect), Qwen2.5-3B via Ollama, and Piper
`es-MX-ald-medium` (listed in `app/core/piper_voices.json`; the English fallback
voice is preferred when the Spanish voice fails). Caller language is detected
per turn and drives localized call-flow phrases, yes/no/end-call matching, STT
confidence prompts, waiting audio, TwiML `language="es-MX"` and a Spanish
language contract in the LLM prompt.

The RAG corpus is English, so Spanish turns use a translation sandwich
(`app/services/translation_sandwich.py`, adapted from the HealthCoacher design):
the user turn is translated to English for retrieval and generation, then the
reply is translated back for TTS using the same LLM backend. `TRANSLATION_SANDWICH_MODE`
= `off` | `rag_only` (default; only when RAG will run) | `always`; related tunables
are `translation_history_window` and `translation_timeout_s`. On input-translation
failure the model answers directly in Spanish; on output-translation failure the
English reply is returned. Transfer directives (`TRANSFER:`) are preserved
untranslated. `generate_stream` is not bridged.

T4 smoke (2026-12-01, g4dn.xlarge, qwen2.5:3b 100% GPU): Piper es-MX audio was
detected as `es` by Whisper at 0.97-1.00 confidence; direct Spanish reply 0.6 s
(warm); sandwich reply about 2.0-2.3 s versus 0.6 s for English; English path
unchanged; the English retrieval query was correct. Known limits: Qwen2.5-3B
leaves "naloxone" unlocalized in sandwiched replies even when asked for
"naloxona"; Whisper `small` transcribed "naloxona" as "analoxona"; Spanish
only covers the Therese call flow, while the greeting opener and
`/calls/transfer-completed` `<Say>` in `app/api/routes/calls.py` remain
English. Riva was not run, so this is not a Riva comparison.

## Resume gate

1. Obtain owner approval for NVIDIA/container/model licensing and data handling.
2. Provide a supported, isolated GPU host with enough combined ASR/TTS memory and
   storage; do not displace the core demo. Pin server image digests/model profiles.
3. Verify deployed offline ASR languages and TTS voice inventory. Configure a
   private endpoint (TLS for remote use); never expose unauthenticated gRPC publicly.
4. Run English and Spanish real-model smoke, then the same consented/synthetic
   corpus through all backends. Record cold/warm latency, failures, WER, audio
   durations/RTF, WAV artifacts for blinded listening, model/voice versions and
   hardware, with fallback disabled for attributed Riva measurements.
5. Inject server unavailable, timeout, malformed/empty output and unsupported
   language during an actual call. Measure added dead air, cancellation/barge-in,
   and confirm the fallback voices support the caller's language. A Python test
   alone cannot certify caller-visible continuity.
6. Require a new go/no-go review before event freeze. Revert to defaults by
   selecting STT_PRIMARY_BACKEND=whisper and the existing TTS_BACKEND.
