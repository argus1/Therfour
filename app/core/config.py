"""Application configuration loaded from environment variables or a .env file."""

from __future__ import annotations

from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # The shared dotenv also contains Compose/build-only GPU parameters.
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_name: str = "Therfour"
    app_version: str = "0.1.0"
    debug: bool = False

    # Opt-in, bounded content-free showcase capture; new output file per run/worker.
    gpu_telemetry_enabled: bool = False
    gpu_telemetry_output: str = "benchmarks/results/gpu-telemetry.jsonl"
    gpu_telemetry_interval_s: float = Field(default=1.0, ge=0.5, le=60)
    gpu_telemetry_max_samples: int = Field(default=3600, ge=1, le=86400)

    # ── Twilio ───────────────────────────────────────────────────────────────
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    # Public hostname used to construct the wss:// URL returned in TwiML.
    public_host: str = "localhost"
    # Opt-in Twilio test-only boundary; private Asterisk behavior is independent.
    telephony_sandbox_enabled: bool = False
    # Exact external HTTPS origin (including explicit port, if any), never Host/X-Forwarded-*.
    telephony_public_origin: str = ""
    telephony_approved_callers: str = ""
    # Demo-only: accept any well-formed E.164 caller (still signed, rate-limited, call-capped).
    telephony_allow_any_caller: bool = False
    telephony_outbound_allowlist: str = ""
    telephony_call_timeout_s: float = Field(default=300, ge=1, le=300)
    telephony_start_timeout_s: float = Field(default=10, ge=1, le=30)
    telephony_max_frame_bytes: int = Field(default=16384, ge=1024, le=65536)
    telephony_max_audio_bytes: int = Field(default=6400, ge=160, le=8000)
    telephony_max_body_bytes: int = Field(default=16384, ge=1024, le=65536)
    # Simultaneous admitted sandbox calls per worker. Each admitted call still has its own
    # grant, token, deadline and replay record; raise only after a load test of the host.
    telephony_max_concurrent_calls: int = Field(default=1, ge=1, le=8)
    # Per-source token bucket for sandbox entry points (refill/minute, burst capacity).
    telephony_rate_per_minute: int = Field(default=10, ge=1, le=60)
    telephony_rate_burst: int = Field(default=5, ge=1, le=10)
    telephony_test_opener: str = Field(
        default="This is a non-production automated test, not a live support service.",
        min_length=1, max_length=500,
    )

    @field_validator("telephony_public_origin")
    @classmethod
    def validate_telephony_origin(cls, value: str) -> str:
        if not value:
            return value  # Empty is safe: admission fails closed when enabled.
        try:
            url = urlsplit(value)
            valid = (
                url.scheme == "https" and bool(url.hostname)
                and value == f"https://{url.netloc}" and not url.netloc.endswith(":")
                and url.username is None and url.password is None
                and not url.path and not url.query and not url.fragment
                and not any(c.isspace() for c in value)
                and value.isascii()
                and not any(ord(c) < 32 or c in "\\\"'<>" for c in value)
            )
            _ = url.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("TELEPHONY_PUBLIC_ORIGIN must be an exact HTTPS origin without a trailing slash")
        return value

    # Private Asterisk/ARI integration; requires one application worker.
    asterisk_enabled: bool = False
    asterisk_ari_url: str = "http://127.0.0.1:8088/ari"
    asterisk_ari_username: str = "therfour"
    asterisk_ari_password: SecretStr = SecretStr("")
    asterisk_ari_app: str = "therfour"
    asterisk_media_connection: str = "therfour-media"
    asterisk_media_username: str = "therfour-media"
    asterisk_media_password: SecretStr = SecretStr("")
    # Exact authenticated PJSIP endpoint names, not caller-ID numbers.
    asterisk_allowed_endpoints: str = ""
    # Exact model target -> extension in an isolated, trunk-free context.
    asterisk_transfer_targets: dict[str, str] = Field(default_factory=dict)
    asterisk_transfer_context: str = "therfour-transfer"
    asterisk_call_timeout_s: float = Field(default=300, ge=1, le=300)
    asterisk_media_timeout_s: float = Field(default=10, ge=1, le=30)
    asterisk_flow_timeout_s: float = Field(default=30, ge=1, le=60)
    asterisk_max_frame_bytes: int = Field(default=6400, ge=160, le=65500)
    # Enables /calls/transfer/harness integration endpoint for transfer simulation.
    transfer_harness_enabled: bool = False
    # Enables /calls/simulation/report endpoint for simulation report generation.
    simulation_harness_enabled: bool = False
    # Allows non-emergency custom transfer targets from directives/harness.
    transfer_allow_custom_targets: bool = False
    # Comma-separated allowlist for custom PSTN transfer targets (E.164 only).
    transfer_allowed_numbers: str = ""
    # Comma-separated allowlist for SIP domains (e.g. help.example.com).
    transfer_allowed_sip_domains: str = ""
    # strict: reject metadata for PSTN targets; compat: keep metadata in logs.
    transfer_metadata_mode: Literal["strict", "compat"] = "compat"
    # Require verbal caller confirmation before executing a 911/988 transfer.
    transfer_confirmation_required: bool = True
    # Post-call re-engagement behavior for 911/988 transfers:
    # - off: never request post-call reopening
    # - auto: always request reopening after operator disconnects
    # - prompt: ask the caller before transfer whether Therese should reopen
    transfer_post_call_reopen_mode: Literal["off", "auto", "prompt"] = "off"
    # Controls whether custom (non-911/988) transfers are selected from the
    # transfer services catalog file.
    transfer_services_enabled: bool = True
    # JSON file describing allowed custom transfer services and their use cases.
    transfer_services_config_path: str = "app/core/transfer_services.json"
    # Post-call re-engagement behavior for custom transfers:
    # - off: never reopen after destination disconnects
    # - auto: always reopen after destination disconnects
    # - prompt: ask caller before transfer whether Therese should reopen
    transfer_custom_post_call_reopen_mode: Literal["off", "auto", "prompt"] = "off"
    # Deprecated compatibility flag. If true and mode is "off", behavior maps to
    # "auto" to preserve previous deployments.
    transfer_stay_on_line_enabled: bool = False
    # Enables randomized call openers/terminators from call flow phrase catalog.
    call_flow_phrases_enabled: bool = True
    # JSON file containing opener/terminator phrase lists.
    call_flow_phrases_config_path: str = "app/core/call_flow_phrases.json"
    # Delay between terminator and each "Are you still there?" round.
    call_end_presence_delay_s: float = 12.0
    # Number of "Are you still there?" rounds before ending call.
    call_end_presence_rounds: int = 2

    # ── STT – faster-whisper ─────────────────────────────────────────────────
    whisper_model: str = "small"
    whisper_device: Literal["cpu", "cuda", "auto"] = "cpu"
    # Explicit supported types are honored; auto/unsupported types negotiate
    # against CTranslate2's runtime capabilities. CUDA errors retry once on CPU.
    whisper_compute_type: str = "int8"
    # CTranslate2 replicas. 1 serializes decodes under one lock (previous behavior);
    # >1 lets that many callers decode in parallel at the cost of extra model memory.
    whisper_num_workers: int = Field(default=1, ge=1, le=8)
    # None → auto-detect; set to e.g. "en" to force a language
    whisper_language: Optional[str] = None
    whisper_fallback_enabled: bool = True
    whisper_primary_beam_size: int = 5
    whisper_fallback_beam_size: int = 1
    stt_min_text_characters: int = 2
    stt_min_quality_score: float = 0.25
    # STT Confidence thresholding for low-confidence handling
    # Confidence below this threshold triggers confirmation flow (0.0-1.0)
    stt_low_confidence_threshold: float = 0.75
    # Maximum retry attempts for low-confidence confirmations
    stt_max_retries: int = 3
    # "whisper" is the primary backend; set to "sherpa" to use Sherpa-ONNX directly.
    stt_primary_backend: Literal["whisper", "sherpa", "riva"] = "whisper"
    # Fall back to Sherpa-ONNX when all Whisper decode attempts are exhausted.
    stt_sherpa_fallback_enabled: bool = True
    # Directory that contains encoder.int8.onnx and decoder.int8.onnx for Sherpa.
    sherpa_model_dir: str = "models/sherpa"
    # Path to the tokens.txt file for the Sherpa model.
    sherpa_tokens_path: str = "models/sherpa/tokens.txt"
    # Number of CPU threads used by the Sherpa-ONNX recognizer.
    sherpa_num_threads: int = 1

    # ── VAD – Silero ─────────────────────────────────────────────────────────
    vad_enabled: bool = True
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 300
    vad_speech_pad_ms: int = 96
    vad_preroll_ms: int = 96

    # ── TTS ──────────────────────────────────────────────────────────────────
    tts_backend: Literal[
        "piper", "piper_tensorrt", "f5_http", "f5_mlx_local", "f5_cuda_local", "riva", "polly",
    ] = "f5_http"
    tts_fallback_backend: Literal["none", "piper"] = "piper"
    # Optional Amazon Polly (needs boto3 and AWS credentials; not used by default).
    polly_voice_id: str = "Joanna"
    polly_engine: Literal["standard", "neural", "long-form", "generative"] = "neural"
    polly_region: str = "us-east-1"
    polly_timeout_s: float = Field(default=5.0, gt=0, le=30)
    # Optional external Riva gRPC services. No SDK/model import on default paths.
    riva_asr_server: str = "localhost:50051"
    riva_tts_server: str = "localhost:50052"
    riva_timeout_s: float = Field(default=1.0, gt=0, le=10)
    riva_use_ssl: bool = False
    riva_ssl_cert: Optional[str] = None
    riva_default_language: str = "en"
    # Explicit deployed-language allowlist, not a claim about all Riva models.
    riva_language_codes: dict[str, str] = Field(default_factory=lambda: {
        "en": "en-US", "es": "es-US",
    })
    # Per-locale Riva voice names; empty lets the server select a matching voice.
    riva_tts_voices: dict[str, str] = Field(default_factory=dict)
    # Optional CUDA backend; dependencies are not needed by Piper/HTTP/MLX.
    f5_cuda_model: str = "F5TTS_v1_Base"
    f5_cuda_device: str = "cuda"
    f5_cuda_ref_audio_path: str = ""
    # Supply the exact transcript to avoid implicit Whisper downloads/transcription.
    f5_cuda_ref_audio_text: str = ""
    f5_cuda_nfe_step: int = Field(default=32, ge=1)
    f5_cuda_cfg_strength: float = Field(default=2.0, ge=0)
    f5_cuda_speed: float = Field(default=1.0, gt=0)
    f5_cuda_seed: int = Field(default=42, ge=0)
    f5_cuda_preload: bool = True
    f5_cuda_warmup_text: str = "Warming up the synthesis engine."
    # f5-tts-mlx model name (HuggingFace repo id); only used when tts_backend="f5_mlx_local"
    f5_mlx_model: str = "lucasnewman/f5-tts-mlx"
    # F5 HTTP endpoint that accepts {text, voice, language, options}
    f5_tts_endpoint: str = "http://localhost:8880/synthesize"
    f5_tts_voice: str = "en_default"
    f5_tts_timeout_s: float = 30.0
    f5_tts_sample_rate: int = 24000

    # Piper fallback/default backend settings
    # Legacy single-model path used when no voice catalog entry is resolved.
    piper_model_path: str = "models/piper/en_US-libritts_r-medium.onnx"
    # Default Piper voice id selected when voice is omitted or unsupported.
    piper_default_voice_id: str = "en-US-libritts-r-medium"
    # JSON catalog path that maps Piper voice ids/aliases to model paths.
    piper_voices_config_path: str = "app/core/piper_voices.json"
    piper_binary: str = "piper"
    # Opt-in: keep each Piper voice loaded in-process instead of spawning a CLI per
    # utterance. Falls back to the subprocess on any failure. piper_use_cuda needs
    # onnxruntime-gpu; without it the session silently stays on CPU (logged).
    piper_inprocess_enabled: bool = False
    piper_use_cuda: bool = False
    # Threads available to blocking TTS calls (all backends share one pool).
    tts_executor_workers: int = Field(default=2, ge=1, le=16)
    # Experimental opt-in, ready cached engines only; original Piper always backs up.
    piper_tensorrt_cache_dir: str = "models/piper/tensorrt"
    piper_tensorrt_binary: str = "trtexec"
    piper_tensorrt_timeout_s: float = Field(default=30, gt=0, le=300)

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: Literal["ollama", "lmstudio", "openai", "nim"] = "ollama"
    # Request timeout shared by all LLM providers.
    llm_timeout: float = 60.0
    # Keep this separate so LM Studio can be phased out for a custom interface later.
    llm_temperature: float = 0.0
    llm_max_history_messages: int = 8

    # ── LLM – Ollama ─────────────────────────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    # Name Ollama knows the model by (used in every /api/chat request).
    ollama_model: str = "qwen3.5-35b-a3b:q2-k-xl"
    ollama_timeout: float = 60.0
    # Unset values preserve the model/server defaults. 0 forces CPU, -1 requests
    # all layers, and positive values request partial GPU offload.
    ollama_num_gpu: Optional[int] = Field(default=None, ge=-1)
    ollama_num_ctx: Optional[int] = Field(default=None, ge=512)
    ollama_num_predict: Optional[int] = Field(default=None, ge=1)
    ollama_keep_alive: Optional[str] = None
    # Absolute or repo-relative path to the GGUF to register on first boot.
    # Leave empty to skip auto-registration (e.g. when using a pulled model).
    ollama_model_gguf_path: str = "models/llm/Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf"
    # How long (seconds) to wait for Ollama to become reachable on startup.
    ollama_ready_timeout: float = 120.0

    # ── LLM – LM Studio (temporary backend target) ─────────────────────────
    lmstudio_base_url: str = "http://10.0.0.132:1234/v1"
    lmstudio_model: str = "deepseek-r1-distill-qwen-7b-uncensored-reasoner-i1"

    # ── LLM – OpenAI (online) ───────────────────────────────────────────────
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""

    # ── LLM – NIM (explicit opt-in private OpenAI-compatible endpoint) ────────
    nim_base_url: str = "http://127.0.0.1:8000/v1"
    nim_model: str = Field(default="meta/llama-3.1-8b-instruct", min_length=1)
    nim_api_key: SecretStr = SecretStr("")
    nim_max_tokens: int = Field(default=256, ge=1, le=4096)

    @field_validator("nim_base_url")
    @classmethod
    def validate_nim_base_url(cls, value: str) -> str:
        """Require an explicit HTTP endpoint without embedded credentials."""
        value = value.strip()
        try:
            url = urlsplit(value)
            valid = (
                url.scheme in {"http", "https"} and bool(url.hostname)
                and url.username is None and url.password is None
                and not url.query and not url.fragment
                and not any(char.isspace() for char in value)
            )
            _ = url.port  # Reject malformed/out-of-range ports, too.
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("NIM_BASE_URL must be an HTTP(S) base URL without credentials, query, or fragment")
        return value.rstrip("/")

    @field_validator("nim_model")
    @classmethod
    def validate_nim_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("NIM_MODEL must not be blank")
        return value

    # ── Translation sandwich (non-English callers vs the English RAG corpus) ──
    # off: answer directly in the caller's language; rag_only: bridge through
    # English only on turns that will use RAG; always: bridge every turn.
    translation_sandwich_mode: Literal["off", "rag_only", "always"] = "rag_only"
    # Recent chat messages translated to English per bridged turn.
    translation_history_window: int = Field(default=4, ge=1, le=16)
    translation_timeout_s: float = Field(default=20.0, gt=0, le=120)

    # ── RAG ─────────────────────────────────────────────────────────────────
    rag_enabled: bool = False
    rag_config_path: str = "app/core/rag_config.json"
    # Play short filler audio while RAG-backed response generation is in progress.
    rag_waiting_audio_enabled: bool = False
    # Delay before filler audio starts so short retrievals do not get interrupted.
    rag_waiting_audio_delay_s: float = 0.35
    # Directory containing phrase and ambient wav assets used during RAG wait time.
    rag_waiting_audio_assets_dir: str = "app/assets/waiting_audio"
    # Interrupt active assistant generation/playback when caller speech resumes.
    turn_interrupt_enabled: bool = True
    # Enable per-turn routing between rapport, info gathering, and RAG-eligible modes.
    turn_strategy_router_enabled: bool = True
    # Force no-RAG mode for rapport-building turns.
    turn_strategy_no_rag_for_rapport: bool = True
    # Force no-RAG mode for information-gathering turns.
    turn_strategy_no_rag_for_info_gathering: bool = True
    # Force no-RAG mode for understanding-check turns.
    turn_strategy_no_rag_for_understanding_check: bool = True
    # Allow retrieval during explanation turns when understanding gaps are detected.
    turn_strategy_rag_optional_for_explanation: bool = True
    # Emit debug logs for selected turn strategy and RAG usage.
    turn_strategy_debug_logging: bool = True
    # Logs caller speech/replies/destinations verbatim. Keep false except for
    # local debugging with synthetic data; retained logs must stay content-free.
    log_call_content: bool = False
    # Opt-in demo-backup recording (app/services/call_recorder.py). Empty disables it.
    # Recording stops once this many call-*.wav files exist in the directory.
    call_recording_dir: str = ""
    call_recording_max_calls: int = Field(default=1, ge=1, le=20)
    call_recording_max_seconds: int = Field(default=300, ge=10, le=600)


    # ── Audio pipeline ───────────────────────────────────────────────────────
    # Twilio Media Streams deliver μ-law audio at 8 kHz.
    audio_sample_rate_twilio: int = 8000
    # Whisper expects 16 kHz.
    audio_sample_rate_whisper: int = 16000
    # Seconds of silence after the last received chunk before a turn is processed.
    silence_timeout_s: float = 1.5
    # Discard utterances shorter than this to avoid spurious transcriptions.
    min_audio_duration_s: float = 0.3


settings = Settings()
