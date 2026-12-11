# Therfour

**Multilingual Voice Agent for Harm Reduction**

Therfour is a modular, open-source backend for telephone-based [harm-reduction
and harm-prevention](https://doi.org/10.1080/13811118.2020.1823916) helplines. It connects to a phone call via
[Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams), runs
all AI inference locally, and returns synthesised speech – no data ever leaves
your infrastructure.


https://github.com/user-attachments/assets/c059f2bb-b867-4151-9b43-f74eb6434d6a


```mermaid
flowchart TD
     Caller[Caller] --> Twilio[Twilio]
     Twilio --> Inbound["/calls/inbound (TwiML)"]
     Inbound --> Stream["WebSocket /calls/stream"]

     subgraph Session[CallSession]
          direction TB
          Decode["mu-law 8 kHz -> float 16k"]
          STT["faster-whisper"]
          LLM["Ollama LLM"]
          TTS["Piper TTS"]
          Encode["float 22k -> mu-law 8 kHz"]
          Decode --> STT --> LLM --> TTS --> Encode
     end

     Stream --> Decode
     STTHint[STT] -.-> STT
     LLMHint["Local LLM (harm-reduction prompt)"] -.-> LLM
     TTSHint[TTS] -.-> TTS
     Encode --> ReturnAudio[Audio sent back to caller]
```

## Tech stack

| Layer       | Library / Tool                                                          |
| ----------- | ----------------------------------------------------------------------- |
| Web server  | [FastAPI](https://fastapi.tiangolo.com) + Uvicorn                       |
| Telephony   | [Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams) |
| STT         | [faster-whisper](https://github.com/SYSTRAN/faster-whisper)             |
| TTS         | [Piper](https://github.com/rhasspy/piper)                               |
| LLM         | [Ollama](https://ollama.com) (local, any model)                         |
| Audio codec | Python `audioop` / `audioop-lts` + SciPy                                |

## Quick start

### Prerequisites

- Python 3.11+
- Piper 1.9+ (`pip install "piper-tts>=1.9,<2"`; provides the `piper` command)
- [Ollama](https://ollama.com) running locally with your chosen model pulled
- A Twilio account with a voice-capable phone number

### 1 – Install Python dependencies

```bash
pip install -r requirements.txt
```

### 2 – Download Piper voice models

```bash
mkdir -p models
# English (US) – libritts_r medium voice (default)
wget -q https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx \
     -O models/en_US-libritts_r-medium.onnx
wget -q https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json \
     -O models/en_US-libritts_r-medium.onnx.json

# English (US) – amy medium voice. Requires Piper 1.5+; use this revision, the
# older v1.0.0 file is a different model. Already tracked in models/piper/.
wget -q https://huggingface.co/rhasspy/piper-voices/resolve/3aa81dc90fa03bbac332095ba85e1f705d495d13/en/en_US/amy/medium/en_US-amy-medium.onnx \
     -O models/piper/en_US-amy-medium.onnx
wget -q https://huggingface.co/rhasspy/piper-voices/resolve/3aa81dc90fa03bbac332095ba85e1f705d495d13/en/en_US/amy/medium/en_US-amy-medium.onnx.json \
     -O models/piper/en_US-amy-medium.onnx.json
```

### 3 – Pull an Ollama model

```bash
ollama pull llama3.2:3b   # ~2 GB; swap for any model you prefer
```

### 4 – Configure environment

```bash
cp .env.example .env
# Edit .env – at minimum set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, PUBLIC_HOST
```

### 5 – Start the server

```bash
uvicorn app.main:app --reload
```

Expose the server to the internet (e.g. via [ngrok](https://ngrok.com)) and
configure your Twilio phone number to send voice webhooks to
`https://<your-host>/calls/inbound`.

### Docker Compose

The default stack is CPU-only. For opt-in NVIDIA GPU passthrough, host toolkit
setup, validation commands, and fallback instructions, see
[Documentation/NVIDIA.md](Documentation/NVIDIA.md).

For private synthetic sandbox validation, the opt-in
[docker-compose.sandbox.yml](docker-compose.sandbox.yml) profile must be applied
last. It removes public model access and provider credentials; it is **not** a
public telephony deployment. See the [telephony evaluation](Documentation/Telephony-evaluation.md),
[shared topology](Documentation/shared-runtime-topology.md), and
[sandbox runbook](Documentation/telephony-sandbox-runbook.md) for security gates,
Twilio versus Asterisk recommendations and remaining cloud/live-call validation.

For opt-in private SIP calls, see [Asterisk setup](Documentation/Asterisk.md) and
the [PBX examples](config/asterisk/extensions.conf). The native media/ARI adapter
requires Asterisk 22 LTS >=22.8, one application worker, authenticated test peers
and private TLS routing. Live SIP acceptance remains to be verified.

For optional local F5-TTS CUDA synthesis, startup warm-up, Piper fallback and
verified demo-host latency/listening artifacts, see
[Documentation/F5-CUDA.md](Documentation/F5-CUDA.md).

The optional Riva ASR/TTS prototype is disabled by default and currently a
**no-go on the demo host**. Requirements, blockers, fallback behavior and the
resume gate are in [Documentation/Riva-evaluation.md](Documentation/Riva-evaluation.md).
The [NeMo / NIM evaluation](Documentation/NeMo-NIM-evaluation.md) selects one
offline ASR NIM using that existing adapter, recommends an Ohio EC2 test host,
and defines audio-file verification before telephony. Model deployment remains
gated on NVIDIA entitlement/access; no real NIM smoke or
comparative benchmark has run.

For issue #14's separate **LLM NIM** hardware assessment, see
[Documentation/NIM-LLM-evaluation.md](Documentation/NIM-LLM-evaluation.md).
The selected Llama 3.1 8B candidate does not fit the local RTX 2080 Ti;
an isolated Ohio `g6e.2xlarge` (L40S) is recommended conditionally. Access,
domain-use/license approval and live benchmarking remain open;
Ollama stays the default. A shared Ohio GPU host is now provisioned and the NIM
client is opt-in; model downloads/deployment still require approval. See the
[EC2 runtime record](Documentation/EC2-NIM-runtime.md) for security, automatic
stop, measured hardware, validation evidence, and remaining gates.

The optional TensorRT Piper pilot is also **no-go for the demo**: real conversion
is blocked by a dynamic model operator. Cache guards, existing-Piper fallback,
baseline latency/memory evidence and remaining quality gates are documented in
[Documentation/TensorRT-pilot.md](Documentation/TensorRT-pilot.md). Default
configuration and dependencies do not require TensorRT.

```bash
cp .env.example .env   # edit as above
docker compose up --build
```

Ollama and the application container are started together. Pull your model
inside the ollama container after first boot:

```bash
docker compose exec ollama ollama pull llama3.2:3b
```

## Project structure

```
app/
├── main.py                  # FastAPI application
├── core/
│   └── config.py            # Pydantic-settings configuration
├── models/
│   └── schemas.py           # Shared Pydantic schemas
├── api/routes/
│   ├── health.py            # GET /health
│   └── calls.py             # POST /calls/inbound  WS /calls/stream
└── services/
    ├── stt.py               # Speech-to-text  (faster-whisper)
    ├── tts.py               # Text-to-speech  (Piper)
    ├── llm.py               # LLM generation  (Ollama)
    └── telephony.py         # Audio pipeline + CallSession orchestrator
tests/
├── test_api.py
├── test_stt.py
├── test_tts.py
├── test_llm.py
└── test_telephony.py
```

## Running tests

```bash
pytest
```

## Swift migration (in progress)

To start moving server-side logic from Python to Swift, this repository now
includes a small Swift package at `swift-backend/` that mirrors shared response
models and the `/health` payload contract.

Run Swift tests:

```bash
cd swift-backend
swift test
```

## Configuration reference

All settings can be overridden via environment variables or a `.env` file.
See `.env.example` for the full list with descriptions.

| Variable                   | Default                               | Description                               |
| -------------------------- | ------------------------------------- | ----------------------------------------- |
| `WHISPER_MODEL`            | `small`                               | faster-whisper model size                 |
| `WHISPER_LANGUAGE`         | _(auto-detect)_                       | Pin transcription language                |
| `PIPER_BINARY`             | `piper`                               | Path to the Piper executable              |
| `PIPER_MODEL_PATH`         | `models/en_US-libritts_r-medium.onnx` | Piper fallback voice model path           |
| `PIPER_DEFAULT_VOICE_ID`   | `en-US-libritts-r-medium`             | Default Piper voice id                    |
| `PIPER_VOICES_CONFIG_PATH` | `app/core/piper_voices.json`          | Piper voice catalog config                |
| `OLLAMA_MODEL`             | `llama3.2:3b`                         | Ollama model tag                          |
| `OLLAMA_BASE_URL`          | `http://localhost:11434`              | Ollama API base URL                       |
| `SILENCE_TIMEOUT_S`        | `1.5`                                 | Seconds of silence before turn processing |
| `PUBLIC_HOST`              | `localhost`                           | Hostname used in the TwiML `<Stream>` URL |
