#!/usr/bin/env bash
# Run as the unprivileged evaluation user against a source-only deployment.
# This installs public client dependencies, NOT NIM servers or model weights.
set -euo pipefail
cd /opt/therfour-eval/work
evidence=/opt/therfour-eval/evidence
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip > "$evidence/client-install.log" 2>&1
.venv/bin/python -m pip install torch==2.5.1+cpu torchaudio==2.5.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu >> "$evidence/client-install.log" 2>&1
.venv/bin/python -m pip install -r requirements.txt -r requirements-riva.txt \
    >> "$evidence/client-install.log" 2>&1
.venv/bin/python -m pip check | tee "$evidence/client-pip-check.txt"
.venv/bin/python -m pip freeze > "$evidence/client-freeze.txt"

# Prevent fixture execution from fetching model weights or using real endpoints.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PIPER_DEFAULT_VOICE_ID=en-US-libritts-r-medium
export PIPER_VOICES_CONFIG_PATH=app/core/piper_voices.json
export TTS_BACKEND=piper PIPER_BINARY=piper
status=0
.venv/bin/python -m pytest \
    tests/test_riva.py tests/test_nim.py tests/test_llm_backends.py \
    tests/test_llm.py tests/test_rag.py tests/test_api.py \
    tests/test_stt.py tests/test_tts.py tests/test_docker_compose.py \
    -q -rs --junitxml="$evidence/client-tests.xml" \
    > "$evidence/client-tests.log" 2>&1 || status=$?
tail -60 "$evidence/client-tests.log"
if [[ "$status" -ne 0 ]]; then
    exit "$status"
fi
date --iso-8601=seconds > "$evidence/client-checks-complete.txt"
