FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Piper TTS binary
ARG PIPER_VERSION=2023.11.14-2
ARG TARGETARCH
RUN set -eux; \
    case "${TARGETARCH}" in \
    amd64) PIPER_ARCH="x86_64" ;; \
    arm64) PIPER_ARCH="aarch64" ;; \
    *) echo "Unsupported TARGETARCH: ${TARGETARCH}"; exit 1 ;; \
    esac; \
    wget -q "https://github.com/rhasspy/piper/releases/download/${PIPER_VERSION}/piper_linux_${PIPER_ARCH}.tar.gz" -O /tmp/piper.tar.gz; \
    tar -xzf /tmp/piper.tar.gz -C /usr/local/bin --strip-components=1; \
    rm /tmp/piper.tar.gz

WORKDIR /app

COPY requirements.txt requirements-bench.txt ./
ARG INSTALL_BENCHMARK_DEPS=false
# Silero VAD runs on CPU; Whisper uses CTranslate2, not CUDA PyTorch.
RUN set -eux; \
    pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu; \
    pip install --no-cache-dir -r requirements.txt; \
    if [ "${INSTALL_BENCHMARK_DEPS}" = "true" ]; then \
    pip install --no-cache-dir -r requirements-bench.txt; \
    fi; \
    pip check

# Directory for downloaded Piper voice models
RUN mkdir -p models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# CUDA user-space libraries for faster-whisper/CTranslate2. The host driver and
# nvidia-smi are injected by NVIDIA Container Toolkit, not installed here.
FROM base AS gpu
COPY requirements-cuda.txt ./
RUN pip install --no-cache-dir -r requirements-cuda.txt && pip check
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64
COPY . .

# Keep plain docker build and the default Compose deployment CPU-only.
FROM base AS cpu
COPY . .
