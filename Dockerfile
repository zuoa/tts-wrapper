# ==============================================================================
# Production Dockerfile for NVIDIA Jetson Orin (JetPack 6.x / L4T R36.x, ARM64)
# ==============================================================================
# Build on Jetson Orin:
#   docker build -t qwen3-tts-jetson:latest .
# Optional China PyPI mirror:
#   docker build --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple -t qwen3-tts-jetson:latest .
# Optional custom JetPack 6 base image:
#   docker build --build-arg BASE_IMAGE=dustynv/l4t-pytorch:r36.4.0 -t qwen3-tts-jetson:latest .

ARG BASE_IMAGE=dustynv/l4t-pytorch:r36.4.0

# ---------- Stage 1: Build React Frontend ----------
FROM node:22-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ---------- Stage 2: Jetson Orin L4T Runtime ----------
FROM ${BASE_IMAGE} AS runtime

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG JETSON_PIP_INDEX=https://pypi.jetson-ai-lab.io/jp6/cu126

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    TTS_DATA_DIR=/data \
    TTS_STATIC_DIR=/app/static \
    TTS_DEFAULT_MODEL=Qwen/Qwen3-TTS-12Hz-0.6B-Base \
    TTS_ENGINE=qwen3 \
    TTS_DEVICE=auto \
    TTS_DTYPE=auto \
    TTS_ATTN_IMPLEMENTATION=auto \
    TTS_USE_FASTER_ENGINE=true \
    PYTHONPATH=/app/backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Pin pre-installed L4T CUDA PyTorch / TorchAudio so pip never overwrites them with CPU wheels
COPY requirements-jetson.txt ./
RUN python3 -c "import importlib.metadata as m; \
    lines = []; \
    [lines.append(f'{p}=={m.version(p)}') for p in ['torch', 'torchaudio', 'torchvision'] if any(d.metadata.get('Name', '').lower() == p for d in m.distributions())]; \
    open('/tmp/l4t-constraints.txt', 'w').write('\n'.join(lines) + '\n'); \
    print('Pinned L4T packages:\n' + '\n'.join(lines))"

RUN pip3 install --upgrade pip && \
    pip3 install \
      -i "${PIP_INDEX_URL}" \
      --extra-index-url "${JETSON_PIP_INDEX}" \
      -c /tmp/l4t-constraints.txt \
      -r requirements-jetson.txt && \
    (pip3 install -i "${PIP_INDEX_URL}" --no-deps clearvoice==0.1.2 yamlargparse rotary_embedding_torch==0.8.3 python_speech_features==0.6 pydub torchinfo || true) && \
    rm -f /tmp/l4t-constraints.txt

# Copy backend source & built frontend bundle
COPY backend/ /app/backend/
COPY scripts/ /app/scripts/
COPY --from=frontend-builder /frontend/dist /app/static

RUN mkdir -p /data/models /data/voices

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/healthz || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
