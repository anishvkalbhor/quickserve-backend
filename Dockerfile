# QuickServe API image.
#
# Default: the hosted profile (no torch): built-in order engine + hosted
# speech-to-text (ASR_BACKEND=hosted). Runs on a free Hugging Face Space (CPU).
# For the local fine-tuned Whisper instead, build with  --build-arg REQUIREMENTS=ml
# (several GB, needs a GPU host and the merged model mounted at WHISPER_MODEL_DIR).
FROM python:3.11-slim

ARG REQUIREMENTS=base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

# ffmpeg: converts uploaded audio formats the speech API does not take
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/ requirements/
RUN pip install -r requirements/${REQUIREMENTS}.txt

COPY src/ src/
COPY scripts/menu_seed.py scripts/menu_seed.py
COPY seed/ seed/

# Production defaults; every one can be overridden by the host's env/secrets.
ENV ENVIRONMENT=production \
    ASR_BACKEND=hosted \
    NLU_MODE=hybrid \
    LLM_WARMUP_ENABLED=false \
    PORT=7860

# Hugging Face Spaces runs containers as uid 1000 and routes to port 7860
RUN useradd -m -u 1000 appuser
USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/api/health', timeout=4)"

CMD ["sh", "-c", "uvicorn quickserve.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
