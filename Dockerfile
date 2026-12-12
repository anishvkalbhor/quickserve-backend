# Lightweight image: API + hosted ASR (no torch). For local Whisper,
# build with:  --build-arg REQUIREMENTS=ml
FROM python:3.11-slim

ARG REQUIREMENTS=base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements/ requirements/
RUN pip install --no-cache-dir -r requirements/${REQUIREMENTS}.txt

COPY src/ src/

# Hugging Face Spaces expects 7860; override PORT elsewhere.
ENV PORT=7860
EXPOSE 7860

RUN useradd -m appuser
USER appuser

CMD ["sh", "-c", "uvicorn quickserve.main:app --host 0.0.0.0 --port ${PORT}"]
