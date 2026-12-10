FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHRONOSCAST_DATA_DIR=/app/data \
    HF_HOME=/app/data/hf

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" \
    && pip install --no-cache-dir . \
    && mkdir -p /app/data

EXPOSE 8790

ENTRYPOINT ["chronoscast", "serve", "--host", "0.0.0.0", "--port", "8790"]
