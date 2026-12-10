ARG BUILD_FROM=python:3.11-slim
FROM ${BUILD_FROM}

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHRONOSCAST_DATA_DIR=/data \
    HF_HOME=/data/hf \
    CHRONOSCAST_DEVICE=cpu \
    CHRONOSCAST_MODEL_ID=amazon/chronos-3-tiny

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.7,<3" \
    && pip install --no-cache-dir "git+https://github.com/Booyaka101/chronoscast.git@v1.0.0" \
    && mkdir -p /data

COPY run.sh /run.sh
RUN chmod a+x /run.sh

EXPOSE 8790

ENTRYPOINT ["/run.sh"]
