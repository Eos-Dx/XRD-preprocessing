FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS wheels
ARG TARGETARCH
COPY docker/fb27/requirements.txt /requirements.txt
RUN if [ "$TARGETARCH" = arm64 ]; then \
      apt-get update && apt-get install -y --no-install-recommends gcc g++ pkg-config; \
    fi
RUN if [ "$TARGETARCH" = arm64 ]; then \
      pip wheel --no-cache-dir --only-binary=:all: --no-binary=pyFAI \
        --config-settings=compile-args=-j2 --wheel-dir=/wheels -r /requirements.txt; \
    else \
      pip wheel --no-cache-dir --only-binary=:all: --wheel-dir=/wheels -r /requirements.txt; \
    fi

FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib FB27_RUNTIME=/runtime
WORKDIR /app
COPY docker/fb27/requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=bind,from=wheels,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt
COPY src/xrd_preprocessing ./xrd_preprocessing
COPY docker/fb27/api.py .
ARG REVISION=unknown
LABEL org.opencontainers.image.revision=$REVISION \
      org.opencontainers.image.source="https://github.com/Eos-Dx/XRD-preprocessing"
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
