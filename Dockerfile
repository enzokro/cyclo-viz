# Production image for CycloViz (multi-stage: Rust native DSP core + Python CPU PyTorch app).
# For CUDA GPU hosts, build with:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t cyclo-viz:cuda .
FROM rust:1.85-slim AS rust-builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends python3-minimal \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

RUN cargo build --release -p cyclo-viz-py

FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    RAYON_NUM_THREADS=4 \
    CYCLO_THREADS=4 \
    CYCLO_COMPUTE_WORKERS=2 \
    CYCLO_BACKEND=auto \
    CYCLO_DEVICE=auto \
    CYCLO_ALLOW_UPLOADS=0 \
    CYCLO_MAX_WS=24 \
    CYCLO_IDLE_TIMEOUT=900 \
    CYCLO_STATIC_MAX_AGE=0 \
    CYCLO_ERRATA_PATH=/app/docs/errata.md \
    CYCLO_WORKERS=1

WORKDIR /app

# Install PyTorch first from the chosen index so layer caching keeps rebuilds fast
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX}" "torch>=2.10"

COPY pyproject.toml setup.py MANIFEST.in README.md LICENSE ./
COPY docs/errata.md ./docs/errata.md
COPY cyclo ./cyclo
COPY packages ./packages
COPY --from=rust-builder /build/target/release/lib_native.so /tmp/_native.abi3.so

RUN pip install --no-cache-dir ".[viz]" \
    && cp /tmp/_native.abi3.so "$(python -c 'import cyclo_viz, pathlib; print(pathlib.Path(cyclo_viz.__file__).parent)')/_native.abi3.so" \
    && rm -f /tmp/_native.abi3.so \
    && useradd --create-home --uid 10001 cyclo \
    && chown -R cyclo:cyclo /app

USER cyclo

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz', timeout=3)"

CMD ["sh", "-c", "exec uvicorn cyclo_viz.server:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${CYCLO_WORKERS:-1} --ws-ping-interval 20 --ws-ping-timeout 20 --proxy-headers --forwarded-allow-ips='*'"]
