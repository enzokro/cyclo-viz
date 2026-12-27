# `cyclo_viz` (Python)

Interactive WebGL2 / Canvas2D visualizer and production FastAPI server for cyclostationary signal processing — live at [https://cycloviz.com](https://cycloviz.com).

Built on [`cyclo_learn`](../cyclo_learn) for exact discrete-time theory and blind higher-order cumulants, with automatic acceleration through the pure-Rust [`cyclo-viz`](../../crates/cyclo_viz) native extension when installed (falling back cleanly to PyTorch CPU, Apple Silicon MPS, or CUDA).

## Quickstart

```bash
pip install -e ./packages/cyclo_learn -e ./packages/cyclo_viz
python -m cyclo_viz --open         # http://127.0.0.1:8777
```

## Production environment variables

- `CYCLO_BACKEND`: `auto` (default: Rust native on CPU if built, else PyTorch), `rust`, or `torch`
- `CYCLO_DEVICE`: `auto`, `cpu`, `mps`, or `cuda`
- `CYCLO_THREADS`: CPU compute thread count (default `4` in Docker)
- `CYCLO_COMPUTE_WORKERS`: concurrent CPU compute pool workers (`2` in Docker; always `1` on MPS/CUDA)
- `CYCLO_MAX_WS`: max concurrent WebSocket sessions (`24` in production)
- `CYCLO_IDLE_TIMEOUT`: idle WebSocket timeout in seconds (`900`)
- `CYCLO_ALLOW_UPLOADS`: `0` by default (public file uploads disabled)

## License & Citation

MIT License — see `LICENSE` and `CITATION.cff` in the repository root.
