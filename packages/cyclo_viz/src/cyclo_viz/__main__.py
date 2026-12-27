"Run the visualizer:  python -m cyclo_viz  [--port 8777] [--device auto|cpu|mps|cuda] [--workers 1]"
import argparse
import os
import webbrowser


def main():
    try:
        import uvicorn

        from . import server
    except ImportError as e:              # the toolbox needs only torch; the visualizer's server needs more
        raise SystemExit(f"the visualizer needs its web server: pip install 'cyclo-viz[viz]' ({e.name} is missing)")
    ap = argparse.ArgumentParser(description="CycloViz · a living visualizer of cyclostationary signals")
    ap.add_argument("--host", default=os.environ.get("CYCLO_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CYCLO_PORT", "8777")))
    ap.add_argument("--device", default=os.environ.get("CYCLO_DEVICE", "auto"),
                    help="torch device for the estimators (auto/cpu/mps/cuda)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CYCLO_WORKERS", "1")),
                    help="uvicorn worker processes (set CYCLO_STORE_DIR when > 1)")
    ap.add_argument("--open", action="store_true", help="open a browser tab")
    a = ap.parse_args()
    os.environ["CYCLO_DEVICE"] = a.device
    server.DEVICE = a.device
    if a.open:
        webbrowser.open(f"http://{a.host}:{a.port}/")
    target = "cyclo_viz.server:app" if a.workers > 1 else server.app
    uvicorn.run(target, host=a.host, port=a.port, workers=a.workers, log_level="warning")


if __name__ == "__main__":
    main()
