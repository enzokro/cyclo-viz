"Run the visualizer:  python -m cyclo_viz  [--port 8777] [--device auto|cpu|mps|cuda]"
import argparse
import webbrowser


def main():
    try:
        import uvicorn

        from . import server
    except ImportError as e:              # the toolbox needs only torch; the visualizer's server needs more
        raise SystemExit(f"the visualizer needs its web server: pip install 'cyclo-viz[viz]' ({e.name} is missing)")
    ap = argparse.ArgumentParser(description="cyclo · a living visualizer of cyclostationary signals")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--device", default="auto", help="torch device for the estimators (auto/cpu/mps/cuda)")
    ap.add_argument("--open", action="store_true", help="open a browser tab")
    a = ap.parse_args()
    server.DEVICE = a.device
    if a.open:
        webbrowser.open(f"http://{a.host}:{a.port}/")
    uvicorn.run(server.app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
