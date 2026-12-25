"""FastAPI app: static frontend, a schema endpoint, and one WebSocket per viewer.

Messages from the browser are JSON ({"op": …}); answers are binary frames (see `wire`).
Configuration and selection requests are coalesced latest-wins, so dragging a slider never
builds a backlog; the live stream runs alongside, sharing one compute lock.
"""
import asyncio
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import cyclo

from .engine import ANALYSIS, Session
from .errata import load_errata
from .presets import PRESETS
from .recording import MAX_BYTES, STORE
from .wire import pack

STATIC = Path(__file__).parent / "static"
DEVICE = os.environ.get("CYCLO_DEVICE") or None          # overridden by __main__ or tests
LIVE_FPS = 24
MAX_WS = int(os.environ.get("CYCLO_MAX_WS", "16"))       # 0 = unlimited
IDLE_TIMEOUT = float(os.environ.get("CYCLO_IDLE_TIMEOUT", "900"))  # seconds; 0 = disabled
STATIC_MAX_AGE = int(os.environ.get("CYCLO_STATIC_MAX_AGE", "0"))  # 0 = no-cache (ETag/304); >0 = prod max-age
MAX_N = int(os.environ.get("CYCLO_MAX_N", "0"))          # optional public cap on block length N (0 = uncapped)
ACTIVE_WS: set[WebSocket] = set()


class _CachedStatic(StaticFiles):
    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        if STATIC_MAX_AGE > 0:
            resp.headers["Cache-Control"] = f"public, max-age={STATIC_MAX_AGE}, stale-while-revalidate=86400"
        else:
            resp.headers["Cache-Control"] = "no-cache"
        return resp


app = FastAPI(title="cyclo · viz")
app.mount("/static", _CachedStatic(directory=STATIC), name="static")
# All GPU/MPS work — computing *and* moving results off the accelerator — happens on one thread:
# MPS/CUDA do not tolerate tensors being touched from several threads. HOS runs 100% on CPU on
# its own executor so blind carrier/cumulant estimation never blocks clicks, sliders, or live ticks.
TORCH = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torch")
HOS_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hos")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return resp


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
async def healthz():
    return JSONResponse({
        "status": "ok",
        "device": str(cyclo.get_device(DEVICE)),
        "active_ws": len(ACTIVE_WS),
        "max_ws": MAX_WS,
    })


def _analysis_schema():
    out = [asdict(p) for p in ANALYSIS]
    if MAX_N > 0:
        for p in out:
            if p["name"] == "n" and p.get("choices"):
                p["choices"] = [c for c in p["choices"] if c <= MAX_N] or [p["choices"][0]]
                if p["default"] > MAX_N:
                    p["default"] = p["choices"][-1]
    return out


def _clamp_analysis(analysis: dict | None) -> dict | None:
    if not analysis or MAX_N <= 0 or "n" not in analysis:
        return analysis
    n_param = next(p for p in ANALYSIS if p.name == "n")
    allowed = [c for c in (n_param.choices or []) if c <= MAX_N]
    if allowed and int(analysis["n"]) > MAX_N:
        analysis = {**analysis, "n": allowed[-1]}
    return analysis


@app.get("/api/schema")
async def api_schema():
    return JSONResponse({"signals": cyclo.schema(), "analysis": _analysis_schema(),
                         "presets": PRESETS, "device": str(cyclo.get_device(DEVICE))})


@app.get("/api/errata")
async def api_errata():
    return JSONResponse(load_errata())


@app.post("/api/recording")
async def api_recording(request: Request, name: str = "recording.tim"):
    """Upload a recording (the raw file as the body; `name` gives its format by extension). Answers
    its id, to configure a session with {"recording": id}, and what it holds."""
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_BYTES:
            return JSONResponse({"error": f"{name}: larger than the {MAX_BYTES >> 20} MB a recording may be"}, 413)
    try:
        key, rec = await asyncio.to_thread(STORE.add, bytes(raw), name)
    except (ValueError, OverflowError) as e:
        return JSONResponse({"error": str(e)}, 400)
    return JSONResponse({"id": key, **rec.info()})


@app.get("/api/recordings")
async def api_recordings():
    return JSONResponse(await asyncio.to_thread(STORE.list))


@app.delete("/api/recordings/{key}")
async def api_delete_recording(key: str):
    ok = await asyncio.to_thread(STORE.delete, key)
    if not ok:
        return JSONResponse({"error": f"recording {key!r} not found"}, 404)
    return JSONResponse({"deleted": key})


@app.get("/api/recordings/{key}/download")
async def api_download_recording(key: str, fmt: str = "tim"):
    try:
        rec = await asyncio.to_thread(STORE.get, key)
    except KeyError as e:
        return JSONResponse({"error": str(e)}, 404)
    stem = Path(rec.name).stem or "recording"
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem).strip("_") or "recording"
    fmt_l = fmt.lower().lstrip(".")
    try:
        if fmt_l == "bundle":
            payload = await asyncio.to_thread(
                cyclo.io.encode_sigmf_bundle, rec.x, safe, description=f"Uploaded capture {rec.name} ({len(rec.x)} samples)"
            )
            fname, media = f"{safe}_sigmf.zip", "application/zip"
        else:
            payload, ext, media = await asyncio.to_thread(cyclo.io.encode_signal, rec.x, fmt_l)
            fname = f"{safe}{ext}"
    except ValueError as e:
        return JSONResponse({"error": str(e)}, 400)
    return Response(content=payload, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


MAX_EXPORT_N = int(os.environ.get("CYCLO_MAX_EXPORT_N", str(1 << 20)))  # 1M samples (~8 MB cf32)


@app.post("/api/export")
async def api_export(request: Request):
    """Render a declarative scene spec (or package an uploaded recording) and download as
    `.tim`, `.npy`, `.cf32`, or a reproducible SigMF `.zip` bundle (`fmt="bundle"`)."""
    try:
        body = await request.json()
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"invalid JSON: {e}"}, 400)
    spec = body.get("spec")
    analysis = body.get("analysis") or {}
    fmt = str(body.get("fmt", "bundle")).lower().lstrip(".")
    stem = str(body.get("name", "cyclo_signal"))
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem).strip("_") or "cyclo_signal"
    n = int(body.get("n", analysis.get("n", 65536)))
    if not (1 << 10 <= n <= MAX_EXPORT_N):
        return JSONResponse({"error": f"n must be between 1024 and {MAX_EXPORT_N}"}, 400)

    def build_and_encode():
        if isinstance(spec, dict) and "recording" in spec:
            rec = STORE.get(spec["recording"])
            x = rec.x[:n] if n < len(rec.x) else rec.x
            desc = f"Capture {rec.name} ({len(x)} samples)"
            meta_spec = None
        elif isinstance(spec, dict):
            proc = cyclo.build(spec)
            x = proc.render(n, 0, "cpu")
            desc = f"Synthetic cyclo-viz signal ({len(x)} samples, seed={spec.get('seed', 0)})"
            meta_spec = spec
        else:
            raise ValueError("spec must be a declarative scene object")
        if fmt == "bundle":
            return cyclo.io.encode_sigmf_bundle(x, safe, spec=meta_spec, analysis=analysis, description=desc), f"{safe}_sigmf.zip", "application/zip"
        raw, ext, media = cyclo.io.encode_signal(x, fmt)
        return raw, f"{safe}{ext}", media

    try:
        payload, fname, media = await asyncio.to_thread(build_and_encode)
    except (KeyError, ValueError, TypeError) as e:
        return JSONResponse({"error": str(e)}, 400)
    return Response(content=payload, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    if MAX_WS > 0 and len(ACTIVE_WS) >= MAX_WS:
        await sock.send_text(json.dumps({
            "type": "error", "code": "busy",
            "message": f"Server at capacity ({MAX_WS} active sessions) — please retry shortly",
        }))
        await sock.close(code=1013, reason="Server busy")
        return
    ACTIVE_WS.add(sock)
    sess = Session(DEVICE)
    if MAX_N > 0 and sess.analysis["n"] > MAX_N:
        sess.configure(analysis=_clamp_analysis({"n": sess.analysis["n"]}))
    lock = asyncio.Lock()
    send_lock = asyncio.Lock()
    pending: dict[str, dict] = {}
    wake = asyncio.Event()
    state = {"playing": False, "alive": True}

    async def send_bytes(frame: bytes):
        async with send_lock:
            await sock.send_bytes(frame)

    async def send_text(text: str):
        async with send_lock:
            await sock.send_text(text)

    async def run(fn, *args):
        async with lock:
            return await asyncio.get_running_loop().run_in_executor(TORCH, lambda: fn(*args))

    async def compute(kind, fn, *args):
        "Run fn on the torch thread and serialise its (meta, arrays) there too."
        def job():
            meta, arrays = fn(*args)
            return meta, pack(kind, meta, arrays)
        return await run(job)

    async def fail(e):
        traceback.print_exc()
        await send_text(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))

    async def select(sel):
        _, frame = await compute("selection", sess.select, sel["f"], sel["alpha"], sel["conj"])
        await send_bytes(frame)

    hos_ctx: dict[str, object] = {"ctx": None}
    hos_wake = asyncio.Event()

    async def hos_worker():
        "Run CPU-only blind HOS off the TORCH lock so it never stalls snapshots, clicks, or live play."
        while state["alive"]:
            await hos_wake.wait()
            hos_wake.clear()
            while hos_ctx["ctx"] is not None:
                ctx = hos_ctx["ctx"]
                hos_ctx["ctx"] = None
                try:
                    def job(c=ctx):
                        meta, arrays = sess.hos(c)
                        return meta, pack("hos", meta, arrays)
                    meta, frame = await asyncio.get_running_loop().run_in_executor(HOS_POOL, job)
                    if state["alive"] and meta["version"] == sess.version:
                        await send_bytes(frame)
                except Exception as e:  # noqa: BLE001
                    await fail(e)

    async def worker():
        while state["alive"]:
            await wake.wait()
            wake.clear()
            while pending:
                op = next(o for o in ("configure", "snapshot", "select") if o in pending)
                msg = pending.pop(op)
                try:
                    if op in ("configure", "snapshot"):
                        if op == "configure":
                            hos_ctx["ctx"] = None
                            await run(sess.configure, msg.get("spec"), _clamp_analysis(msg.get("analysis")),
                                      msg.get("keep_selection", True))
                        draft = bool(msg.get("draft"))
                        meta, frame = await compute("snapshot", sess.snapshot, state["playing"] or msg.get("from_stream", False), draft)
                        await send_bytes(frame)
                        if "select" not in pending:
                            await select(meta["selection"])
                        if not draft and "configure" not in pending:
                            hos_ctx["ctx"] = await run(sess.hos_context)
                            hos_wake.set()
                    elif op == "select":
                        await select(msg)
                except Exception as e:  # noqa: BLE001
                    await fail(e)

    async def live():
        while state["alive"]:
            if not state["playing"]:
                await asyncio.sleep(0.05)
                continue
            t0 = time.perf_counter()
            try:
                _, frame = await compute("live", sess.live_tick)
                await send_bytes(frame)
            except Exception as e:  # noqa: BLE001
                state["playing"] = False
                await fail(e)
            await asyncio.sleep(max(0.0, 1 / LIVE_FPS - (time.perf_counter() - t0)))

    tasks = [asyncio.create_task(worker()), asyncio.create_task(hos_worker()), asyncio.create_task(live())]
    try:
        while True:
            try:
                raw_msg = (await asyncio.wait_for(sock.receive_text(), timeout=IDLE_TIMEOUT)
                           if IDLE_TIMEOUT > 0 else await sock.receive_text())
            except asyncio.TimeoutError:
                state["playing"] = False
                try:
                    await send_text(json.dumps({"type": "idle", "message": "Session paused after inactivity — interact to reconnect"}))
                    await sock.close(code=4000, reason="Idle timeout")
                except Exception:  # noqa: BLE001
                    pass
                break
            try:
                msg = json.loads(raw_msg)
                op = msg.pop("op")
                if op not in ("play", "pause", "configure", "snapshot", "select", "ping"):
                    raise ValueError(f"unknown op {op!r}")
            except (ValueError, KeyError, TypeError, AttributeError) as e:     # malformed: answer, carry on
                await send_text(json.dumps({"type": "error", "message": f"bad message: {e}"}))
                continue
            if op == "ping":
                continue
            if op == "play":
                state["playing"] = True
            elif op == "pause":
                state["playing"] = False
                pending["snapshot"] = {"from_stream": True}
                wake.set()
            elif op in ("configure", "snapshot", "select"):
                # latest wins, key by key: a later message without a spec must not drop an earlier one's
                pending[op] = {**pending.get(op, {}), **msg} if op == "configure" else msg
                wake.set()
    except WebSocketDisconnect:
        pass
    finally:
        ACTIVE_WS.discard(sock)
        state["alive"] = False
        wake.set()
        hos_wake.set()
        for t in tasks:
            t.cancel()
