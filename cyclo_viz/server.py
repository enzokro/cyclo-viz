"""FastAPI app: static frontend, a schema endpoint, and one WebSocket per viewer.

Messages from the browser are JSON ({"op": …}); answers are binary frames (see `wire`).
Configuration and selection requests are coalesced latest-wins, so dragging a slider never
builds a backlog; the live stream runs alongside, sharing one compute lock.
"""
import asyncio
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import cyclo

from .engine import ANALYSIS, Session
from .presets import PRESETS
from .recording import MAX_BYTES, STORE
from .wire import pack

class _NoStoreStatic(StaticFiles):
    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-store"
        return resp


STATIC = Path(__file__).parent / "static"
app = FastAPI(title="cyclo · viz")
app.mount("/static", _NoStoreStatic(directory=STATIC), name="static")
DEVICE = None          # set by __main__
LIVE_FPS = 24
# All GPU/MPS work — computing *and* moving results off the accelerator — happens on one thread:
# MPS/CUDA do not tolerate tensors being touched from several threads. HOS runs 100% on CPU on
# its own executor so blind carrier/cumulant estimation never blocks clicks, sliders, or live ticks.
TORCH = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torch")
HOS_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hos")


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/schema")
async def api_schema():
    return JSONResponse({"signals": cyclo.schema(), "analysis": [asdict(p) for p in ANALYSIS],
                         "presets": PRESETS, "device": str(cyclo.get_device(DEVICE))})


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


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    sess = Session(DEVICE)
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
                            await run(sess.configure, msg.get("spec"), msg.get("analysis"),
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
                msg = json.loads(await sock.receive_text())
                op = msg.pop("op")
                if op not in ("play", "pause", "configure", "snapshot", "select"):
                    raise ValueError(f"unknown op {op!r}")
            except (ValueError, KeyError, TypeError, AttributeError) as e:     # malformed: answer, carry on
                await send_text(json.dumps({"type": "error", "message": f"bad message: {e}"}))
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
        state["alive"] = False
        wake.set()
        hos_wake.set()
        for t in tasks:
            t.cancel()
