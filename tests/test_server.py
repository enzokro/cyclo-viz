"""The server over a real socket, as a browser talks to it: a malformed message is answered with an
error and the session carries on (it once escaped the receive loop and closed the connection)."""
import asyncio
import json
import socket
import threading
import time

import pytest
import uvicorn
import websockets

from cyclo_viz import server

BPSK = {"seed": 1, "noise_db": -10, "sources": [{"type": "linear", "constellation": "bpsk", "rate": 0.1}]}
SMALL = {"n": 16384, "nchan": 32}


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:                                  # a free port, never a fixed one
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server.DEVICE = "cpu"
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="critical"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.02)
    yield f"ws://127.0.0.1:{port}/ws"
    srv.should_exit = True
    th.join(10)


def test_malformed_messages_are_answered(url):
    bad = ["{not json", json.dumps({"spec": BPSK}), json.dumps([1]), json.dumps({"op": "frobnicate"}),
           json.dumps({"op": "configure", "spec": {"seed": 1, "sources": [{"type": "linear", "rate": "nan"}]},
                       "analysis": SMALL})]

    async def talk():
        async with websockets.connect(url, max_size=None) as ws:
            replies = []
            for m in bad:
                await ws.send(m)
                r = await asyncio.wait_for(ws.recv(), 30)
                replies.append(json.loads(r)["type"] if isinstance(r, str) else "frame")
            await ws.send(json.dumps({"op": "configure", "spec": BPSK, "analysis": SMALL, "keep_selection": False}))
            return replies, await asyncio.wait_for(ws.recv(), 120)
    replies, frame = asyncio.run(talk())
    assert replies == ["error"] * len(bad)
    assert isinstance(frame, bytes)                              # and the session still computes


def test_a_recording_over_http_and_the_socket(url, tmp_path):
    "Uploads are refused (403) by default; when explicitly opted in, valid captures load and invalid ones are rejected."
    import urllib.error
    import urllib.request

    import cyclo
    base = url.replace("ws://", "http://").removesuffix("/ws")
    cyclo.write_tim(tmp_path / "x.tim", cyclo.build(BPSK).render(1 << 15))
    raw_tim = (tmp_path / "x.tim").read_bytes()

    def post(name, body):
        req = urllib.request.Request(f"{base}/api/recording?name={name}", data=body, method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())

    # Default security posture: uploads disabled (403 Forbidden)
    assert not server.ALLOW_UPLOADS
    with pytest.raises(urllib.error.HTTPError) as denied:
        post("x.tim", raw_tim)
    assert denied.value.code == 403

    # Opt-in local mode: upload validation + socket analysis still work end-to-end
    prev = server.ALLOW_UPLOADS
    server.ALLOW_UPLOADS = True
    try:
        info = post("x.tim", raw_tim)
        assert info["n"] == 1 << 15 and info["name"] == "x.tim"
        for name, body, words in [("x.wav", b"RIFF....", "unknown format"), ("x.tim", b"\x07\x00\x00\x00", "too short"),
                                  ("x.cf32", b"\x00" * 64, "needs at least")]:
            with pytest.raises(urllib.error.HTTPError) as e:
                post(name, body)
            assert e.value.code == 400 and words in json.loads(e.value.read())["error"]

        async def talk():
            async with websockets.connect(url, max_size=None) as ws:
                await ws.send(json.dumps({"op": "configure", "spec": {"recording": info["id"]}, "analysis": SMALL}))
                first = await asyncio.wait_for(ws.recv(), 120)
                await ws.send(json.dumps({"op": "configure", "spec": {"recording": "feedfacefeedface"}, "analysis": SMALL}))
                second = await asyncio.wait_for(ws.recv(), 30)
                while isinstance(second, bytes):                    # the first configure's selection/hos frames
                    second = await asyncio.wait_for(ws.recv(), 120)
                return first, json.loads(second)
        frame, err = asyncio.run(talk())
        assert isinstance(frame, bytes) and err["type"] == "error" and "open it again" in err["message"]
    finally:
        server.ALLOW_UPLOADS = prev


def test_a_scene_change_survives_a_later_message_without_one(url):
    """Requests are coalesced latest-wins, but key by key: while the worker is busy, a scene change
    followed by a message without a spec (the browser once sent an empty configure to cancel a
    draft) must still reach the session. It was lost, and the view kept the old scene."""
    QPSK = {**BPSK, "sources": [{"type": "linear", "constellation": "qpsk", "rate": 0.1}]}

    async def talk():
        async with websockets.connect(url, max_size=None) as ws:
            await ws.send(json.dumps({"op": "configure", "spec": BPSK, "analysis": {"n": 262144, "nchan": 128}}))
            await ws.send(json.dumps({"op": "configure", "spec": QPSK, "analysis": SMALL}))
            await ws.send(json.dumps({"op": "configure"}))
            for _ in range(12):
                frame = await asyncio.wait_for(ws.recv(), 120)
                if isinstance(frame, bytes):
                    head = frame[4:4 + int.from_bytes(frame[:4], "little")]
                    meta = json.loads(head)["meta"]
                    if {c["tag"] for c in meta.get("components", [])} == {"QPSK"}:
                        return True
            return False
    assert asyncio.run(talk())


def test_configure_echoes_req_id_in_snapshot_meta(url):
    "Snapshot frames echo the client's req_id so rapid configure/draft races settle deterministically."
    async def talk():
        async with websockets.connect(url, max_size=None) as ws:
            await ws.send(json.dumps({"op": "configure", "spec": BPSK, "analysis": SMALL, "req_id": 7}))
            for _ in range(6):
                frame = await asyncio.wait_for(ws.recv(), 120)
                if isinstance(frame, bytes):
                    head = json.loads(frame[4:4 + int.from_bytes(frame[:4], "little")])
                    if head["type"] == "snapshot":
                        return head["meta"].get("req_id")
            return None
    assert asyncio.run(talk()) == 7


def test_configure_streams_progress_when_requested(url):
    "Opt-in progress=True emits ordered stage progress messages before the snapshot frame."
    async def talk():
        async with websockets.connect(url, max_size=None) as ws:
            await ws.send(json.dumps({"op": "configure", "spec": BPSK, "analysis": SMALL, "req_id": 11, "progress": True}))
            events = []
            for _ in range(20):
                frame = await asyncio.wait_for(ws.recv(), 120)
                if isinstance(frame, str):
                    msg = json.loads(frame)
                    if msg.get("type") == "progress":
                        events.append(msg)
                else:
                    head = json.loads(frame[4:4 + int.from_bytes(frame[:4], "little")])
                    if head["type"] == "snapshot":
                        return events, head["meta"].get("req_id")
            return events, None

    events, snap_rid = asyncio.run(talk())
    assert snap_rid == 11
    assert len(events) >= 5
    pcts = [e["pct"] for e in events]
    assert pcts == sorted(pcts) and 0.0 < pcts[0] < pcts[-1] < 1.0
    assert all(e["req_id"] == 11 and isinstance(e["stage"], str) and e["stage"] for e in events)


def test_disk_backed_store_shares_across_workers_and_evicts(tmp_path):
    """Two Store instances pointed at the same directory share uploads (multi-worker safe),
    strip traversal paths, evict by TTL, and enforce byte budgets."""
    import cyclo
    from cyclo_viz.recording import Store

    raw_path = tmp_path / "cap.tim"
    cyclo.write_tim(raw_path, cyclo.build(BPSK).render(1 << 14))
    raw = raw_path.read_bytes()
    store_dir = tmp_path / "store"

    w1 = Store(budget=1 << 20, root=store_dir, ttl=60.0)
    w2 = Store(budget=1 << 20, root=store_dir, ttl=60.0)
    key, rec1 = w1.add(raw, "../../etc/evil_cap.tim")
    assert rec1.name == "evil_cap.tim"
    rec2 = w2.get(key)
    assert rec2.name == "evil_cap.tim" and len(rec2.x) == len(rec1.x)

    # Path-traversal keys are rejected immediately
    with pytest.raises(KeyError, match="open it again"):
        w2.get("../../etc/passwd")

    # TTL eviction removes stale uploads from both memory and disk
    w_short = Store(budget=1 << 20, root=store_dir, ttl=0.05)
    k_ttl, _ = w_short.add(raw, "short.tim")
    time.sleep(0.08)
    with pytest.raises(KeyError, match="open it again"):
        w_short.get(k_ttl)
    assert not (store_dir / f"{k_ttl}.cf32").exists()


def test_healthz_security_headers_and_static_cache_control(url):
    "Health endpoint, security headers, and dev vs. prod Cache-Control on /static."
    import urllib.request

    base = url.replace("ws://", "http://").removesuffix("/ws")
    with urllib.request.urlopen(f"{base}/healthz", timeout=10) as r:
        body = json.loads(r.read())
        assert r.status == 200 and body["status"] == "ok" and body["device"] == "cpu"
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["X-Frame-Options"] == "SAMEORIGIN"

    prev = server.STATIC_MAX_AGE
    try:
        server.STATIC_MAX_AGE = 0
        with urllib.request.urlopen(f"{base}/static/js/theme.js", timeout=10) as r:
            assert r.headers["Cache-Control"] == "no-cache"
        server.STATIC_MAX_AGE = 3600
        with urllib.request.urlopen(f"{base}/static/js/theme.js", timeout=10) as r:
            assert "max-age=3600" in r.headers["Cache-Control"]
    finally:
        server.STATIC_MAX_AGE = prev

    # Clean SPA routes return 200 HTML with description & OpenGraph tags, and og-card.png is served
    for path in ("/", "/overview", "/errata", "/errata/DC-1", "/data", "/visualizer/qpsk"):
        with urllib.request.urlopen(f"{base}{path}", timeout=10) as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and 'property="og:image"' in html and 'name="description"' in html
    with urllib.request.urlopen(f"{base}/static/og-card.png", timeout=10) as r:
        assert r.status == 200 and r.headers["Content-Type"].startswith("image/png") and r.read(8) == b"\x89PNG\r\n\x1a\n"


def test_ws_capacity_cap_and_idle_timeout(url):
    "MAX_WS rejects excess connections cleanly with 1013; IDLE_TIMEOUT pauses abandoned tabs with 4000."
    prev_max, prev_idle = server.MAX_WS, server.IDLE_TIMEOUT
    try:
        server.MAX_WS = 1
        server.IDLE_TIMEOUT = 10.0

        async def check_cap():
            async with websockets.connect(url, max_size=None) as ws1:
                await ws1.send(json.dumps({"op": "ping"}))
                async with websockets.connect(url, max_size=None) as ws2:
                    msg = json.loads(await asyncio.wait_for(ws2.recv(), 10))
                    with pytest.raises(websockets.exceptions.ConnectionClosed) as exc:
                        await asyncio.wait_for(ws2.recv(), 10)
                    return msg, exc.value.rcvd.code

        msg, code = asyncio.run(check_cap())
        assert msg["type"] == "error" and msg["code"] == "busy" and code == 1013

        server.MAX_WS = 16
        server.IDLE_TIMEOUT = 0.25

        async def check_idle():
            async with websockets.connect(url, max_size=None) as ws:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 5))
                with pytest.raises(websockets.exceptions.ConnectionClosed) as exc:
                    await asyncio.wait_for(ws.recv(), 5)
                return msg, exc.value.rcvd.code

        imsg, icode = asyncio.run(check_idle())
        assert imsg["type"] == "idle" and icode == 4000
    finally:
        server.MAX_WS, server.IDLE_TIMEOUT = prev_max, prev_idle


def test_errata_api_serves_audited_ledger(url):
    "GET /api/errata parses docs/errata.md cleanly with summary counts and all resource sections."
    import urllib.request

    base = url.replace("ws://", "http://").removesuffix("/ws")
    with urllib.request.urlopen(f"{base}/api/errata", timeout=10) as r:
        data = json.loads(r.read())
        assert r.status == 200
    s = data["summary"]
    assert s["external_resources"] == 10 and s["no_errata_resources"] == 1
    assert s["external_errata"] >= 30 and s["ours_fixed"] >= 20 and s["open_items"] >= 1
    assert any(sec["kind"] == "ours" for sec in data["sections"])
    assert any(sec["no_errata"] for sec in data["sections"])


def test_data_export_sigmf_provenance_and_reproducibility(url):
    "POST /api/export packages deterministic SigMF v1.2 bundles with SHA-512, spec SHA-256, CITATION.txt, and .tim/.npy/.cf32."
    import hashlib
    import io
    import urllib.request
    import zipfile

    import cyclo

    base = url.replace("ws://", "http://").removesuffix("/ws")

    # 1. Export a deterministic SigMF v1.2 bundle from a synthetic spec
    req = urllib.request.Request(
        f"{base}/api/export",
        data=json.dumps({"spec": BPSK, "analysis": SMALL, "n": 16384, "fmt": "bundle", "name": "bpsk_test"}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200 and r.headers["Content-Type"] == "application/zip"
        zbytes = r.read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        names = set(zf.namelist())
        assert {"bpsk_test.sigmf-data", "bpsk_test.sigmf-meta", "scene.json", "reproduce.py", "CITATION.txt"} <= names
        raw_cf32 = zf.read("bpsk_test.sigmf-data")
        meta = json.loads(zf.read("bpsk_test.sigmf-meta"))
        scene = json.loads(zf.read("scene.json"))
        citation = zf.read("CITATION.txt").decode("utf-8")
        assert len(raw_cf32) == 16384 * 8
        digest = hashlib.sha512(raw_cf32).hexdigest()
        assert meta["global"]["core:sha512"] == digest
        assert meta["global"]["core:recorder"] == "CycloViz"
        assert meta["global"]["core:license"] == "MIT"
        assert meta["global"]["core:extensions"][0]["name"] == "cyclo"
        assert meta["global"]["cyclo:spec"] == BPSK
        assert meta["global"]["cyclo:provenance"]["spec_sha256"] == scene["spec_sha256"]
        assert digest in citation and "shasum -a 512" in citation

    # 1b. Verify reproduce.py executes cleanly even when spec contains Python booleans / None
    bool_spec = {**BPSK, "noise": True, "sources": [{"type": "ofdm", "subcarriers": 16, "dc_null": True, "enabled": True}]}
    req_b = urllib.request.Request(
        f"{base}/api/export",
        data=json.dumps({"spec": bool_spec, "n": 4096, "fmt": "bundle", "name": "ofdm_bool"}).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req_b, timeout=30).read())) as zfb:
        ns: dict = {}
        exec(compile(zfb.read("reproduce.py").decode("utf-8"), "reproduce.py", "exec"), ns)
        assert ns["digest"] == ns["EXPECTED_SHA512"]

    # 1c. Malformed / out-of-bounds / zero-rate export payloads return clean 400s (never 500s)
    import urllib.error
    for bad_payload in [
        b"null",
        b"[]",
        json.dumps({"spec": BPSK, "analysis": 123}).encode(),
        json.dumps({"spec": BPSK, "n": "bad"}).encode(),
        json.dumps({"spec": {"sources": [{"type": "linear", "rate": 0}]}}).encode(),
        json.dumps({"spec": {"sources": [{"type": "cpm", "memory": 30}]}}).encode(),
    ]:
        req_bad = urllib.request.Request(f"{base}/api/export", data=bad_payload, method="POST",
                                         headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(req_bad, timeout=10)
        assert exc_bad.value.code == 400

    # 2. Export .tim, .npy, and .cf32 and verify exact sample counts & determinism
    for fmt, ext in (("tim", ".tim"), ("npy", ".npy"), ("cf32", ".cf32")):
        req_f = urllib.request.Request(
            f"{base}/api/export",
            data=json.dumps({"spec": BPSK, "n": 16384, "fmt": fmt, "name": "bpsk_ref"}).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        raw = urllib.request.urlopen(req_f, timeout=30).read()
        assert len(cyclo.io.parse_signal(raw, f"bpsk_ref{ext}")) == 16384


def test_session_engine_estimator_cursor_and_bounds():
    "Engine clamps alpha_max, honors prefer_conj and fast-sc in live_tick, caps tick-1 buf, and resets cursor on scene switch."
    from cyclo_viz.engine import Session

    sess = Session("cpu")
    sess.configure(spec=BPSK, analysis={**SMALL, "alpha_max": -1.0, "estimator": "fast-sc",
                                        "live_frames": 128, "live_chunk": 8192},
                   keep_selection=False, prefer_conj=True)
    assert sess.analysis["alpha_max"] == pytest.approx(0.01)

    sess.configure(spec=BPSK, analysis={**SMALL, "alpha_max": 0.5, "estimator": "fast-sc",
                                        "live_frames": 128, "live_chunk": 8192},
                   keep_selection=False, prefer_conj=True)
    meta, _ = sess.snapshot()
    assert meta["selection"]["conj"] is True

    lmeta, larr = sess.live_tick()
    assert "nc_C" in larr and "c_C" in larr and sess.cursor == 8192
    assert len(sess.live["buf"]) <= (128 - 1) * 16 + 64

    QPSK = {**BPSK, "sources": [{"type": "linear", "constellation": "qpsk", "rate": 0.1}]}
    sess.configure(spec=QPSK, analysis=SMALL, keep_selection=False)
    assert sess.cursor == 0
