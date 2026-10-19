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
    "Upload a capture, refuse a file that is not one in words, and analyse the upload over the socket."
    import urllib.error
    import urllib.request

    import cyclo
    base = url.replace("ws://", "http://").removesuffix("/ws")
    cyclo.write_tim(tmp_path / "x.tim", cyclo.build(BPSK).render(1 << 15))

    def post(name, body):
        req = urllib.request.Request(f"{base}/api/recording?name={name}", data=body, method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    info = post("x.tim", (tmp_path / "x.tim").read_bytes())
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
