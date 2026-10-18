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
