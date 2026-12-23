"""Single shared viewer. Bind private Unix sockets only, no TCP listener."""

import asyncio
import contextlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time

from aiohttp import web, WSMsgType

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("RK_STATE", f"/dev/shm/rk-{os.getuid()}"))
KEYS = {"w", "a", "s", "d", "e", "q", "shift"}
VIEWS = {
    "prep",
    "pantry",
    "terrace",
    "freezer",
    "room",
    "drawers",
    "stove",
    "fridge",
    "sink",
    "table",
}


@web.middleware
async def local(request, handler):
    if not re.fullmatch(r"(127\.0\.0\.1|localhost):[0-9]+", request.host):
        raise web.HTTPForbidden()
    if (
        request.headers.get("Origin") not in (None, "http://" + request.host)
        or request.headers.get("Sec-Fetch-Site") == "cross-site"
    ):
        raise web.HTTPForbidden()
    response = await handler(request)
    if not response.prepared:
        response.headers.update(
            {
                "Content-Security-Policy": "default-src 'self'; connect-src 'self' ws://"
                + request.host
                + "; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
            }
        )
    return response


def valid(a):
    if type(a) != list or not 1 <= len(a) <= 3 or type(a[0]) != str:
        return False
    op, *args = a
    if op in ("pause", "reset", "release", "stop"):
        return not args
    if op == "view":
        return len(args) == 1 and type(args[0]) == str and args[0] in VIEWS
    if op == "valve":
        return (
            len(args) == 2
            and type(args[0]) == str
            and args[0]
            in {
                "dial_0",
                "dial_1",
                "dial_2",
                "dial_3",
                "tap",
                "drain",
                "fridge",
                "freezer",
            }
            and type(args[1]) in (float, int)
            and 0 <= args[1] <= 1
        )
    if op == "keys":
        return (
            len(args) == 1
            and type(args[0]) == list
            and len(args[0]) <= 7
            and all(type(k) == str and k in KEYS for k in args[0])
        )
    limits = {
        "look": (2, -1.5, 1.5),
        "pick": (2, 0, 1),
        "drag": (2, 0, 1),
        "wheel": (1, -0.5, 0.5),
        "power": (1, 1, 80),
    }
    if op not in limits:
        return False
    n, low, high = limits[op]
    return len(args) == n and all(
        type(v) in (int, float) and low <= v <= high and math.isfinite(v) for v in args
    )


class Session:
    def __init__(self):
        self.owner = None
        self.until = 0.0
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.clients = 0

    def send(self, cmd):
        try:
            self.sock.sendto(json.dumps(cmd).encode(), str(CACHE / "input.sock"))
        except (BlockingIOError, ConnectionRefusedError, FileNotFoundError):
            pass

    def free(self):
        if self.owner:
            self.send(["stop"])
            self.owner = None

    async def frames(self, ws, expires):
        previous = None
        next_ping = 0.0
        while not ws.closed and time.time() < expires:
            now = time.monotonic()
            if self.owner and now > self.until:
                self.free()
            if now >= next_ping:
                (CACHE / "demand").touch()
                self.send(["ping"])
                next_ping = now + 0.8
            try:
                stamp = (CACHE / "frame").stat()
                if stamp.st_mtime_ns != previous and time.time() - stamp.st_mtime < 2.5:
                    data = (CACHE / "frame").read_bytes()
                    await asyncio.wait_for(ws.send_bytes(data), 2)
                    previous = stamp.st_mtime_ns
            except FileNotFoundError:
                pass
            except (TimeoutError, ConnectionError):
                break
            await asyncio.sleep(0.036)
        await ws.close()

    async def stream(self, request):
        if self.clients >= 8:
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse(max_msg_size=512, heartbeat=15, compress=False)
        await ws.prepare(request)
        self.clients += 1
        task = asyncio.create_task(
            self.frames(ws, request.get("expires", float("inf")))
        )
        last = time.monotonic()
        tokens = 120.0
        try:
            async for msg in ws:
                now = time.monotonic()
                tokens = min(120.0, tokens + (now - last) * 120)
                last = now
                if msg.type != WSMsgType.TEXT:
                    break
                if tokens < 1.0:
                    continue
                tokens -= 1
                try:
                    cmd = json.loads(msg.data)
                except (ValueError, RecursionError):
                    continue
                if not valid(cmd):
                    continue
                if (
                    self.owner is not None
                    and self.owner is not ws
                    and now <= self.until
                ):
                    await ws.send_str("busy")
                    continue
                if self.owner is not ws:
                    if cmd[0] in ("release", "stop", "drag") or cmd == ["keys", []]:
                        continue
                    self.free()
                    self.owner = ws
                self.until = now + 4
                self.send(cmd)
                if cmd[0] == "stop":
                    self.free()
        finally:
            if self.owner is ws:
                self.free()
            self.clients -= 1
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await task
        return ws


def asset(path):
    async def serve(request):
        return web.FileResponse(path)

    return serve


def main():
    os.umask(0o077)
    paths, gate = [str(CACHE / "live.sock")], local
    if os.environ.get("RK_ACCESS_DIR"):
        sys.path.insert(0, os.environ["RK_ACCESS_DIR"])
        paths, gate = importlib.import_module("access").listeners(ROOT, local)
        if len(paths) != 2:
            raise RuntimeError("Missing access configuration")
    app = web.Application(middlewares=[gate])
    session = Session()

    async def icon(request):
        return web.Response(status=204)

    app.router.add_get("/favicon.ico", icon)
    app.router.add_get("/api/stream", session.stream)
    for page in ("index.html", "app.js", "style.css"):
        app.router.add_get(
            "/" if page == "index.html" else "/" + page, asset(ROOT / page)
        )
    if os.environ.get("RK_FONT_DIR"):
        for font in ("dmmono.woff2", "outfit.woff2"):
            app.router.add_get(
                "/" + font, asset(Path(os.environ["RK_FONT_DIR"]) / font)
            )
    web.run_app(app, path=paths, access_log=None, print=None, shutdown_timeout=3)


if __name__ == "__main__":
    main()
