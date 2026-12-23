"""Protocol checks require no native Kit process."""

import asyncio
import importlib.util
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

spec = importlib.util.spec_from_file_location(
    "kitchen_viewer", Path(__file__).parents[1] / "apps/kitchen/server.py"
)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


def test_command_allowlist():
    good = [
        ["keys", ["shift", "w"]],
        ["stop"],
        ["pause"],
        ["reset"],
        ["power", 45],
        ["pick", 1.0, 0],
        ["drag", 0.4, 0.1],
        ["look", 1.0, -0.3],
        ["wheel", -0.35],
        ["view", "sink"],
    ]
    bad = [
        [],
        {},
        None,
        ["ping"],
        ["view", "/World"],
        ["view", []],
        ["stop", 1],
        ["power", False],
        ["look", float("nan"), 0],
        ["wheel", float("inf")],
        ["drag", -0.1, 0],
        ["pick", 0, 4],
        ["power", 81],
        ["power", 10**80],
        ["keys", [{}]],
        ["keys", ["z"]],
        ["keys", ["w"] * 20],
    ]
    assert all(viewer.valid(x) for x in good)
    assert not any(viewer.valid(x) for x in bad)


def test_local_only():
    async def respond(req):
        return web.Response(text="ok")

    async def check():
        request = lambda **headers: make_mocked_request("GET", "/", headers=headers)
        ok = await viewer.local(request(Host="localhost:9090"), respond)
        assert ok.status == 200 and ok.headers["Cache-Control"] == "no-store"
        for headers in (
            {"Host": "example.com"},
            {"Host": "127.0.0.1:8080", "Origin": "http://other"},
            {"Host": "localhost:9090", "Sec-Fetch-Site": "cross-site"},
        ):
            with pytest.raises(web.HTTPForbidden):
                await viewer.local(request(**headers), respond)

    asyncio.run(check())
