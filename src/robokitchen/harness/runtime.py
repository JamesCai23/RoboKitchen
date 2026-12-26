"""Kit owns physics. A separate RoboWild process owns the public workspace."""

import json
import os
import select
import shutil
import signal
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from robokitchen.tasks import identifier, load_evaluator

from . import TOOLS
from .control import Episode, InvalidCommand
from .suite import validate
from .workspace import catalog, prepare


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@contextmanager
def bridge(root, options):
    private = root / "private"
    private.mkdir(mode=0o700)
    settings = {k: options[k] for k in ("backend", "model", "timeout")}
    save(private / "private.txt", dict(tools=TOOLS, **settings))
    if settings["backend"] == "script":
        shutil.copyfile(options["script"], root / "public/script.py")
    environment = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "USER", "CODEX_HOME", "XDG_CACHE_HOME")
        if k in os.environ
    }
    host, peer = socket.socketpair()
    with host, peer:
        cmd = [
            options["runner_python"],
            "-I",
            str(Path(__file__).with_name("peer.py")),
            str(peer.fileno()),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=private,
            env=environment,
            stdin=subprocess.DEVNULL,
            pass_fds=(peer.fileno(),),
            start_new_session=True,
        )
        peer.close()
        try:
            host.settimeout(30)
            if host.recv(6, socket.MSG_WAITALL) != b"ready\n":
                raise RuntimeError(
                    "RoboWild-Harness startup failed. Check --runner-python"
                )
            yield host
        finally:
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                except ProcessLookupError:
                    proc.wait()


def interact(channel, episode):
    channel.sendall(b"go\n")
    buffer = bytearray()
    try:
        while not episode.done:
            episode.catch_up()
            left = episode.options["timeout"] - episode.clock()
            if left <= 0:
                return "timeout"
            wait = min(left, 0.1)
            if episode.live:
                wait = min(wait, max(0, episode.t + 1 / episode.hz - episode.clock()))
            if not select.select([channel], [], [], wait)[0]:
                continue
            data = channel.recv(32769)
            if not data:
                return "disconnected"
            buffer.extend(data)
            if len(buffer) > 32769:
                raise ValueError("Invalid bridge frame")
            if not buffer.endswith(b"\n"):
                continue
            uid, name, args = json.loads(buffer)
            buffer.clear()
            episode.catch_up()
            try:
                reply = {"result": episode.call(uid, name, args)}
            except InvalidCommand as exc:
                reply = {"error": str(exc)}
            channel.sendall(json.dumps(reply, allow_nan=False).encode() + b"\n")
        return "done"
    except TimeoutError:
        return "timeout"
    except ConnectionError:
        return "disconnected"


def run(app, out, *, started, **options):
    from robokitchen.backends.isaacsim.robot_camera import RobotCamera

    from .reset import setup

    name = options["robot_task"]
    spec = catalog()[name]
    spec_sha = validate(name, spec)
    evaluator = load_evaluator(name)
    env = setup(app, spec)
    if options.get("audio"):
        from robokitchen.renderers.audio.microphone import Microphone

        env.microphone = Microphone()
    camera = RobotCamera(env, options["thermal"])
    try:
        with TemporaryDirectory(prefix="rk-", dir="/tmp") as folder:
            root = Path(folder)
            work = root / "public"
            work.mkdir()
            hashes = prepare(work, spec, env.joints, options)
            with bridge(root, options) as channel:
                ep = Episode(env, camera, work, spec, options, evaluator.measure)
                status = interact(channel, ep)
                for _ in range(spec["hold_ticks"]):
                    ep.tick(settle=True)
            fields = {
                k: options[k]
                for k in (
                    "backend",
                    "model",
                    "timing",
                    "latency_ms",
                    "timeout",
                    "thermal",
                    "audio",
                    "instruction",
                )
            }
            info = root / "private/provider.json"
            if info.is_file():
                fields["provider"] = json.loads(info.read_text())
            shutil.copytree(work / "frames", out / "frames", symlinks=True)
            save(
                out / "robot.json",
                dict(
                    task=name,
                    task_id=identifier(name),
                    definition_sha256=spec_sha,
                    scene=spec["scene"],
                    status=status,
                    embodiment="aloha_tracer2",
                    startup_s=ep.start - started,
                    joints=env.joints,
                    control_hz=spec["control_hz"],
                    reference_sha256=hashes,
                    **fields,
                    steps=ep.steps,
                    calls=ep.calls,
                    rows=ep.rows,
                ),
            )
    finally:
        camera.close()
        env.subscription = None
