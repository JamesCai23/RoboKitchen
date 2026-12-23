"""Single-owner Kit runtime. Commands arrive via a user-private Unix datagram socket."""

from copy import deepcopy
from contextlib import closing
import json, os, socket, struct, time, traceback
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp(
    dict(
        headless=True,
        active_gpu=int(os.environ["GPU"]),
        physics_gpu=0,
        multi_gpu=False,
        renderer="RayTracedLighting",
        extra_args=[
            "--/plugins/carb.tasking.plugin/threadCount=6",
            "--/plugins/omni.tbb.globalcontrol/maxThreadCount=6",
            "--/app/asyncRendering=false",
            "--/rtx/hydra/supportMultiTickRate=false",
            "--/renderer/multiGpu/enabled=false",
        ],
    )
)
import carb
from robokitchen.backends.isaacsim.live import Kitchen, encode_frame
from robokitchen.core.realtime import Cadence, Latest

CACHE = Path(os.environ["RK_STATE"])


def publish(image, info, requested):
    frame = encode_frame(image)
    info["request_to_jpeg_ms"] = round(1000 * (time.monotonic() - requested), 2)
    info["at"] = time.time()
    header = json.dumps(info, allow_nan=False, separators=(",", ":")).encode()
    path = CACHE / "frame.tmp"
    path.write_bytes(struct.pack("!I", len(header)) + header + frame)
    path.replace(CACHE / "frame")


def run(output):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    target = CACHE / "input.sock"
    target.unlink(missing_ok=True)
    sock.bind(str(target))
    sock.setblocking(False)
    st = carb.settings.get_settings()
    for k, v in [
        ("post/aa/op", 3),
        ("post/dlss/execMode", 2),
        ("indirectDiffuse/enabled", True),
        ("ambientOcclusion/enabled", True),
    ]:
        st.set("/rtx/" + k, v)
    env = Kitchen(app, adaptive_tote=os.environ.get("RK_IDLE_TOTE", "1") == "1")
    display_hz = int(os.environ.get("RK_DISPLAY_HZ", "15"))
    env.settle_tote()
    lastwall = last = time.monotonic()
    active = last + 8.0
    lastreset = last
    fps = 0.0
    cadence = Cadence(last, display_hz=display_hz, batch=5)
    sleeping = False
    idle_seconds = max(20.0, float(os.environ.get("RK_IDLE_SECONDS", "300")))
    while app.is_running():
        output.check()
        start = time.monotonic()
        for _ in range(96):
            try:
                data = sock.recv(1024)
            except BlockingIOError:
                break
            active = start + 3.0
            cmd = json.loads(data)
            if cmd[0] == "reset":
                if start - lastreset < 5:
                    continue
                lastreset = start
            try:
                env.command(cmd)
                if cmd[0] == "reset":
                    env.settle_tote()
                if cmd[0] in ("reset", "pause"):
                    last = start = time.monotonic()
                    cadence.restart(start)
                    active = start + 3.0
            except Exception:
                if cmd[0] == "reset":
                    raise
                env.release()
                traceback.print_exc()
        if start > active + idle_seconds:
            print("Session idle, releasing GPU", flush=True)
            return
        if start > active:
            env.release()
            env.keys.clear()
            sleeping = True
            time.sleep(0.08)
            last = time.monotonic()
            continue
        if sleeping:
            cadence.restart(start)
            sleeping = False
        env.move(min(0.11, start - last))
        last = start
        steps, draw = cadence.due(start)
        if steps and not env.paused:
            env.step(steps)
        if not draw:
            time.sleep(cadence.delay(time.monotonic()))
            continue
        requested = time.monotonic()
        frame = env.rgb_frame()
        if frame is not None:
            fps = (
                0.88 * fps + 0.12 / max(1 / display_hz, start - lastwall)
                if start - lastwall < 1.0
                else 0.0
            )
            info = dict(
                seq=env.frames,
                gen=env.generation,
                sim=round(env.t, 3),
                view=env.view,
                paused=env.paused,
                eye=env.eye.round(3).tolist(),
                yaw=round(env.yaw, 4),
                pitch=round(env.pitch, 4),
                fps=round(fps, 1),
                name="tote_handles" if env.holding_straps else env.selected,
                fixed=env.fixed,
                force=round(env.force, 3),
                travel=round(env.travel, 4),
                power=env.power,
                appliances=deepcopy(env.live.stats),
                dial_pick=env.dial_pick,
                lag_ms=0
                if env.paused
                else round(cadence.lag(time.monotonic()) * 1000, 2),
                tote_sleeping=bool(env.idle_tote and env.idle_tote.sleeping),
                display_skips=cadence.skipped,
                jpeg_skips=output.dropped,
            )
            output.submit(frame, info, requested)
        lastwall = start
        time.sleep(cadence.delay(time.monotonic()))


if __name__ == "__main__":
    try:
        with closing(Latest(publish)) as output:
            run(output)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
