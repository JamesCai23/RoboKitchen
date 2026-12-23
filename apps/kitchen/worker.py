"""Single-owner Kit runtime. Commands arrive via a user-private Unix datagram socket."""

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
from robokitchen.backends.isaacsim.live import Kitchen, dt

CACHE = Path(os.environ["RK_STATE"])


def run():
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
    env = Kitchen(app)
    lastwall = last = time.monotonic()
    active = last + 8.0
    lastreset = last
    fps = 0.0
    accum = 0.0
    idle_seconds = max(20.0, float(os.environ.get("RK_IDLE_SECONDS", "300")))
    while app.is_running():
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
            time.sleep(0.08)
            last = time.monotonic()
            continue
        elapsed = min(0.11, start - last)
        last = start
        env.move(elapsed)
        if not env.paused:
            accum += elapsed
            steps = min(5, int(accum / dt))
            accum %= dt
            env.step(steps)
        frame = env.frame()
        if frame:
            fps = (
                0.88 * fps + 0.12 / max(1 / 18, start - lastwall)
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
                appliances=env.live.stats,
                dial_pick=env.dial_pick,
                at=time.time(),
            )
            header = json.dumps(info, allow_nan=False, separators=(",", ":")).encode()
            path = CACHE / "frame.tmp"
            path.write_bytes(struct.pack("!I", len(header)) + header + frame)
            path.replace(CACHE / "frame")
        lastwall = start
        time.sleep(max(0.001, 1 / 18 - time.monotonic() + start))


if __name__ == "__main__":
    try:
        run()
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()
