"""Compare one loaded stage before and after settling, then grab through the viewer API."""

import json
from contextlib import closing
from time import perf_counter

import numpy as np
from pxr import UsdGeom, UsdPhysics

from robokitchen.core.realtime import Latest
from robokitchen.evaluation.tote import CASES, inside
from robokitchen.scenes.kitchen.tote import GRIPS, PARTS, topology

from .live import encode_frame
from .tote import Rig
from .tote_idle import IdleTote


def measure(k, hz, frames):
    for _ in range(6):
        k.step(60 // hz)
        k.frame()
    start = k.live.stats
    times = []
    with closing(Latest(encode_frame)) as output:
        begin = perf_counter()
        for _ in range(frames):
            t = perf_counter()
            k.step(60 // hz)
            image = k.rgb_frame()
            if image is None:
                raise RuntimeError("Missing RGB readback")
            output.submit(image)
            times.append((perf_counter() - t) * 1000)
    wall = perf_counter() - begin
    return dict(
        hz=hz,
        frames=frames,
        simulated_s=frames / hz,
        elapsed_s=wall,
        throughput_rtf=frames / hz / wall,
        readbacks_s=frames / wall,
        over_budget=sum(t > 1000 / hz for t in times),
        jpeg_drops=output.dropped,
        p95_ms=float(np.percentile(times, 95)),
        batch_ms=times,
        start=start,
        end=k.live.stats,
    )


def verify(app, out):
    k = Rig(app, CASES["handle"], "webbing")
    # Do not read noncolliding grip masses while they are detached.
    k.grips = []
    for g in GRIPS:
        UsdGeom.Sphere(k.stage.GetPrimAtPath("/World/" + g)).MakeInvisible()
    k.camera("room")
    for control in ("tap", *k.live.dials):
        k.live.set(control, 1)
    full = measure(k, 20, 50)
    k.idle_tote = IdleTote(k)
    k.settle_tote()
    if not k.idle_tote.sleeping:
        raise RuntimeError("No quiet window for this pack. Retain full simulation.")
    initial = k.capture()[1]
    idle20 = measure(k, 20, 80)
    idle15 = measure(k, 15, 60)
    idle10 = measure(k, 10, 80)
    drift = float(np.max(abs(k.capture()[1][:, :, 3] - initial[:, :, 3])))
    enabled = all(
        UsdPhysics.RigidBodyAPI(k.stage.GetPrimAtPath("/World/" + n))
        .GetRigidBodyEnabledAttr()
        .Get()
        for n in PARTS
    )
    for control in ("tap", *k.live.dials):
        k.live.set(control, 0)
    k.camera("table")

    def snapshot(name):
        for _ in range(4):
            frame = k.frame()
        (out / (name + ".jpg")).write_bytes(frame)

    snapshot("rest")
    rim, faces = topology(k.faces, k.tags)
    outside = []
    height = []
    for i in range(k.case.duration + 120):
        k.drive(k.case.start + i)
        if not i and (k.idle_tote.sleeping or not k.holding_straps):
            raise RuntimeError("Handle did not wake before the first load")
        k.step(1)
        x, poses = k.capture()
        height.append(float(poses[0, 2, 3] - initial[0, 2, 3]))
        if i % 3 == 0:
            centers = poses[1:, :, 3] + np.einsum(
                "nij,nj->ni", poses[1:, :, :3], k.offsets
            )
            flags = inside(np.vstack((x, x[rim].mean(0))), faces, centers)
            outside.append(
                [name for name, ok in zip(PARTS, flags, strict=True) if not ok]
            )
        if i == 108:
            snapshot("lift")
    snapshot("land")
    checks = dict(
        rigid_payload=enabled,
        supported=drift < 0.001,
        woke_on_pick=any(event == "pick" for _, event in k.idle_tote.events),
        lifted=max(height) > 0.05,
        landed=abs(height[-1]) < 0.01,
        retained=not any(outside),
        heating_and_water=all(
            min(m["end"]["burners_W"]) > 1000
            and m["end"]["supplied_ml"] > m["start"]["supplied_ml"]
            and max(m["end"]["pans_C"].values()) > max(m["start"]["pans_C"].values())
            for m in (full, idle20, idle15, idle10)
        ),
    )
    report = dict(
        checks=checks,
        events=k.idle_tote.events,
        full=full,
        idle20=idle20,
        idle15=idle15,
        idle10=idle10,
        drift_m=drift,
        lift_m=height,
        outside_20hz=outside,
    )
    (out / "benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if not all(checks.values()):
        raise RuntimeError(f"Kitchen verification failed {checks}")
