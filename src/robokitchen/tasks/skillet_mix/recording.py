"""Record the expert episode, validation ledgers and native audio for short real-time windows."""

import csv
import gzip
import json
import time

import numpy as np

from robokitchen.renderers.visual import snapshot

from . import CFG, DT, NZ, N
from .dynamics import PAN, PLATE
from .shots import edit
from .task import Task


def row(e, r):
    d = e.d
    b = e.b
    f = d.f
    x = {
        k: float(r[k])
        for k in [
            "t_s",
            "pan_C",
            "contact",
            "burner_W",
            "pan_water_g",
            "vent_g",
            "released_g",
            "steam_g_s",
            "pan_oil_g",
            "coat_g",
            "press_N",
            "contact_cm2",
            "energy_error_J",
            "inventory_error_g",
            "total_energy_error_J",
            "total_water_error_g",
            "suspended_mg",
            "mist_g",
            "extracted_mg",
            "smoke_error_mg",
        ]
        if k in r
    }
    x.update(
        turns=int(b.flips.sum()),
        pan_count=int(sum(b.where == PAN)),
        served=int(sum(b.where == PLATE)),
        tool_pan_mm=b.pan_overlap * 1000,
        penetration_mm=1000 * b.pen,
        compression=float(f.squeeze.max()),
        dragged_g=d.shear_kg * 1000,
        food_exchange_J=d.pair_J,
        salt_mg=d.attached[0].sum() * 1e6,
        aroma_mg=d.attached[1].sum() * 1e6,
        particles_mg=d.attached[2].sum() * 1e6,
    )
    for name, mask in [("z", slice(0, NZ)), ("m", slice(NZ, None))]:
        for k in ["center", "soft", "wet", "brown", "char", "score"]:
            x[name + "_" + k] = getattr(f, k)[mask].mean()
    return x


def record(
    *,
    backend,
    stage,
    out,
    cache,
    patch=False,
    contact_layer_m=0.0,
    acceleration=None,
    service=None,
):
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    pcm = []
    obs = []
    cost = []
    selected = {k: i for i, k in edit()}
    with Task(backend=backend, stage=stage, contact_layer_m=contact_layer_m) as e:
        b = e.b
        f = e.d.f
        if acceleration is not None:
            b.max_acceleration = acceleration
        if patch:
            f.enable_patch(b)
        np.savez(
            cache / "static.npz", r=b.r, h=b.h, cell=f.local, id=f.i, pan=e.d.pan.xyz
        )
        touch_ids = set()
        audio_sq = 0.0
        start = time.perf_counter()
        for k in range(int(CFG["duration_s"] / DT)):
            tick = time.perf_counter()
            r = e.step(service.command(e) if service is not None else e.expert())
            cost.append((time.perf_counter() - tick) * 1e3)
            touch_ids.update(
                event.entity
                for event in e.world.state.events
                if event.name == "turner_contact_N" and event.value > 0.001
            )
            audio_sq += float(np.square(e.world.audio).mean())
            x = row(e, r)
            obs.append(x)
            if k % 600 == 0 or k in (4279, 12799, 16479, 16599):
                print(
                    k,
                    round(time.perf_counter() - start, 2),
                    b.escaped,
                    *[
                        round(x[t], 3)
                        for t in (
                            "pan_C",
                            "z_center",
                            "z_soft",
                            "m_center",
                            "m_soft",
                            "m_brown",
                            "turns",
                            "served",
                            "total_energy_error_J",
                        )
                    ],
                    flush=True,
                )
            if k in selected:
                frames.append(snapshot(e))
                pcm.append((e.world.audio * 32760).astype("<i2"))
            if k == 260:
                np.savez(
                    cache / "first.npz",
                    **{key: np.stack([a[key] for a in frames]) for key in frames[0]},
                )
        seconds = time.perf_counter() - start
        status = {
            "backend": b.name,
            "bowl_center_m": b.spec.bowl.tolist(),
            "ticks": e.world.tick,
            "contact_pieces": len(touch_ids),
            "audio_rms": float(np.sqrt(audio_sq / e.world.tick)),
            "outcome": e.evaluate(),
            "duration_s": e.world.elapsed_s,
            "wall_s": seconds,
            "realtime": e.world.elapsed_s / seconds,
            "step_ms_p50": float(np.median(cost)),
            "step_ms_p95": float(np.percentile(cost, 95)),
            "step_ms_p99": float(np.percentile(cost, 99)),
            "over_50ms": int((np.array(cost) > 50).sum()),
            "cells": int(f.v.n),
            "flips": b.flips.tolist(),
            "flips_within_half_second": b.following_hit.tolist(),
            "escaped": b.escaped,
            "served": int((b.where == PLATE).sum()),
            "peak_force_N": e.d.maxpress,
            "max_strain": e.d.maxstrain,
            "max_penetration_mm": 1000 * b.worst,
            "peak_contact": b.peak_contact,
            "turner_vessel_peak": b.pan_pair,
            "blade_contact_samples": b.hits,
            "events": e.events,
            "ledger": {k: max(abs(x[k]) for x in obs) for k in obs[0] if "error" in k},
            "inputs_g": (1000 * e.d.inputs).tolist(),
            "plated_oil_g": float(1000 * f.coat.sum()),
            "solids_g": (1000 * e.d.attached.sum(1)).tolist(),
            "before_reserve": obs[4279],
            "before_return": obs[12799],
            "before_plate": obs[16479],
            "last": obs[-1],
        }
        if service is not None:
            status["batch_service"] = service.moves
            status["gap_J"] = float(e.d.gap_J)
            status["withdrawals"] = getattr(b, "withdrawals", 0)
        if patch:
            status.update(
                contact_layer_m=contact_layer_m,
                turner_acceleration_m_s2=b.max_acceleration,
                local_peak_mm=f.peak_local_m * 1e3,
                contact_patches=f.patch_count,
                substeps=b.substeps,
                material_cells=len(f.patch.u),
            )
            if b.witness is not None:
                np.savez(cache / "peak.npz", **b.witness)
        if b.name == "isaacsim":
            status.update(
                mass_readback_error_kg=b.mass_error,
                friction_readback_error=b.friction_error,
                friction_rounding_error=b.mu_error,
                feedback_ticks=b.verified,
                held_pan_force_max_component_N=b.off_pan_force,
            )
        with (out / "pieces.csv").open("w") as file:
            w = csv.writer(file, lineterminator="\n")
            w.writerow(
                [
                    "id",
                    "kind",
                    "served",
                    "soft",
                    "core_C",
                    "remaining_water",
                    "brown",
                    "char",
                    "score",
                    "oil_mg",
                    "solute_mg",
                    "aroma_mg",
                    "solids_mg",
                    "flips",
                    "diameter_ratio",
                    "height_ratio",
                ]
            )
            for i in range(N):
                w.writerow(
                    [
                        i,
                        "zucchini" if i < NZ else "mushroom",
                        int(b.where[i] == PLATE),
                        f.soft[i],
                        f.center[i],
                        f.wet[i],
                        f.brown[i],
                        f.char[i],
                        f.score[i],
                        f.sum(f.coat)[i] * 1e6,
                        *list(e.d.attached[:, i] * 1e6),
                        b.flips[i],
                        *list(f.scale[i, [0, 2]]),
                    ]
                )
        print("DONE", status["realtime"], status["ledger"], flush=True)
    with gzip.GzipFile(out / "clock.csv.gz", "wb", mtime=0, compresslevel=4) as file:
        file.write((",".join(obs[0]) + "\n").encode())
        for x in obs:
            file.write((",".join(f"{v:.7g}" for v in x.values()) + "\n").encode())
    np.savez(
        cache / "movie.npz",
        pcm=np.array(pcm),
        **{key: np.stack([a[key] for a in frames]) for key in frames[0]},
    )
    (out / "summary.json").write_text(
        json.dumps(status, indent=2, allow_nan=False) + "\n"
    )
    return status
