"""The expert and an external caller send the same action structure to step()."""

from dataclasses import dataclass, replace

import numpy as np
from pxr import Usd

from robokitchen.behaviors.cooking.mixture import Load
from robokitchen.materials.fluid import INGREDIENTS
from robokitchen.scenes.kitchen.surfaces import ASSET, pan_surface, pose
from robokitchen.solvers.ports import Solvers

from . import CFG, DT, Controls, KitchenRuntime
from .dynamics import PAN, PLATE, Dynamics, sweep
from .outcome import assess


@dataclass(frozen=True)
class Action:
    heat: float = 0.0
    tip: np.ndarray | None = None
    event: str | None = None
    add: str | None = None
    g: float = 0.0
    point: tuple = (0.0, 0.0)
    hood: float = 360.0
    extra: tuple[str, float] | None = None


def expert(t, metal, heading=None):
    targets = np.array(CFG["pan_targets"])
    target = np.interp(t, *targets.T)
    heat = (
        float(np.clip(0.36 + 0.05 * (target - metal), 0.0, 1.0))
        if t < CFG["burner_off_s"]
        else 0.0
    )
    x = Action(heat)
    for start, event in CFG["actions"]:
        if abs(t - start) < 0.01:
            x = replace(x, event=event)
    for start, duration, name, grams in CFG["doses"]:
        if start <= t < start + duration:
            theta = (t - start) * 3.2
            x = replace(
                x,
                add=name,
                g=grams * DT / duration,
                point=(0.038 * np.cos(theta), 0.044 * np.sin(theta)),
            )
    for start, end, period in CFG["stir"]:
        if start <= t < end:
            k, r = divmod(t - start, period)
            if r < 1.8 - 1.0e-6 and t - r + 1.8 <= end:
                angle = k * 2.4 + start * 0.27
                if heading is not None and int(k) % 2 == 0:
                    angle = heading((start, k), angle)
                    tip = sweep(r, angle, inward=True)
                else:
                    tip = sweep(r, angle)
                x = replace(x, tip=tip)
    return x


class Task:
    def __init__(
        self,
        seed=CFG["seed"],
        *,
        audio=True,
        room=True,
        flex=True,
        backend="mujoco",
        stage=None,
        solvers=Solvers(),
        contact_layer_m=0.0,
    ):
        self.solvers = solvers
        self.contact_layer_m = contact_layer_m
        self.backend = backend
        self.stage = stage if stage is not None else Usd.Stage.Open(str(ASSET))
        self.sheet = pose(self.stage, "sheet")
        self.audio, self.room, self.flex = audio, room, flex
        self.world = None
        self.reset(seed)

    def reset(self, seed=CFG["seed"]):
        self.close()
        self.world = w = KitchenRuntime(
            self.stage,
            connected=self.room,
            audio_seed=seed if self.audio else None,
            solvers=self.solvers,
        )
        try:
            self.b = Dynamics(
                seed,
                backend=self.backend,
                stage=self.stage,
                contact_layer_m=self.contact_layer_m,
            )
            w.on_close(self.b.close)
            p, origin = pan_surface(w, "skillet")
            p.T[:] = CFG["pan_C"]
            self.d = Load(p, origin, self.b, self.flex, solvers=w.solvers)
            w.bind(self.d)
        except BaseException:
            w.close()
            raise
        self.events = []
        self.previous = None
        self.stroke = None
        return self.observe()

    def _heading(self, key, default):
        # Choose once on approach. Do not chase a rolling piece mid-stroke.
        if self.stroke is None or self.stroke[0] != key:
            angle = default
            xy = self.b.pos[:, :2]
            r = np.linalg.norm(xy, axis=1)
            cand = np.flatnonzero((self.b.where == PAN) & (r > 0.063))
            if len(cand):
                f = self.d.f
                heat = f.center[cand] + 32 * f.soft[cand]
                target = cand[np.argmin(heat - 100 * r[cand])]
                angle = np.arctan2(*xy[target, ::-1]) + 0.36
            self.stroke = (key, angle)
        return self.stroke[1]

    def expert(self):
        return expert(
            round(self.world.elapsed_s, 4),
            self.d.pan.T[self.d.pan.inner].mean(),
            self._heading if CFG.get("aim_at_rim") else None,
        )

    def step(self, x):
        if self.world.elapsed_s >= CFG["duration_s"]:
            raise RuntimeError("Episode complete. Reset before stepping.")
        if self.world.closed:
            raise RuntimeError("closed")
        if not (
            0 <= x.heat <= 1
            and 0 <= x.g <= 5
            and 0 <= x.hood <= 600
            and np.shape(x.point) == (2,)
            and np.linalg.norm(x.point) <= 0.11
        ):
            raise ValueError("invalid control")
        if x.tip is not None and (
            np.shape(x.tip) != (7,)
            or not np.isfinite(x.tip).all()
            or abs(np.linalg.norm(x.tip[3:]) - 1) > 0.0001
            or np.linalg.norm(x.tip[:2]) > 0.112
            or not 0 <= x.tip[2] <= 0.18
        ):
            raise ValueError("invalid blade")
        if x.add not in (None, *INGREDIENTS) or (x.g and x.add is None):
            raise ValueError("invalid dose")
        if x.extra is not None and (
            len(x.extra) != 2
            or x.extra[0] not in INGREDIENTS
            or not 0 < x.extra[1] <= 5
        ):
            raise ValueError("invalid additional dose")
        if x.event is not None:
            if (
                len(self.events) == len(CFG["actions"])
                or x.event != CFG["actions"][len(self.events)][1]
            ):
                raise ValueError("invalid transfer")
        data = self.world.step(
            Controls((x.heat * 145, 0.0, 0.0, 0.0), x.hood), self.sheet, actuation=(x,)
        )
        if x.event is not None:
            self.events.append(x.event)
        data["done"] = self.world.elapsed_s >= CFG["duration_s"]
        self.previous = x
        return data

    def observe(self):
        b = self.b
        d = self.d
        f = d.f
        return {
            "t": self.world.elapsed_s,
            "done": self.world.elapsed_s >= CFG["duration_s"],
            "pan_C": d.pan.T.copy(),
            "seasoning": d.season.copy(),
            "coat": d.f.sum(d.f.coat),
            "flips": b.flips.copy(),
            "pos": b.pos.copy(),
            "rotation": b.Q.copy(),
            "where": b.where.copy(),
            "blade": b.tip.copy(),
            "core_C": f.center.copy(),
            "mix": f.mix.copy(),
            "scale": f.scale.copy(),
            "attached": d.attached.copy(),
            "pressure": b.press.copy(),
            "water": d.water.depth,
            "oil": d.oil.depth,
        }

    def close(self):
        if self.world:
            self.world.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def evaluate(self):
        """Expose task outcome separately from simulation integrity."""
        d = self.d
        return assess(d.f.score, d.attached.T, self.b.where == PLATE, self.b.escaped)
