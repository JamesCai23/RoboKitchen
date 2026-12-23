"""Sensor-state batch service. A transfer is a task primitive, not robot control."""

from dataclasses import replace

import numpy as np

from robokitchen.solvers.contact.batch import PAN, PLATE, RESERVE

from . import CFG


class Service:
    """Limit carry-over cooking by moving hot portions out of the pan in batches."""

    def __init__(self, *, finish=True):
        self.finish = finish
        self.moves = []

    def command(self, env):
        a = env.expert()
        clock = round(env.world.elapsed_s, 4)
        b = env.b
        f = env.d.f
        if self.finish and clock == 0:
            env.d.gap_exchange = True
            b.yield_on_contact = True
        active = b.where == PAN
        ready_for_service = (env.d.attached > 0).all(axis=0)
        # Ingredients retain core heat after a transfer. Use core softening
        # and temperature, never the outcome function, to choose portions.
        if clock % 8 == 0 and not a.event:
            if 88 <= clock <= 208:
                stop = (f.soft >= 0.24) | ((f.soft >= 0.184) & (f.center >= 78))
                self.lift(env, clock, active & f.half & stop, RESERVE)
            if 656 <= clock <= 816:
                stop = f.soft >= np.where(f.half, 0.286, 0.238)
                self.lift(env, clock, active & stop & ready_for_service, PLATE)
        # Maintain a higher target for the cooler mushroom cores and the
        # late simmer. Retain the authored burner limits and off time.
        if 382 <= clock < CFG["burner_off_s"]:
            cold = (b.where == PAN) & (f.soft < np.where(f.half, 0.225, 0.19))
            if cold.any():
                targets = np.asarray(CFG["pan_targets"])
                add = 8.0 if clock < 640 else 12.0
                target = np.interp(clock, *targets.T) + add
                # Keep browning during the mushroom-only phase while cores are cold.
                if self.finish and 382 <= clock < 610:
                    target = max(target, 126.0)
                temp = env.d.pan.T[env.d.pan.inner].mean()
                a = replace(
                    a, heat=float(np.clip(0.36 + 0.05 * (target - temp), 0.0, 1.0))
                )
        if a.event in ("reserve", "plate"):
            # Clear the existing pile when the last cohort enters the bowl.
            if np.any((b.where == PLATE) | (b.where == RESERVE)):
                self.lift(
                    env, clock, b.where == PAN, PLATE if a.event == "plate" else RESERVE
                )
        return a

    def lift(self, env, clock, mask, destination):
        ids = np.flatnonzero(mask)
        if not len(ids):
            return
        b = env.b
        held = (b.where == PLATE) | (b.where == RESERVE)
        height = max(0.0, float(b.pos[held, 2].max()) + 0.008) if held.any() else 0.0
        self.moves.append(
            {
                "t": clock,
                "ids": ids.tolist(),
                "to": "reserve" if destination == RESERVE else "plate",
                "soft": env.d.f.soft[ids].tolist(),
                "core_C": env.d.f.center[ids].tolist(),
            }
        )
        b.release(ids, destination, extra_height=height)
