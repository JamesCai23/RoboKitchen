"""Two conservative liquid films and passive salt, oil-soluble and particulate solids."""

from dataclasses import replace

import numpy as np

from robokitchen.backends import Motion
from robokitchen.behaviors.interaction.transfer import transfer
from robokitchen.core import Entity
from robokitchen.materials.fluid import INGREDIENTS, OIL, WATER
from robokitchen.solvers.contact.batch import OUTSIDE, PAN, PLATE
from robokitchen.solvers.ports import Solvers
from robokitchen.solvers.thermal.gap import gap_power
from robokitchen.solvers.thermal.thermo import CP, LV, REF

from .tissue import PITCH, Tissue


class Load:
    def __init__(self, pan, origin, motion: Motion, flex=True, *, solvers=Solvers()):
        self.pan = pan
        self.origin = origin
        self.local_humidity = True
        self.b = motion
        self.entities = tuple(
            Entity(f"piece_{i}", "food", "zucchini" if half else "mushroom", "load")
            for i, half in enumerate(motion.spec.half)
        )
        self.flex = flex
        self.f = Tissue(motion, solvers=solvers)
        self.oil = solvers.film(pan, OIL)
        self.water = solvers.film(pan, WATER)
        self.plume = solvers.plume()
        self.season = np.zeros((3, len(pan.T)))
        self.attached = np.zeros((3, self.f.n))
        self.inputs = np.zeros(5)
        self.salt = self.pepper = 0.0
        self.last = {}
        self.time = self.vent = self.absorbed = self.shear_kg = 0.0
        self.pending = None
        self.xy = pan.xyz[:, :2]
        self.ids = np.full(pan.valid.shape, -1)
        self.ids[pan.valid] = np.arange(len(pan.T))
        self.inner = np.flatnonzero(pan.inner)
        self.initial = self.stored()
        self.balance = 0.0
        self.maxstrain = 0.0
        self.maxpress = 0.0
        self.pair_J = 0.0
        self.gap_exchange = False
        self.gap_J = 0.0

    def stored(self):
        return (
            self.f.v.stored()
            + self.pan.stored()
            + self.water.H.sum()
            + self.oil.H.sum()
        )

    def cell(self, xy):
        p = self.pan
        xy = (
            xy
            * np.minimum(
                1.0,
                (p.h * (p.size // 2 - 1))
                / np.maximum(1e-10, np.linalg.norm(xy, axis=1)),
            )[:, None]
        )
        ix = np.rint(xy / p.h).astype(int) + p.size // 2
        return self.ids[ix[:, 1], ix[:, 0]]

    def apply(self, action):
        if self.pending is not None:
            raise ValueError("Pending action")
        self.pending = action

    def dose(self, a):
        water, oil, *solids = np.array(INGREDIENTS[a.add]) * a.g * 0.001
        self.inputs += np.r_[water, oil, solids]
        self.salt += a.g * (a.add == "salt")
        self.pepper += a.g * (a.add == "pepper")
        if a.add == "parsley":
            mask = self.b.where == PLATE
            if mask.any():
                self.attached += np.array(solids)[:, None] * mask / mask.sum()
                return 0.0
        wide = a.add in ("pepper", "salt", "herbs")
        spread = 0.059 if wide else 0.026
        w = self.pan.inner * np.exp(
            -0.5 * np.sum(((self.xy - a.point) / spread) ** 2, axis=1)
        )
        w /= w.sum()
        self.water.mass += water * w
        self.oil.mass += oil * w
        self.season += np.array(solids)[:, None] * w
        return oil * 1000.0

    def stir(self, dt):
        b = self.b
        if b.last_tip is None or b.tip[2] > 0.029:
            return
        from scipy.spatial.transform import Rotation

        R = Rotation.from_quat(b.tip[3:], scalar_first=True).as_matrix()
        d = (self.xy - b.tip[:2]) @ R[:2, :2]
        ids = np.flatnonzero(
            (abs(d[:, 1]) < 0.037) & (abs(d[:, 0]) < 0.019) & self.pan.inner
        )
        dst = self.cell(self.xy[ids] - 0.014 * R[None, :2, 0])
        strength = 0.47 * max(0, 1.0 - max(0.0, b.tip[2]) / 0.029)
        if not len(ids):
            return
        for l in (self.oil, self.water):
            self.shear_kg += strength * l.mass[ids].sum()
            for field in (l.mass, l.H):
                take = strength * field[ids]
                field[ids] -= take
                np.add.at(field, dst, take)
        x = strength * self.season[:, ids]
        self.season[:, ids] -= x
        np.add.at(self.season.T, dst, x.T)

    def transfer(self, idx, base, dt):
        """Dissolution and film pickup compete for a finite stock at the same cells."""
        f = self.f
        v = f.v
        b = self.b
        ids = self.cell(b.pos[:, :2])
        wet = np.clip(self.water.depth[ids] / 0.00017, 0, 1)
        fat = np.clip(self.oil.depth[ids] / 0.00006, 0, 1)
        gate = b.touch * (self.b.where == PAN)
        rates = (
            np.array(
                [0.025 + 0.30 * wet, 0.022 + 0.23 * fat, 0.012 + 0.04 * (wet + fat)]
            )
            * gate
        )
        amount = self.season[:, ids] * -np.expm1(-dt * rates)
        # Saturated films wash soluble seasoning back off the food.
        amount[0] -= self.attached[0] * wet * gate * 0.018 * dt
        np.add.at(self.season.T, ids, -amount.T)
        self.attached += amount
        if len(b.pairs):
            u, w = b.pairs.T
            flux = 0.024 * dt * (self.attached[:, w] - self.attached[:, u])
            np.add.at(self.attached.T, u, flux.T)
            np.add.at(self.attached.T, w, -flux.T)
        oil = self.oil
        desire = np.maximum(0.0, PITCH**2 * 0.19 - f.coat)
        take = desire * base * 0.12 * dt * np.minimum(1.0, oil.depth[idx] / 0.00008)
        total = np.bincount(idx, take, len(oil.mass))
        take *= np.minimum(1.0, 0.5 * oil.mass / np.maximum(total, 1.0e-24))[idx]
        heat = take * oil.cp * (oil.T[idx] - REF)
        oil.mass -= np.bincount(idx, take, len(oil.mass))
        oil.H -= np.bincount(idx, heat, len(oil.mass))
        v._solid += take * oil.cp
        f.coat += take
        v.H += heat
        # Exudate depends on cell water, heat, softening and local dissolved seasoning.
        salt = self.attached[0] / np.maximum(0.00004, f.mass)
        release = np.maximum(
            v.water0 * np.where(f.half[f.i], 0.08, 0.24) - f.juice, 0.0
        )
        dm = (
            np.minimum(
                v.water,
                release
                * (
                    -np.expm1(
                        -dt
                        * (0.022 + 2 * salt[f.i])
                        * v.soft
                        * np.clip((v.T - 42) / 38, 0, 1)
                    )
                ),
            )
            * gate[f.i]
        )
        q = CP * dm * (v.T - REF)
        f.juice += dm
        v.water -= dm
        v.H -= q
        v.T[:] = REF + v.H / v.capacity_J_K
        self.water.mass += np.bincount(idx, dm, len(oil.mass))
        self.water.H += np.bincount(idx, q, len(oil.mass))
        return 0.32 - 0.13 * fat + 0.035 * wet

    def advance_motion(self, frame):
        a = self.pending
        if a.event:
            transfer(self.b, a.event)
            frame.emit("transfer", "load", a.event)
        if a.add:
            frame.emit(f"dose.{a.add}_g", "load", a.g)
        if a.extra:
            frame.emit(f"dose.{a.extra[0]}_g", "load", a.extra[1])
        self.b.step(a.tip)
        for i in np.flatnonzero(self.b.press):
            frame.emit("turner_contact_N", self.entities[i].id, float(self.b.press[i]))

    def step(self, dt, sites, watts, transfer, room=22.0, humidity=0.0082):
        a, self.pending = self.pending, None
        b, f, p = self.b, self.f, self.pan
        v, i = f.v, f.i
        dose = self.dose(a) if a.add else 0.0
        if a.extra is not None:
            dose += self.dose(
                replace(a, add=a.extra[0], g=a.extra[1], point=(0.0, 0.0))
            )
        self.stir(dt)
        f.deform(b, dt, self.flex)
        self.maxstrain = max(self.maxstrain, float(f.squeeze.max()))
        self.maxpress = max(self.maxpress, b.blade_force)
        local = f.local * f.scale[i] if f.patch is None else f.local + f.patch.u
        pos = b.pos[i] + np.einsum("ijk,ik->ij", b.Q[i], local)
        idx = self.cell(pos[:, :2])
        bottom = np.full(f.n, np.inf)
        np.minimum.at(bottom, i, pos[:, 2])
        depth = pos[:, 2] - bottom[i]
        # A piece supported by another piece has no direct metal contact.
        base = np.clip(1 - depth / 0.005, 0, 1) * b.touch[i] * f.surf
        press = b.press[i] * 0.18 if f.patch is None else 1.5 * f.patch.strain
        base *= np.clip(0.75 + f.soft[i] * 0.32 + press, 0, 1.0)
        area = PITCH**2 * f.scale[i, 0] ** 2
        for l, car in ((self.water, 0), (self.oil, 1)):
            l.flow(p, np.array([0.0, 0.0, 1.0]), dt, car == 1, tracer=self.season[car])
        friction = self.transfer(idx, base, dt)
        b.resize(f.scale, f.mass + self.attached.sum(0), friction)
        wet = np.minimum(1.0, self.water.depth / 0.00009)
        fat = np.minimum(1.0 - wet, self.oil.depth / 0.00007)
        for layer, cover in [(self.water, wet), (self.oil, fat)]:
            layer.heat(p, dt, cover, 1300.0)
        # Thin liquid contacts can cover some of the gaps under a rolling cap.
        wet_base = np.maximum(base, np.clip(1.0 - depth / 0.008, 0, 1) * b.touch[i])
        # Nominal voxel footprints include air voids, especially under the ridged cut.
        contact_area = area * np.where(f.half[i], 0.116, 0.78)
        q = (
            contact_area
            * v.p["contact"]
            * base
            * (1.0 - wet[idx] - fat[idx])
            * (p.T[idx] - v.T)
        )
        if self.gap_exchange:
            gap = gap_power(
                p,
                idx,
                pos[:, 2],
                v.exposed_m2 * f.scale[i, 0] ** 2,
                wet_base,
                b.where[i] == PAN,
                v.T,
            )
            q += gap
            self.gap_J += dt * gap.sum()
        p.T -= dt * np.bincount(idx, q, len(p.T)) / p.cap
        for layer, cover in [(self.water, wet), (self.oil, fat)]:
            G = contact_area * wet_base * cover[idx] * v.p["contact"] * 1.23
            q += layer.exchange(idx[None], G[None], v.T, dt)
        steam = self.water.evaporate(p, dt, humidity, 0.00009)
        self.absorbed += dt * q.sum()
        air = np.maximum(0.0, v.exposed_m2 * f.scale[i, 0] ** 2 - area * base)
        air *= np.where(
            b.where[i] == OUTSIDE, 0.0, np.where(b.where[i] == PAN, 0.43, 0.38)
        )
        loss = air * 14.0 * (v.T - room)
        pair = f.exchange(b, pos)
        self.pair_J += abs(pair).sum() * dt * 0.5
        steam += v.step(dt, q - loss + pair, humidity, air_area_m2=air)
        f.measure()
        self.vent += steam
        if p.spec.get("induction"):
            from robokitchen.behaviors.appliances.induction import coupling

            source = coupling(p, sites, (self.origin, np.eye(3)), transfer)
        else:
            source = p.flame_map(sites, (self.origin, np.eye(3)), transfer)
        p.power = watts @ source
        captured = source.sum(1) * watts
        out = (
            p.advance(dt, room)
            + loss.sum()
            + self.plume.eject(self.oil, dt, False) / dt
        )
        self.balance += dt * (captured.sum() - out) - LV * steam
        self.time += dt
        error = (
            np.r_[
                self.water.mass.sum() + v.water.sum() + self.vent - f.w0.sum(),
                self.oil.mass.sum() + f.coat.sum() + self.plume.total_kg,
                self.season.sum(1) + self.attached.sum(1),
            ]
            - self.inputs
        )
        self.last = {
            "t_s": self.time,
            "pan_C": p.T.mean(),
            "contact": int((b.touch > 0).sum()),
            "burner_W": watts.sum(),
            "vent_g": self.vent * 1000,
            "pan_water_g": self.water.mass.sum() * 1000,
            "steam_g_s": steam * 1000 / dt,
            "added_g": self.inputs[0] * 1000,
            "oil_g": self.inputs[1] * 1000,
            "pan_oil_g": self.oil.mass.sum() * 1000,
            "coat_g": f.coat.sum() * 1000,
            "released_g": f.juice.sum() * 1000,
            "pan_food_J": self.absorbed,
            "contact_cm2": (contact_area * base).sum() * 1e4,
            "pour_g": dose,
            "salt_g": self.salt,
            "pepper_g": self.pepper,
            "press_N": b.blade_force,
            "energy_error_J": self.stored() - self.initial - self.balance,
            "inventory_error_g": abs(error).max() * 1000,
        }
        return captured, [(self.origin + [0, 0, 0.13], out, steam / dt)]
