"""One sparse thermal grid with separate domains for each free body."""

import numpy as np

from robokitchen.behaviors.cooking.quality import quality
from robokitchen.materials.food import bind
from robokitchen.solvers.contact.batch import PAN
from robokitchen.solvers.ports import Solvers

PITCH = 0.004


def grid(half):
    if half:
        x, y, z = np.mgrid[-5:6, 0:5, -1:2].reshape(3, -1)
        r = np.hypot(x, y + 0.5) / 5.5
        keep = r <= 1
        labels = np.where(r > 0.80, "skin", np.where(r < 0.45, "seed", "flesh"))
        local = np.c_[x / 5.5, (y + 0.5) / 5.5 - 0.4244, z / 3.0]
        core = (z == 0) & (r < 0.73)
    else:
        x, y, z = np.mgrid[-4:5, -4:5, -3:4].reshape(3, -1)
        r = np.hypot(x, y) / 4
        shell = r**2 + ((z / 7 - 0.135) / 0.365) ** 2
        stem = (r < 0.39) & (z <= 0)
        keep = (shell <= 1) | stem
        labels = np.where(
            stem,
            "stem",
            np.where(z < 0, "gill_band", np.where(shell > 0.53, "pellicle", "cap")),
        )
        local = np.c_[x / 4, y / 4, z / 7]
        core = (r < 0.55) & (abs(z - 1) <= 1)
    return np.c_[x, y, z][keep], local[keep], labels[keep], core[keep]


class Tissue:
    def __init__(self, b, *, solvers=Solvers()):
        self.n = len(b.mass)
        self.half = b.spec.half
        self.compression = solvers.compression
        ids = []
        ijk = []
        local = []
        core = []
        mass = []
        params = []
        laws = []
        self.patch = None
        for half, kind in [(True, "zucchini"), (False, "mushroom")]:
            i = np.flatnonzero(self.half == half)
            if not len(i):
                continue
            u, p, labels, c = grid(half)
            w, properties, law = bind(kind, labels, 1.0)
            laws.append({k: np.tile(value, len(i)) for k, value in law.items()})
            ids.extend(np.repeat(i, len(w)))
            ijk.extend((u[None] + i[:, None, None] * [15, 0, 0]).reshape(-1, 3))
            local.extend(np.tile(p, (len(i), 1)))
            core.extend(np.tile(c, len(i)))
            mass.extend((w[None] * b.mass[i, None]).ravel())
            params.append({k: np.tile(val, len(i)) for k, val in properties.items()})
        self.law = {k: np.concatenate([p[k] for p in laws]) for k in laws[0]}
        self.i = np.array(ids)
        # Contacts use body IDs. Keep an explicit mapping when the two
        # geometries are interleaved or a single cohort is present.
        self.order = np.argsort(self.i, kind="stable")
        self.count = np.bincount(self.i, minlength=self.n)
        self.starts = self.count.cumsum() - self.count
        self.core = np.array(core)
        self.local = np.array(local) * np.c_[b.r, b.r, b.h][self.i]
        self.v = v = solvers.tissue(
            np.array(ijk),
            PITCH,
            np.array(mass),
            {k: np.concatenate([param[k] for param in params]) for k in params[0]},
        )
        self.w0 = self.sum(v.water0)
        self.surf = v.exposed_m2 > 0
        self.coat = np.zeros(v.n)
        self.juice = np.zeros(v.n)
        self.squeeze = np.zeros(self.n)
        self.scale = np.ones((self.n, 3))
        self.wet = np.ones(self.n)
        self.measure()

    def sum(self, x):
        return np.bincount(self.i, x, minlength=self.n)

    def measure(self):
        v = self.v

        def avg(x, mask):
            return self.sum(x * mask) / self.sum(mask)

        self.wet = self.sum(v.water) / self.w0
        self.center = avg(v.T, self.core)
        self.soft = avg(v.soft, self.core)
        self.brown = avg(v.brown, self.surf)
        self.char = np.sqrt(avg(v.char**2, self.surf))
        self.score = np.zeros(self.n)
        self.mix = np.zeros((self.n, 5))
        outer = avg(v.soft, self.surf)
        for kind, mask in [("zucchini", self.half), ("mushroom", ~self.half)]:
            self.score[mask], self.mix[mask], _ = quality(
                kind,
                self.soft[mask],
                outer[mask],
                1 - self.wet[mask],
                self.brown[mask],
                self.char[mask],
            )
        self.mass = self.sum(v.water + v.dry + self.coat)

    def enable_patch(self, b):
        from robokitchen.solvers.deformable.patch import PatchField

        if b.name != "isaacsim":
            raise ValueError("Local patches require native contact locations")
        self.patch = PatchField(
            self.local, self.v.water0 + self.v.dry, self.i, self.v, self.law
        )
        b.local_contact = True
        self.ref_moment = self._moment(self.local)
        b.moment_ratio = np.ones((self.n, 1))
        self.peak_local_m = 0.0
        self.patch_count = 0

    def _moment(self, xyz):
        a = self.sum(np.einsum("ij,ij->i", xyz, xyz) * self.patch.weight)
        return np.maximum(a, 1e-12)

    def deform(self, b, dt, enabled=True):
        if not enabled:
            return
        if self.patch is not None:
            u = self.patch.step(self.v, dt, *b.patch)
            self.patch_count += len(b.patch[0])
            self.squeeze.fill(0.0)
            np.maximum.at(self.squeeze, self.i, self.patch.strain)
            self.peak_local_m = max(
                self.peak_local_m, float(self.squeeze.max() * 2 * PITCH)
            )
            b.moment_ratio = (self._moment(self.local + u) / self.ref_moment)[:, None]
            return
        self.scale = self.compression(
            self.squeeze,
            b.press,
            self.soft,
            self.w0,
            self.wet,
            self.sum(self.coat),
            b.mass,
            dt,
        )

    def exchange(self, b, worldpos):
        # One closest tissue cell per pair. Equal and opposite conduction.
        v = self.v
        power = np.zeros(v.n)
        if not len(b.pairs):
            return power
        a, c = b.pairs.T
        active = (b.where[a] == PAN) & (b.where[c] == PAN)
        a, c = a[active], c[active]
        if not len(a):
            return power
        midpoint = (b.pos[a] + b.pos[c]) * 0.5

        def near(part):
            # Vectorized lookup in a ragged list of thermal cells
            count = self.count[part]
            idx = self.starts[part, None] + np.minimum(
                np.arange(count.max()), count[:, None] - 1
            )
            idx = self.order[idx]
            d = worldpos[idx] - midpoint[:, None]
            return idx[
                np.arange(len(part)), np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
            ]

        left, right = near(a), near(c)
        q = 0.009 * (v.T[right] - v.T[left])
        np.add.at(power, left, q)
        np.add.at(power, right, -q)
        return power
