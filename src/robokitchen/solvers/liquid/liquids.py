"""Independent finite-volume oil and exudate inventories on the metal grid.

The two liquids occupy complementary subareas. No oil/water equilibrium
temperature, free-surface reconstruction or pressure balance in the fluid.
"""

import numpy as np
from scipy.spatial import cKDTree

from robokitchen.solvers.thermal.thermo import CP, LV, REF

from .release import ReleaseLaw


def scatter(ids, weights, values, n):
    return np.bincount(ids.ravel(), (weights * values).ravel(), minlength=n)


class Layer:
    def __init__(self, pan, cp, rho, k, diffusivity, mobility):
        self.cp, self.rho, self.k = cp, rho, k
        self.diff, self.mobility = diffusivity, mobility
        self.mass = np.zeros_like(pan.T)
        self.H = np.zeros_like(pan.T)
        self.area = pan.area
        self.food_J = 0.0
        self.edge = np.linalg.norm(pan.xyz[pan.i] - pan.xyz[pan.j], axis=1)

    @property
    def depth(self):
        return self.mass / (self.area * self.rho)

    @property
    def T(self):
        return REF + np.divide(
            self.H, self.cp * self.mass, out=np.zeros_like(self.H), where=self.mass > 0
        )

    def flow(self, pan, up, dt, hot_oil=False, *, tracer=None):
        # A depth-averaged diffusion + downslope flux. Limit the donor sum
        # before moving both liquid mass and associated sensible enthalpy.
        i, j = pan.i, pan.j
        h = self.depth
        z = pan.xyz @ up
        dz = z[i] - z[j]
        temp = self.T
        mobility = 1.0
        if hot_oil:
            mobility = np.clip(
                np.exp(0.008 * (0.5 * (temp[i] + temp[j]) - 100)), 0.35, 2.5
            )
        flux = mobility * (
            self.diff * (h[i] - h[j])
            + self.mobility * np.where(dz >= 0, h[i], h[j]) * dz
        )
        flux *= dt * self.rho * pan.h / self.edge
        src = np.where(flux >= 0, i, j)
        dst = np.where(flux >= 0, j, i)
        out = np.bincount(src, abs(flux), len(h))
        dm = abs(flux) * np.minimum(1.0, 0.85 * self.mass / np.maximum(out, 1e-30))[src]
        if tracer is not None:
            # Dissolved mass follows the same limited donor volume.
            moved = tracer[src] * (dm / np.maximum(self.mass[src], 1.0e-30))
            tracer += np.bincount(dst, moved, len(h)) - np.bincount(src, moved, len(h))
        energy = dm * self.cp * (temp[src] - REF)
        for a, f in ((self.mass, dm), (self.H, energy)):
            a += np.bincount(dst, f, len(h)) - np.bincount(src, f, len(h))

    def heat(self, pan, dt, coverage, pan_h):
        cap = self.cp * self.mass
        reduced = cap * pan.cap / (cap + pan.cap)
        rate = pan_h * self.area * coverage / np.maximum(reduced, 1e-30)
        heat = (pan.T - self.T) * reduced * -np.expm1(-rate * dt)
        pan.T -= heat / pan.cap
        self.H += heat

    def exchange(self, ids, G, T, dt):
        # Total heat transfer out of each liquid cell is bounded by capacity,
        # even when hundreds of face quadrature points touch the same cell.
        n = len(self.mass)
        cap = self.cp * self.mass
        sum_G = np.bincount(ids.ravel(), G.ravel(), minlength=n)
        limit = np.minimum(1.0, 0.72 * cap / np.maximum(dt * sum_G, 1e-30))
        power = G * limit[ids] * (self.T[ids] - T)
        self.H -= dt * np.bincount(ids.ravel(), power.ravel(), minlength=n)
        self.food_J += dt * power.sum()
        return power.sum(0)

    def evaporate(self, pan, dt, humidity, wet_depth, boil_only=False):
        # Excess energy in a fully boiled cell goes back to the metal.
        a = self
        cap = CP * a.mass
        boil = np.maximum(0, a.H - (100.0 - REF) * cap) / (LV - (100.0 - REF) * CP)
        if not boil_only:
            temp = np.clip(a.T, 0.0, 100.0)
            delta = 610.94 * np.exp(
                17.625 * temp / (temp + 243.04)
            ) - 101325 * humidity / (0.621945 + humidity)
            area = a.area * np.minimum(a.depth / wet_depth, 1.0)
            surface = (
                dt * 0.012 * area * np.maximum(0.0, delta) / (461.5 * (temp + 273.15))
            )
            limit = np.maximum(0.0, a.H + cap * REF) / (LV + CP * REF)
            boil = np.maximum(boil, np.minimum(surface, limit))
        dm = np.minimum(boil, a.mass)
        a.mass -= dm
        a.H -= LV * dm
        empty = a.mass == 0
        pan.T[empty] += a.H[empty] / pan.cap[empty]
        a.H[empty] = 0.0
        return dm.sum()


class PanLiquids:
    def __init__(self, pan, plate, spec):
        self.cfg = spec
        self.oil_kg = spec["oil_g"] * 0.001
        self.wet = spec["wet_depth_m"]
        self.pan_h = spec["pan_h_W_m2K"]
        vals = [
            v for k, v in spec.items() if k not in ("release", "oil_center_m", "drain")
        ]
        if (
            not np.isfinite(vals).all()
            or min(vals) < 0
            or min(
                self.wet,
                spec["oil_sigma_m"],
                spec["oil_density_kg_m3"],
                spec["oil_cp_J_kgK"],
                spec["oil_conductivity_W_mK"],
            )
            <= 0
        ):
            raise ValueError("Invalid liquid configuration")
        m = spec["gravity_mobility_m_s"]
        self.oil = Layer(
            pan,
            spec["oil_cp_J_kgK"],
            spec["oil_density_kg_m3"],
            spec["oil_conductivity_W_mK"],
            spec["oil_diffusivity_m2_s"],
            m,
        )
        self.water = Layer(pan, CP, 1000.0, 0.6, spec["water_diffusivity_m2_s"], m)
        xy = pan.xyz[:, :2] - spec["oil_center_m"]
        weight = pan.inner * np.exp(
            -0.5 * np.sum(xy**2, axis=1) / spec["oil_sigma_m"] ** 2
        )
        if not np.isfinite(weight).all() or weight.sum() <= 0:
            raise ValueError("invalid deposit")
        self.oil.mass[:] = self.oil_kg * weight / weight.sum()
        self.cup = self.cup_J = self.steam = 0.0
        self.drain = spec.get("drain", False)
        self.released = np.zeros_like(plate.z)
        self.release = None
        self.cover = np.zeros_like(plate.gap)
        release = spec.get("release")
        if release and plate.sample.kind == "mushroom":
            law = dict(release)
            tissue = law.pop("tissue")
            self.rate = np.array([tissue[label] for label in plate.sample.labels])
            if not np.isfinite(self.rate).all() or self.rate.min() < 0:
                raise ValueError("Invalid tissue factor")
            self.release = ReleaseLaw(**law)
            # Project each material column to its nearest exposed cut site.
            self.outlet = cKDTree(plate.xy).query(
                plate.cell_modes[:, 1:3] * plate.L + plate.center
            )[1]

    def stored(self):
        return self.oil.H.sum() + self.water.H.sum() + self.cup_J

    def extract(self, volume, ids, w, dt):
        law = self.release
        hot = np.clip((volume.T - law.onset_C) / law.span_C, 0.0, 1.0)
        drive = hot * volume.soft * self.rate
        remaining = np.maximum(law.max_fraction * volume.water0 - self.released, 0.0)
        amount = np.minimum(
            volume.water, remaining * -np.expm1(-law.rate_s * drive * dt)
        )
        energy = amount * CP * (volume.T - REF)
        self.released += amount
        volume.water -= amount
        volume.H -= energy
        if self.drain:
            self.cup += amount.sum()
            self.cup_J += energy.sum()
        else:
            for a, value in ((self.water.mass, amount), (self.water.H, energy)):
                by_site = np.bincount(self.outlet, value, minlength=ids.shape[1])
                a += scatter(ids, w, by_site, len(a))

    def prepare(self, pan, volume, dt, ids, w, up, supported):
        if self.release and supported:
            self.extract(volume, ids, w, dt)
        if self.oil_kg:
            self.oil.flow(pan, up, dt, True)
        if self.water.mass.any():
            self.water.flow(pan, up, dt)
        water = np.minimum(self.water.depth / self.wet, 1.0)
        oil = np.minimum(self.oil.depth / self.wet, 1.0 - water)
        self.water.heat(pan, dt, water, self.pan_h)
        self.oil.heat(pan, dt, oil, self.pan_h)
        self.wet_water = water
        return self.evaporate(pan, dt, 0.0, boil_only=True)

    def evaporate(self, pan, dt, humidity, boil_only=False):
        dm = self.water.evaporate(pan, dt, humidity, self.wet, boil_only)
        self.steam += dm
        return dm

    def bridges(self, ids, w, free, gap, interface, supported):
        # Only the non-solid fraction can carry a liquid bridge. Split it
        # separately for every interpolation edge before summing back to food.
        remain = w.copy()
        wet = []
        for layer in (self.water, self.oil):
            part = (
                np.minimum(remain, w * layer.depth[ids] / gap)
                if supported
                else np.zeros_like(w)
            )
            remain -= part
            wet.append(
                (layer, part * free * interface / (1 + interface * gap / layer.k))
            )
        self.cover = (
            np.clip(1.0 - remain.sum(0), 0.0, 1.0) if supported else np.zeros_like(free)
        )
        return remain, wet

    def record(self, plate):
        return {
            "oil_g": 1000 * self.oil.mass.sum(),
            "oil_error_g": 1000 * (self.oil.mass.sum() - self.oil_kg),
            "juice_g": 1000 * self.water.mass.sum(),
            "released_g": 1000 * self.released.sum(),
            "cup_g": 1000 * self.cup,
            "steam_g": 1000 * self.steam,
            "oil_J": self.oil.food_J,
            "juice_J": self.water.food_J,
            "liquid_area_cm2": 1.0e4
            * (plate.h * plate.scale) ** 2
            * np.sum((1 - plate.contact) * self.cover),
        }
