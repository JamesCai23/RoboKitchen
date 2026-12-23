"""Thermal appliance components with SI inputs."""

import json
import math
from pathlib import Path

import numpy as np

from robokitchen.solvers.thermal.thermo import LV, SIGMA

BASE = Path(__file__).resolve().parent


def prim(s, k):
    obj = s.GetPrimAtPath("/World/" + k)
    if not obj:
        raise ValueError(k)
    return obj


def grab(obj, key):
    return float(obj.GetAttribute(key).Get())


class Combustion:
    """Methane flamelets, ambient oxidizer reservoir. kg/s and W at each site."""

    def __init__(self, range_prim, spec):
        rows = json.loads((BASE / "chemistry.json").read_text())["rows"]
        self.lookup = {key: np.array([r[key] for r in rows]) for key in rows[0]}
        self.fmax, self.low, self.high, self.area = [
            grab(range_prim, "combustion:" + key)
            for key in ("maxFuelKgS", "phiLow", "phiHigh", "jetAreaM2")
        ]
        if not (0.78 <= self.low <= self.high <= 1 and self.area > 0 and self.fmax > 0):
            raise ValueError("Operating point outside the methane flame library")
        self.threshold = spec["threshold_deg"]
        self.limit = spec["full_deg"]
        self.fuel = np.zeros(len(spec["dials"]))

    def burn(self, dt, angles):
        valve = np.clip(
            (np.asarray(angles) - self.threshold) / (self.limit - self.threshold),
            0.0,
            1.0,
        )
        if valve.shape != self.fuel.shape or not np.isfinite(valve).all():
            raise ValueError("Bad knob samples")
        # Automatic ignition and valve lag. No accumulation of unburnt gas.
        target = self.fmax * np.where(valve > 0, 0.095 + 0.905 * valve**1.20, 0.0)
        self.fuel += (1.0 - np.exp(-dt / 0.055)) * (target - self.fuel)
        self.fuel[self.fuel < self.fmax * 0.001] = 0.0
        frac = self.fuel / self.fmax
        phi = self.low + (self.high - self.low) * frac

        def at(k):
            return np.interp(phi, self.lookup["phi"], self.lookup[k])

        inlet = self.fuel / at("y_fuel")
        cone = np.sqrt(
            np.maximum(
                (inlet / (at("rho0") * self.area * at("S_L_m_s"))) ** 2 - 1.0, 0.0
            )
        )
        return dict(
            fuel_kg_s=self.fuel.copy(),
            power_W=self.fuel * at("release_J_kg"),
            water_kg_s=self.fuel * at("water_kg_kg"),
            co2_kg_s=self.fuel * at("carbon_dioxide_kg_kg"),
            o2_kg_s=self.fuel * at("oxygen_kg_kg"),
            air_kg_s=inlet - self.fuel,
            level=frac,
            burnt_K=np.where(frac > 0, at("T_max_K"), 295.15),
            phi=phi,
            jet_m=np.where(frac > 0, np.minimum(0.032, 0.006 + 0.00235 * cone), 0.0),
        )


class Sheet:
    """Thickness-averaged finite volumes in the baking tray's local xy frame."""

    def __init__(self, obj, spec):
        self.s = spec
        self.T = np.full((14, 18), 22.0)
        self.half = np.asarray(spec["half_m"])
        self.cap = spec["capacity_J_K"] / self.T.size
        self.a = 4 * np.prod(self.half) / self.T.size
        self.e = grab(obj, "thermal:emissivity")
        self.alpha = grab(obj, "thermal:conductivityWmK") / (
            grab(obj, "thermal:densityKgM3") * grab(obj, "thermal:specificHeatJkgK")
        )
        self.dx, self.dy = self.half * 2 / np.array(self.T.shape[::-1])
        x, y = np.meshgrid(
            (np.arange(18) + 0.5) * self.dx - self.half[0],
            (np.arange(14) + 0.5) * self.dy - self.half[1],
        )
        self.xy = np.stack([x, y], axis=-1)
        self.oil_mg = grab(obj, "smoke:oilResidueMg")
        self.water = spec["water_kg"]
        if min(self.oil_mg, self.water) < 0:
            raise ValueError("Invalid initial load")

    def weights(self, sites, pose):
        pos, R = pose
        site = (sites - np.asarray(pos)) @ R
        r2 = np.square(self.xy[None, :, :, :] - site[:, None, None, :2]).sum(-1)
        kernel = np.exp(-r2 / (2 * 0.060**2)) * self.a / (2 * np.pi * 0.060**2)
        separation = -site[:, 2]
        gap = np.where(
            separation < -0.004,
            0.0,
            np.clip(1 - np.maximum(0.0, separation - 0.028) / 0.052, 0, 1),
        )
        return kernel * gap[:, None, None] * max(0.0, R[2, 2]) ** 2 * self.s["transfer"]

    def stored(self):
        return float((self.cap + self.water * 4180 / self.T.size) * np.sum(self.T - 22))

    def step(self, dt, footprint, power, room_C, rh_ratio, cavity_W=None):
        t = self.T
        from_hob = (footprint * power[:, None, None]).sum(0)
        captured = footprint.sum((1, 2)) * power
        d = np.zeros_like(t)
        for axis, h in enumerate([self.dy, self.dx]):
            transfer = np.diff(t, axis=axis) * self.cap * self.alpha / h**2
            a, b = (d[:-1], d[1:]) if axis == 0 else (d[:, :-1], d[:, 1:])
            a += transfer
            b -= transfer
        inside = cavity_W is not None
        loss = (
            np.zeros_like(t)
            if inside
            else (
                self.s["ua_W_K"] * (t - room_C) / t.size
                + self.e
                * SIGMA
                * 2
                * self.a
                * ((t + 273.15) ** 4 - (room_C + 273.15) ** 4)
            )
        )
        q = d + from_hob - loss
        if inside:
            q += float(cavity_W) / t.size
        # Optional lumped moisture on a wet sheet. Cabin humidity isn't resolved.
        evap = 0.0
        if self.water and not inside:
            x = float(t.mean())
            ps = 610.94 * np.exp(17.625 * min(x, 100) / (min(x, 100) + 243.04))
            partial = rh_ratio * 101325 / (0.621945 + rh_ratio)
            evap = min(
                self.water, dt * 0.00045 * max(ps - partial, 0) / (461.5 * (x + 273.15))
            )
        h = (
            (t - 22) * (self.cap + self.water * 4180 / t.size)
            + dt * q
            - evap * LV / t.size
        )
        self.water -= evap
        t[:] = 22 + h / (self.cap + self.water * 4180 / t.size)
        # Optional empirical oil residue -> transported fine aerosol. No flame smoke for clean gas.
        release = 0.0
        if not inside and self.oil_mg > 0:
            rate = 0.018 * np.clip((t - 165) / 40, 0.0, 3.0) ** 2
            release = self.oil_mg * (-math.expm1(-float(rate.mean()) * dt))
            self.oil_mg -= release
        return captured, float(loss.sum()), evap / dt, release / dt
