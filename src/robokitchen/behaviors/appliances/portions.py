"""Per-piece cooking on a shared pan. Mass in g, time in s, temperatures in °C."""

import math
import re

KINDS = frozenset(
    [
        "tofu",
        "lotus",
        "shrimp",
        "eggplant",
        "carrot",
        "pepper",
        "potato",
        "beef",
        "mushroom",
        "zucchini",
        "squash",
        "scallop",
    ]
)


def validate_portions(items):
    """Validate trusted reset data before resolving any asset references."""
    if not isinstance(items, list) or not 1 <= len(items) <= 32:
        raise ValueError("portions must be a list of 1–32 pieces")
    ids = set()
    for item in items:
        required = {"id", "kind", "support", "xy_m"}
        if (
            not isinstance(item, dict)
            or not required <= item.keys()
            or (item.keys() - required - {"yaw_rad", "temperature_C"})
        ):
            raise ValueError("invalid portion fields")
        key, kind, support = item["id"], item["kind"], item["support"]
        if (
            not isinstance(key, str)
            or not re.fullmatch("[a-z][a-z0-9_]{0,39}", key)
            or key in ids
        ):
            raise ValueError("duplicate or invalid portion id")
        ids.add(key)
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError("unknown portion kind")
        if not isinstance(support, str) or not re.fullmatch(
            "[a-zA-Z][a-zA-Z0-9_]*", support
        ):
            raise ValueError("invalid portion support")
        xy = item["xy_m"]
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            raise ValueError("invalid portion xy_m")
        vals = (*xy, item.get("yaw_rad", 0), item.get("temperature_C", 22))
        if not all(type(v) in (int, float) and math.isfinite(v) for v in vals):
            raise ValueError("non-finite portion reset")
        if math.hypot(*xy) > 0.45 or not 0 <= vals[-1] <= 200:
            raise ValueError("portion reset outside range")


class Portion:
    """Two outer faces exchanging heat with one core, using estimated coefficients.

    Index zero is local -Z. A rigid flip swaps the dominant contact face. The
    liquid is assumed well mixed and its depth sets upper-face wetting.
    """

    def __init__(self, profile, temperature_C=22.0):
        self.p = profile
        self.core = float(temperature_C)
        self.faces = [self.core, self.core]
        self.sear = [0.0, 0.0]
        self.scorch = [0.0, 0.0]
        self.face_s = [0.0, 0.0]
        self.set_fraction = [0.0, 0.0]
        self.water_g = profile["grams"] * profile["water"]
        self.soft = self.received = self.seconds = self.vapor_g_s = 0.0

    @property
    def surface(self):
        return sum(self.faces) / 2

    @property
    def brown(self):
        return sum(self.sear) / 2

    @property
    def char(self):
        return max(self.scorch)

    def advance(self, dt, source=None, normal=1.0, submerged=0.0):
        """Return net joules withdrawn from the vessel, including reverse conduction."""
        q = self.p
        cap = q["grams"] * q["cp_J_gK"]
        core = self.core
        received = vapor = 0.0
        if source is not None:
            self.seconds += dt
        for i, face in enumerate(self.faces):
            contact = min(1.0, max(0.0, 0.5 + (0.5 - i) * normal))
            power = 0.0
            if source is not None:
                self.face_s[i] += dt * contact
                wet = min(1.0, max(0.0, submerged))
                area = contact * (1 - wet) + 0.625 * wet
                power = q["contact_W_K"] * (source - face) * area
            link = 0.5 * q["internal_W_K"] * (face - core)
            self.core += dt * link / (0.62 * cap)
            face += dt * (power - link - 0.021 * (face - 22)) / (0.19 * cap)
            evap = min(
                self.water_g, dt * max(0.0, face - 85) * 0.00007 * (1 - submerged)
            )
            self.water_g -= evap
            vapor += evap
            face -= evap * 2257 / (0.19 * cap)
            self.faces[i] = face
            # Irreversible visual setting proxy. The thermal dose is estimated,
            # not a measured protein conversion or food-safety threshold.
            self.set_fraction[i] += (1 - self.set_fraction[i]) * -math.expm1(
                -dt * max(0.0, face - 38.0) / 115.0
            )
            self.sear[i] += (1 - self.sear[i]) * -math.expm1(
                -dt * max(0.0, face - 103) / q["brown_Ks"]
            )
            self.scorch[i] += (1 - self.scorch[i]) * -math.expm1(
                -dt * max(0.0, face - 162) / 370
            )
            received += power * dt
        self.soft += (1 - self.soft) * -math.expm1(
            -dt * max(0.0, self.core - 40) / q["soft_Ks"]
        )
        self.vapor_g_s = vapor / dt
        self.received += received
        return received
