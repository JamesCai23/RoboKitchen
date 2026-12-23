"""A reduced model for loss of water retention. Fluxes use kg, J and seconds."""

import math
from dataclasses import dataclass

import numpy as np

from robokitchen.solvers.thermal.thermo import CP, REF


@dataclass(frozen=True)
class ReleaseLaw:
    onset_C: float
    span_C: float
    max_fraction: float
    rate_s: float

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()) or not (
            self.span_C > 0 and 0 <= self.max_fraction <= 1 and self.rate_s >= 0
        ):
            raise ValueError("Invalid liquid release law")

    def extract(self, food, released, dt):
        # A hot damaged region can drain connected pores. The cumulative loss
        # cannot exceed the available reservoir, even after a second heating.
        hot = np.clip((food.T - self.onset_C) / self.span_C, 0, 1)
        drive = float(np.max(hot * food.soft))
        remaining = max(0.0, self.max_fraction * food.water0.sum() - released)
        amount = min(
            float(food.water.sum()), remaining * -math.expm1(-dt * self.rate_s * drive)
        )
        if amount <= 0:
            return 0.0, 0.0
        dm = food.water * (amount / food.water.sum())
        dH = dm * CP * (food.T - REF)
        food.water -= dm
        food.H -= dH
        return float(dm.sum()), float(dH.sum())
