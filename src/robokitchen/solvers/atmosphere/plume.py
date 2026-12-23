"""Optional fine aerosol production by hot oil, independent of water phase change."""

import numpy as np


class Plume:
    # Empirical escaped fraction per second at 210 C, not an oil smoke point database.
    def __init__(self, onset_C=170.0, rate_s=0.00065, lid_escape=0.035):
        if rate_s < 0 or not 0 <= lid_escape <= 1:
            raise ValueError("Invalid aerosol parameters")
        self.onset_C, self.rate_s, self.lid_escape = onset_C, rate_s, lid_escape
        self.total_kg = self.kg_s = 0.0

    def eject(self, oil, dt, covered):
        """Remove mass and its sensible enthalpy from the same hot film cells.

        The unresolved fraction caught by the lid immediately returns to the
        film. Escaped droplets cool to the reference temperature in the air.
        """
        activity = np.clip((oil.T - self.onset_C) / 40, 0, 3) ** 2
        rate = self.rate_s * (self.lid_escape if covered else 1)
        fraction = -np.expm1(-dt * rate * activity)
        dm, dh = oil.mass * fraction, oil.H * fraction
        oil.mass -= dm
        oil.H -= dh
        mass = float(dm.sum())
        self.total_kg += mass
        self.kg_s = mass / dt
        return float(dh.sum())
