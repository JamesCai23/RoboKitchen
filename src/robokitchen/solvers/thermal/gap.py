"""Exchange with exposed food surfaces across a small gap above hot metal."""

import numpy as np

from .thermo import radiation


def gap_power(pan, cells, height, area, occupied, enabled, temperature):
    """Estimate cell power in watts. Caller debits matching metal cells.

    A quarter of the unblocked exposed area approximates the projected
    lower hemisphere. The 2 mm film cutoff limits conduction at contact.
    Air conductivity and the view factor are uncalibrated SI estimates.
    """
    dz = np.maximum(height - pan.z[cells], 0.002)
    projected = area * 0.25 * (1.0 - occupied) * enabled
    footprint = projected / (1.0 + (dz / 0.018) ** 2)
    hot = pan.T[cells]
    eps = 1.0 / (1.0 / pan.spec["emissivity"] + 1.0 / 0.95 - 1.0)
    return footprint * (
        0.030 * (hot - temperature) / dz + eps * radiation(hot, temperature)
    )
