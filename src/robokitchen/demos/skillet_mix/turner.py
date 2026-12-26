"""The render mesh and the collision hulls share the same offset turner profile.
Coordinates are relative to the leading edge, in metres.
"""

import numpy as np

# x, half width, half thickness, mid-height, superellipse exponent
FACE = (
    (0, 0.030, 0.00035, 0.0004, 0.33),
    (0.002, 0.034, 0.0008, 0.00085, 0.33),
    (0.018, 0.034, 0.0017, 0.0017, 0.33),
)
ORIGINAL = (
    (0.058, 0.032, 0.0035, 0.0035, 0.33),
    (0.078, 0.026, 0.0045, 0.0045, 0.33),
    (0.089, 0.016, 0.0054, 0.006, 0.33),
    (0.107, 0.010, 0.006, 0.009, 0.65),
    (0.155, 0.009, 0.007, 0.020, 0.85),
    (0.26, 0.011, 0.009, 0.041, 0.8),
    (0.32, 0.011, 0.009, 0.056, 0.7),
    (0.326, 0.009, 0.007, 0.057, 0.7),
)
OFFSET = (
    (0.044, 0.032, 0.0030, 0.0031, 0.33),
    (0.053, 0.027, 0.0036, 0.0048, 0.37),
    (0.060, 0.020, 0.0048, 0.010, 0.44),
    (0.069, 0.013, 0.0065, 0.022, 0.56),
    (0.080, 0.010, 0.0064, 0.039, 0.64),
    (0.093, 0.009, 0.0056, 0.052, 0.7),
    (0.108, 0.009, 0.0059, 0.059, 0.74),
    (0.150, 0.009, 0.007, 0.070, 0.85),
    (0.260, 0.011, 0.009, 0.090, 0.80),
    (0.320, 0.011, 0.009, 0.100, 0.70),
    (0.326, 0.009, 0.007, 0.101, 0.70),
)


def rings(original=False):
    angle = np.arange(24) * np.pi / 12
    y, z = np.cos(angle), np.sin(angle)
    return np.array(
        [
            np.c_[
                np.full(24, x),
                w * np.sign(y) * abs(y) ** power,
                mid + h * np.sign(z) * abs(z) ** power,
            ]
            for x, w, h, mid, power in FACE + (ORIGINAL if original else OFFSET)
        ]
    )


def hulls():
    pts = rings()
    # Each hull spans one near-linear section. A single hull fills the bend.
    for i, j in ((0, 3), (3, 5), (5, 7), (7, 9), (9, 10), (10, 13)):
        yield pts[i : j + 1, ::2].reshape(-1, 3)
