"""Estimated induction coupling for tagged flat hobs, SI units."""

import numpy as np


def coupling(pan, sites, pose, efficiency):
    """Deposit in the metal directly over the coil. Assume compatible cookware."""
    p, rotation = pose
    local = (sites - p) @ rotation
    center = np.linalg.norm(local[:, :2], axis=1)
    # The legacy jet origins are recessed under the visible cooktop.
    # Reject a raised, inverted or significantly off-centre vessel.
    height = -local[:, 2]
    near = (
        (height >= -0.002)
        & (height <= 0.035)
        & (center < pan.spec["base_radius_m"])
        & (rotation[2, 2] > 0.97)
    )
    delta = pan.xyz[None, :, :2] - local[:, None, :2]
    footprint = np.exp(-np.sum(delta**2, axis=-1) / (0.072**2)) * pan.inner
    return (
        efficiency
        * near[:, None]
        * footprint
        / np.maximum(footprint.sum(axis=1, keepdims=True), 1.0e-12)
    )


def supply(angles, weights, watts, limit):
    readings = np.asarray(angles, float)
    limits = np.asarray(limit, float)
    if (
        readings.shape != limits.shape
        or not np.isfinite(readings).all()
        or not np.all(limits > 0)
    ):
        raise ValueError("Invalid induction dial samples")
    zones = readings / limits
    detected = sum(w.sum(axis=1) for w in weights) > 0
    level = np.where(detected & (zones > 0.04), np.minimum(zones, 1.0), 0.0)
    return {"level": level, "power_W": level * watts, "detected": detected}
