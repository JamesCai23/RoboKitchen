"""Reduced axial viscoelastic mode. Changes local thickness, not topology."""

import numpy as np


def compress(squeeze, force, soft, water0, wet, coat, mass, dt):
    strain = np.minimum(0.24, force * (0.045 + 0.22 * soft))
    squeeze += (strain - squeeze) * -np.expm1(
        -dt / np.where(strain > squeeze, 0.055, 0.32)
    )
    loss = np.maximum(0.0, water0 * (1 - wet) - coat)
    volume = np.maximum(0.36, 1.0 - loss / mass * (0.42 + 0.57 * soft))
    lateral = volume**0.25 * (1 + 0.16 * squeeze)
    return np.c_[lateral, lateral, volume**0.5 * (1 - squeeze)]
