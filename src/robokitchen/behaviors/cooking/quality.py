"""Continuous quality estimates. No recipe clock, tool ID or setpoint is used."""

import numpy as np

from robokitchen.materials.food import PROFILES as PROFILES
from robokitchen.materials.food import food

STAGES = ("raw", "partial", "cooked", "overdone", "burnt")
CN = ("生", "半生", "熟", "过熟", "烧焦")


def ramp(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3 - 2 * a)


def quality(kind, core, outer, loss, brown, char):
    p = food(kind).profile
    if p is None:
        raise ValueError(f"No cooking profile for {kind}")
    center = ramp(core / p["soft_target"])
    developed = (
        0.55 * ramp(outer / 0.55)
        + 0.22 * ramp(brown / p["brown_reference"])
        + 0.23 * ramp(loss / p["loss_reference"])
    )
    # A browned, cold middle can at most reach the partial stage from the surface.
    partial = 1 - (1 - developed) * (1 - center)
    excess = ramp((core - p["soft_target"]) / (p["soft_excess"] - p["soft_target"]))
    dry = ramp((loss - p["loss_reference"]) / (p["loss_excess"] - p["loss_reference"]))
    over = 1 - (1 - dry) * (1 - excess)
    burnt = ramp(char / p["char_reference"])
    # Ordered conditional gates. Carbonization can occur even on an uncooked core.
    weights = np.stack(
        [
            (1 - center) * (1 - partial),
            (1 - center) * partial,
            center * (1 - over),
            center * over,
            np.zeros_like(center),
        ],
        axis=-1,
    )
    weights *= (1 - burnt)[..., None]
    weights[..., 4] = burnt
    return weights @ np.arange(5), weights, center
