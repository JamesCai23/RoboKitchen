"""Per-world factories. All mutable buffers belong to the caller's episode."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from robokitchen.materials.fluid import Fluid
from robokitchen.solvers.atmosphere.field import Volume as Room
from robokitchen.solvers.atmosphere.plume import Plume
from robokitchen.solvers.deformable.compression import compress
from robokitchen.solvers.liquid.liquids import Layer
from robokitchen.solvers.thermal.volume import Volume


def film(pan, material: Fluid) -> Layer:
    return Layer(
        pan,
        material.cp,
        material.density,
        material.conductivity,
        material.diffusivity,
        material.mobility,
    )


@dataclass(frozen=True)
class Solvers:
    air: Callable[[dict], Room] = Room
    plume: Callable[[], Plume] = Plume
    film: Callable[[object, Fluid], Layer] = film
    tissue: Callable[[np.ndarray, float, np.ndarray, dict], Volume] = Volume
    # Updates the strain buffer and returns local xyz scales for each body.
    compression: Callable[..., np.ndarray] = compress
