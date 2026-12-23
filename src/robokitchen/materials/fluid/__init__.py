"""SI thin-film properties and per-dose mass fractions."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Fluid:
    cp: float
    density: float
    conductivity: float
    diffusivity: float
    mobility: float

    def __post_init__(self):
        if not all(
            isfinite(v) and v > 0
            for v in (
                self.cp,
                self.density,
                self.conductivity,
                self.diffusivity,
                self.mobility,
            )
        ):
            raise ValueError("Expected finite positive fluid coefficients")


OIL = Fluid(1980.0, 910.0, 0.16, 4e-6, 0.028)
WATER = Fluid(4180.0, 1000.0, 0.6, 2.1e-5, 0.028)

# Water, oil, soluble solids, aromatic solids, insoluble particles. All portions sum to unity.
INGREDIENTS = {
    "oil": (0, 1, 0, 0, 0),
    "butter": (0.18, 0.81, 0.01, 0, 0),
    "broth": (0.976, 0, 0.024, 0, 0),
    "water": (1, 0, 0, 0, 0),
    "salt": (0, 0, 1, 0, 0),
    "onion": (0.88, 0, 0, 0.025, 0.095),
    "garlic": (0.60, 0, 0, 0.13, 0.27),
    "herbs": (0, 0, 0, 0.24, 0.76),
    "pepper": (0, 0, 0, 0.3, 0.7),
    "parsley": (0, 0, 0, 0, 1),
}
