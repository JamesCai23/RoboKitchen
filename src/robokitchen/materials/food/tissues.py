"""Assemble equal-volume tissue cells from relative, uncalibrated contrasts.

The caller supplies immutable input data. Only initialization uses the labels.
Once assembled, local thermal and reaction states can evolve independently.
"""

from collections.abc import Mapping
from numbers import Real

import numpy as np

COEFFICIENTS = ("solid_cp", "k", "pore_rate", "contact", "soft", "brown", "char")
FACTORS = ("density", "dry", *COEFFICIENTS)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"Expected a finite scalar for {name}")
    return float(value)


def assemble(kind, label, mass_kg, bulk, recipe):
    """Return (kg per cell, per-cell properties) in the original voxel order.

    Set recipe["enabled"] = False on a copy to use the same labels and mass
    with uniform properties. No geometry correction is applied to face_area.
    """
    mass = _number(mass_kg, "mass_kg")
    labels = np.asarray(label)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Expected a nonempty 1D array of tissue names")
    if mass / labels.size <= 0:
        raise ValueError("Each cell must have positive mass")
    if labels.dtype.kind != "U" and not (
        labels.dtype.kind == "O" and all(isinstance(x, str) for x in labels)
    ):
        raise ValueError("Tissue labels must be strings")
    if not isinstance(recipe, Mapping) or type(recipe.get("enabled")) is not bool:
        raise ValueError("Expected a boolean enabled flag in tissues.json")
    rows = recipe.get(kind)
    if kind not in recipe or not isinstance(rows, Mapping):
        raise ValueError(f"No tissue recipe for {kind!r}")
    if not isinstance(bulk, Mapping) or not {"water", *COEFFICIENTS} <= bulk.keys():
        raise ValueError(f"Incomplete bulk properties for {kind!r}")
    base = {key: _number(v, key) for key, v in bulk.items()}
    if min(base.values()) < 0 or base["water"] >= 1 or base["solid_cp"] == 0:
        raise ValueError("Expected nonnegative properties, water < 1 and solid_cp > 0")

    names, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    missing = set(names) - rows.keys()
    if missing:
        raise ValueError(f"Unknown {kind} tissue labels: {sorted(missing)}")

    # Work with a few distinct tissues first. Use their voxel counts for the
    # volume measure. Reordering the mesh cannot change normalization.
    factors = {}
    for name in names:
        if not isinstance(rows[name], Mapping) or set(rows[name]) != set(FACTORS):
            raise ValueError(f"Incomplete or unknown factors for {kind}/{name}")
    for key in FACTORS:
        values = np.array([_number(rows[n][key], f"{kind}/{n}/{key}") for n in names])
        if np.any(values <= 0):
            raise ValueError(f"Relative {key} must be positive")
        factors[key] = values

    if not recipe["enabled"] or len(names) == 1:
        return np.full(labels.size, mass / labels.size), {
            k: np.full(labels.size, v) for k, v in base.items()
        }

    def relative(key, weights):
        a = factors[key]
        return a / np.average(a, weights=weights)

    cell_mass = (mass / labels.size) * relative("density", counts)
    tissue_mass = counts * cell_mass
    wet = base["water"]
    # For the three high-moisture ingredients this preserves ratios of
    # dry-matter fractions. Taper the contrast in low-water controls.
    water = wet - min(wet, 1 - wet) * (relative("dry", tissue_mass) - 1.0)
    if not np.all((water >= 0) & (water < 1)):
        raise ValueError("Dry-matter contrast is incompatible with the water fraction")
    dry_mass = tissue_mass * (1 - water)
    params = {key: np.full(len(names), v) for key, v in base.items()}
    params["water"] = water
    for key in COEFFICIENTS:
        # Preserve initial sensible heat capacity. Other coefficients preserve
        # their nominal volume means, not an effective interface conductance.
        weights = dry_mass if key == "solid_cp" else counts
        params[key] *= relative(key, weights)
    if not np.all(np.isfinite(cell_mass) & (cell_mass > 0)) or not all(
        np.all(np.isfinite(x) & (x >= 0)) for x in params.values()
    ):
        raise ValueError("Invalid tissue properties after normalization")
    return cell_mass[index], {key: value[index] for key, value in params.items()}
