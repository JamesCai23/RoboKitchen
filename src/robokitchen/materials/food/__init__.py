"""SI food properties, regional contrasts and constitutive coefficients."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

import numpy as np

from robokitchen.data import asset_path

from .tissues import assemble


def _read(name):
    return json.loads((asset_path("materials/food") / (name + ".json")).read_text())


THERMAL = _read("properties")
TISSUES = _read("tissues")
MECHANICS = _read("mechanics")
PARTS = _read("partitions")
CUTTING = _read("cutting")
PROFILES = _read("profiles")


@dataclass(frozen=True, slots=True)
class Food:
    """Shared inputs. Per-body state and damage belong to solver instances."""

    kind: str
    bulk: Mapping
    thermal: Mapping
    mechanical: Mapping
    profile: Mapping | None
    fracture_J_m2: float
    minimum_kg: float

    def bind(self, labels, kg):
        if not self.thermal:
            raise ValueError(f"No regional model for {self.kind}")
        masses, params = assemble(
            self.kind, labels, kg, self.bulk, {"enabled": True, self.kind: self.thermal}
        )
        names, inv = np.unique(labels, return_inverse=True)

        def channel(key):
            return np.array([self.mechanical[n][key] for n in names])[inv]

        return masses, params, {k: channel(k) for k in self.mechanical[names[0]]}


def _freeze(row):
    return MappingProxyType(
        {key: tuple(v) if isinstance(v, list) else v for key, v in row.items()}
    )


@lru_cache(None)
def food(kind: str) -> Food:
    if kind not in THERMAL:
        raise ValueError(f"Unknown food {kind!r}")
    thermal, mechanical = {}, {}
    for group, options in PARTS.get(kind, {}).get("regions", {}).items():
        base = options["base"]
        thermal[group] = _freeze(
            {k: v * options.get(k, 1.0) for k, v in TISSUES[kind][base].items()}
        )
        row = MECHANICS[kind][base]
        law = dict(row, E_MPa=row["E_MPa"] * options.get("E_scale", 1.0))
        if (
            not np.isfinite(list(law.values())).all()
            or min(law["E_MPa"], law["tau_s"]) <= 0
            or not -1 < law["nu"] < 0.5
        ):
            raise ValueError(f"Invalid mechanics for {kind}/{group}")
        mechanical[group] = _freeze(law)
    cut = CUTTING[kind]
    return Food(
        kind,
        _freeze(THERMAL[kind]),
        _freeze(thermal),
        _freeze(mechanical),
        _freeze(PROFILES[kind]) if kind in PROFILES else None,
        cut["fracture_J_m2"],
        cut["min_piece_g"] * 0.001,
    )


def bind(kind, labels, kg):
    return food(kind).bind(labels, kg)
