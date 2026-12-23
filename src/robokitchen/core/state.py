"""Immutable identity and per-step metadata. Arrays stay owned by the solvers."""

from dataclasses import dataclass
from typing import Mapping

from .events import Event


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    kind: str
    material: str | None = None
    parent: str | None = None


@dataclass(frozen=True, slots=True)
class State:
    tick: int
    elapsed_s: float
    observations: Mapping
    events: tuple[Event, ...]
