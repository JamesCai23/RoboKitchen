"""Only load a physics SDK when its backend is requested."""

from typing import Protocol

import numpy as np

from robokitchen.solvers.contact.batch import BatchSpec


class Motion(Protocol):
    name: str
    spec: BatchSpec
    r: np.ndarray
    h: np.ndarray
    mass: np.ndarray
    last_tip: np.ndarray | None
    tip: np.ndarray
    blade_force: float
    pos: np.ndarray
    Q: np.ndarray
    where: np.ndarray
    press: np.ndarray
    touch: np.ndarray
    pairs: np.ndarray

    def release(
        self, ids: np.ndarray, destination: int, *, extra_height: float = 0.0
    ) -> None: ...
    def step(self, tip: np.ndarray | None) -> None: ...
    def resize(
        self, scale: np.ndarray, mass: np.ndarray, friction: np.ndarray
    ) -> None: ...
    def close(self) -> None: ...


def create(name, spec, *, stage=None, geometry=None) -> Motion:
    if name == "mujoco":
        from .mujoco.batch import Dynamics

        return Dynamics(spec)
    if name == "isaacsim":
        if stage is None or geometry is None:
            raise ValueError("Isaac Sim needs a stage and collision geometry")
        from .isaacsim.batch import PhysX

        return PhysX(spec, stage, geometry)
    raise ValueError(f"Unknown physics backend {name!r}")
