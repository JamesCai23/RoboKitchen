"""Task geometry, actuator targets and physics binding."""

import numpy as np

from robokitchen.backends import create
from robokitchen.materials.metal import spec as cookware
from robokitchen.solvers.contact.batch import (
    BOWL,
    OUTSIDE,
    PAN,
    PLATE,
    RESERVE,
    BatchSpec,
    blade,
)

from . import CFG, DT, NZ, N
from .turner import hulls

__all__ = [
    "PAN",
    "PLATE",
    "OUTSIDE",
    "RESERVE",
    "BOWL",
    "blade",
    "Dynamics",
    "sweep",
    "HALF",
]
HZ = CFG["physics_hz"]
HALF = np.arange(N) < NZ


def geometry(seed):
    rng = np.random.default_rng(seed)
    r = np.where(HALF, 0.022, 0.0155) * rng.uniform(0.91, 1.09, N)
    h = np.where(HALF, 0.010, 0.029) * rng.uniform(0.92, 1.08, N)
    mass = np.where(
        HALF,
        0.5 * np.pi * r * r * h * 915,
        4 * np.pi / 3 * r * r * h * 0.345 * 630 + 0.0013,
    )
    return r, h, mass


def sweep(t, angle, *, inward=False):
    """Smooth 1.8 s scoop. Rotation as the edge lifts frees the load."""
    u = np.clip(t / 1.8, 0, 1)
    a = np.clip((u - 0.23) / 0.53, 0, 1)
    a = a * a * (3 - 2 * a)
    z = 0.00022 + 0.079 * (max(0, 1 - u / 0.2) ** 1.35 + max(0, (u - 0.68) / 0.29) ** 2)
    return blade(
        angle + 0.72 * (a - 0.5),
        CFG["rim_start_m"] * (1 - a) - 0.040 * a if inward else 0.091 - 0.183 * a,
        z,
        0.88 - 0.79 * np.sin(np.pi * a) + 0.24 * a**3,
        0.0 if inward else 0.017 * np.sin(angle * 3),
    )


def batch_spec(seed, backend):
    # The native skillet has a long +X handle. The old MuJoCo fixture
    # is a handleless disk. Preserve its measured replay as a control.
    clouds = tuple(hulls())
    bowl_x = BOWL[0]
    if backend == "isaacsim":
        reach = max(float(np.linalg.norm(c, axis=1).max()) for c in clouds)
        handle = np.linalg.norm(cookware("skillet")["grip_end_m"])
        # Maximum commanded tip radius + tool length, rim radius and clearance.
        bowl_x = np.ceil((max(handle, 0.112 + reach) + 0.148 + 0.025) * 100) / 100
    return BatchSpec(
        *geometry(seed),
        HALF,
        clouds,
        DT,
        HZ,
        seed,
        CFG.get("turner_acceleration_m_s2"),
        float(bowl_x),
    )


def Dynamics(seed, *, backend="mujoco", stage=None, contact_layer_m=0.0):
    spec = batch_spec(seed, backend)
    geometry_factory = None
    if contact_layer_m and backend != "isaacsim":
        raise ValueError("Contact layers require the native skillet")
    if backend == "isaacsim":
        from robokitchen.backends.isaacsim.native import (
            batch_stage,  # Kit scene adapter
        )

        geometry_factory = batch_stage
        if contact_layer_m:
            from robokitchen.backends.isaacsim.hulls import contact_layer

            def geometry_factory(stage, spec):
                return contact_layer(batch_stage(stage, spec), contact_layer_m)

    return create(backend, spec, stage=stage, geometry=geometry_factory)
