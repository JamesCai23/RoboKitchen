import subprocess
import sys

import numpy as np
import pytest
from robokitchen.backends import create
from robokitchen.behaviors.interaction.transfer import transfer
from robokitchen.solvers.contact.batch import OUTSIDE, PAN, RESERVE, BatchSpec


def test_import_boundary():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import robokitchen.core, robokitchen.backends, sys; assert not {'omni', 'pxr', 'mujoco', 'isaacsim'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_release_with_non_recipe_counts():
    r = np.array([0.022, 0.016])
    spec = BatchSpec(
        r,
        np.array([0.01, 0.029]),
        np.array([0.01, 0.01]),
        np.array([True, False]),
        (),
        0.05,
        300,
        43,
        None,
    )
    with pytest.raises(ValueError):
        create("unknown", spec)
    with pytest.raises(ValueError):
        create("isaacsim", spec)
    from robokitchen.solvers.contact.batch import Batch

    class Recorded(Batch):
        def place(self, ids, poses):
            self.pos[ids] = poses[:, :3]

    b = Recorded(spec)
    transfer(b, "load")
    assert b.where.tolist() == [PAN, OUTSIDE]
    transfer(b, "reserve")
    assert b.where.tolist() == [RESERVE, OUTSIDE]
    transfer(b, "mushrooms")
    transfer(b, "return")
    assert b.where.tolist() == [PAN, PAN]
    assert b.pos[0, 2] > b.pos[1, 2]


def test_holding_clearance():
    from robokitchen.materials.metal import spec
    from robokitchen.tasks.skillet_mix.dynamics import batch_spec

    original = batch_spec(43, "mujoco")
    native = batch_spec(43, "isaacsim")
    np.testing.assert_array_equal(original.bowl, [0.34, 0, 0])
    np.testing.assert_array_equal(native.mass, original.mass)
    blade_radius = max(np.linalg.norm(x, axis=1).max() for x in native.hulls) + 0.112
    assert (
        native.bowl_x_m - 0.148
        > max(blade_radius, spec("skillet")["grip_end_m"][0]) + 0.024
    )


def test_contact_guard():
    from robokitchen.evaluation.episode import validate_backend

    sample = dict(
        backend="isaacsim",
        feedback_ticks=280,
        ticks=280,
        mass_readback_error_kg=0.0,
        friction_rounding_error=0.0,
        friction_readback_error=0.0,
        held_pan_force_max_component_N=0.0,
    )
    validate_backend(sample)
    for key, value in [
        ("feedback_ticks", 279),
        ("friction_readback_error", 0.4),
        ("held_pan_force_max_component_N", 0.1),
    ]:
        with pytest.raises(ValueError):
            validate_backend({**sample, key: value})
