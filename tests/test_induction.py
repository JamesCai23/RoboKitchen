from types import SimpleNamespace

import numpy as np

from robokitchen.behaviors.appliances.induction import coupling, supply


def test_induction_needs_detected_pan():
    pan = SimpleNamespace(
        spec={"base_radius_m": 0.1},
        inner=np.array([True, False]),
        xyz=np.array([[0.0, 0.0, 0.0], [0.14, 0.0, 0.09]]),
    )
    for position, expected in [
        ([0.0, 0.0, 0.02], 0.84),
        ([0.0, 0.0, 0.07], 0.0),
        ([0.2, 0.0, 0.02], 0.0),
    ]:
        weights = coupling(pan, np.zeros((1, 3)), (np.array(position), np.eye(3)), 0.84)
        assert weights[0, 0] == expected and weights[0, 1] == 0
        assert supply([0], [weights], 2000, [120])["power_W"][0] == 0
        assert supply([60], [weights], 2000, [120])["power_W"][0] == (
            1000 if expected else 0
        )
