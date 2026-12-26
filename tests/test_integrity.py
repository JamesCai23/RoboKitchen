import csv

import numpy as np
import pytest

from robokitchen.evaluation.episode import verify_portions
from robokitchen.demos.skillet_mix import N, NZ
from robokitchen.demos.skillet_mix.evaluator import assess


def test_reject_manipulated_metrics(tmp_path):
    rows = [[i, "zucchini" if i < NZ else "mushroom", 1, 2, 1, 1, 1] for i in range(N)]
    stats = dict(
        served=N,
        escaped=0,
        outcome=assess(np.full(N, 2.0), np.ones((N, 3)), np.ones(N, dtype=bool), 0),
    )

    def write():
        with (tmp_path / "pieces.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["id", "kind", "served", "score", "solute_mg", "aroma_mg", "solids_mg"]
            )
            w.writerows(rows)

    write()
    assert verify_portions(tmp_path, stats)["success"]
    rows[-1][-1] = 0
    write()
    with pytest.raises(ValueError, match="outcome"):
        verify_portions(tmp_path, stats)
    rows[0][0] = 1
    write()
    with pytest.raises(ValueError, match="duplicate"):
        verify_portions(tmp_path, stats)
