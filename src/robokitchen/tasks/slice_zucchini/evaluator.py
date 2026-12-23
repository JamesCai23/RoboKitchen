"""Validate material breakage, supported cutting and tool release."""

import json
import math


class Evaluator:
    def __init__(self, spec):
        self.spec = spec

    def evaluate(self, folder):
        data = json.loads((folder / "summary.json").read_text())
        rows, r = data["samples"], data["result"]
        e = self.spec["evaluation"]
        if len(rows) != self.spec["robot_api_call_limit"] or any(
            not math.isclose(row["t"], (i + 1) / self.spec["control_hz"], abs_tol=1e-6)
            or not all(math.isfinite(value) for value in row.values())
            for i, row in enumerate(rows)
        ):
            raise ValueError("Invalid cut trace")
        split = r["split"]
        checks = {
            "supported_contact": any(
                x["applied_N"] > 0 and x["support_N"] > 0 for x in rows
            ),
            "single_split": bool(
                split
                and 1 < split["tick"] <= len(rows)
                and r["entities"] == e["pieces"]
                and r["bonds_removed"] > 0
                and split["area_mm2"] >= e["min_area_mm2"]
                and rows[0]["bodies"] == 1
                and all(
                    x["bodies"] == (1 if i < split["tick"] else 2)
                    for i, x in enumerate(rows, 1)
                )
            ),
            "force_limit": all(
                0 <= x["limit_N"] <= e["max_load_N"]
                and 0 <= x["applied_N"] <= e["max_load_N"]
                for x in rows
            ),
            "released": all(
                x["limit_N"] == x["applied_N"] == 0 for x in rows[-e["release_steps"] :]
            ),
            "conserved": all(
                abs(x["water_residual_kg"]) <= e["max_water_error_kg"]
                and abs(x["energy_residual_J"]) <= e["max_energy_error_J"]
                for x in rows
            )
            and (
                not split
                or abs(split["inventory_jump"]) <= 1e-8
                and abs(split["volume_error_m3"]) <= 1e-9
            ),
        }
        return dict(
            success=all(checks.values()),
            checks=checks,
            fragments=rows[-1]["bodies"],
            split=split,
        )
