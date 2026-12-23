"""Measure a sustained safe state, independent of controller setpoints."""

import json
import math


class Evaluator:
    def __init__(self, spec):
        self.spec = spec

    def evaluate(self, folder):
        rows = json.loads((folder / "states.json").read_text())
        if [r["step"] for r in rows] != list(
            range(1 + self.spec["robot_api_call_limit"])
        ):
            raise ValueError("Missing or reordered cleanup observations")
        start = rows[0]
        e = self.spec["evaluation"]
        for i, r in enumerate(rows):
            if (
                not all(
                    math.isfinite(r["degrees"][name]) for name in ("fridge", "freezer")
                )
                or r["drain"] > 1
            ):
                raise ValueError("Invalid appliance pose")
            if i and any(
                r[k] < rows[i - 1][k]
                for k in ("drained_ml", "supplied_ml", "overflow_ml", "missed_ml")
            ):
                raise ValueError("Water counters moved backwards")
            values = [
                *r["burners_W"],
                r["drain"],
                r["flow_ml_s"],
                r["volume_ml"],
                r["drained_ml"],
                r["supplied_ml"],
                r["airborne_ml"],
                r["overflow_ml"],
                r["missed_ml"],
            ]
            if len(r["burners_W"]) != 4 or any(
                not math.isfinite(x) or x < 0 for x in values
            ):
                raise ValueError("Invalid appliance measurement")
            if (
                abs(
                    r["supplied_ml"]
                    - sum(
                        r[k]
                        for k in (
                            "volume_ml",
                            "drained_ml",
                            "airborne_ml",
                            "overflow_ml",
                            "missed_ml",
                        )
                    )
                )
                > 0.05
            ):
                raise ValueError("Unbalanced water ledger")
        if not (
            min(start["degrees"][k] for k in ("fridge", "freezer")) > 60
            and start["flow_ml_s"] > 20
            and start["volume_ml"] > 50
            and start["drain"] == 0
            and min(start["burners_W"][::2]) > 500
        ):
            raise ValueError("Kitchen was not initialized for cleanup")
        hold = rows[-e["hold_steps"] :]
        checks = dict(
            burners_off=all(max(r["burners_W"]) <= e["max_power_W"] for r in hold),
            tap_off=all(r["flow_ml_s"] <= e["max_flow_ml_s"] for r in hold),
            doors_closed=all(
                0 <= r["degrees"][k] <= e["max_door_deg"]
                for r in hold
                for k in ("fridge", "freezer")
            ),
            drained=all(
                r["drain"] >= 0.99
                and r["volume_ml"] <= e["max_volume_ml"]
                and r["drained_ml"] >= r["supplied_ml"] * e["min_drain_fraction"]
                for r in hold
            ),
            no_spills=all(r["missed_ml"] + r["overflow_ml"] < 0.01 for r in rows),
        )
        return dict(
            success=all(checks.values()),
            checks=checks,
            remaining_ml=rows[-1]["volume_ml"],
            drained_ml=rows[-1]["drained_ml"],
        )
