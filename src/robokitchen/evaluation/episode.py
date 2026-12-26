def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_backend(row):
    require(row["backend"] == "isaacsim", "Unsupported backend")
    require(row["feedback_ticks"] == row["ticks"], "Missing PhysX feedback")
    require(
        row["friction_rounding_error"] <= 1e-6
        and row["mass_readback_error_kg"] < 1e-7
        and row["friction_readback_error"] < 1e-5,
        "Invalid PhysX material readback",
    )
    require(
        row["held_pan_force_max_component_N"] <= 1e-5,
        "Transferred food still touches the skillet",
    )


def check_full(r, *, require_recipe=True):
    """Numerical integrity, independent of recipe outcome."""
    from robokitchen.demos.skillet_mix import CFG, DT, N

    require(
        r["ticks"] == round(CFG["duration_s"] / DT)
        and r["duration_s"] == CFG["duration_s"],
        "Incomplete episode",
    )
    if require_recipe:
        require(r["events"] == [a[1] for a in CFG["actions"]], "Transfer sequence")
        require(r["escaped"] == 0 and r["served"] == N, "Missing bodies")
        require(
            0 < r["contact_pieces"] <= N
            and r["peak_force_N"] > 0
            and 0 < r["max_strain"] <= 0.24,
            "No valid tool response",
        )
        require(
            r["audio_rms"] > 0 and r["plated_oil_g"] > 0 and r["last"]["vent_g"] > 0,
            "Missing audio, oil or steam",
        )
    for k, tolerance in dict(
        energy_error_J=1e-4,
        inventory_error_g=1e-6,
        total_energy_error_J=1e-4,
        total_water_error_g=1e-5,
        smoke_error_mg=1e-4,
    ).items():
        require(0 <= r["ledger"][k] < tolerance, f"Ledger {k} outside tolerance")
    validate_backend(r)


def verify_portions(folder, stats):
    """Recompute the outcome from per-piece records including the failed cases."""
    import csv

    import numpy as np

    from robokitchen.demos.skillet_mix import NZ, N
    from robokitchen.demos.skillet_mix.evaluator import assess

    with (folder / "pieces.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(
        [int(x["id"]) for x in rows] == list(range(N)), "Missing or duplicate portion"
    )
    require(
        [x["kind"] for x in rows] == ["zucchini"] * NZ + ["mushroom"] * (N - NZ),
        "Ingredient order",
    )

    def values(key):
        a = np.array([float(x[key]) for x in rows])
        require(np.isfinite(a).all(), f"Invalid {key}")
        return a

    served = values("served")
    require(
        np.isin(served, [0.0, 1.0]).all() and served.sum() == stats["served"],
        "Delivery ledger",
    )
    coating = np.stack(
        [values(k) for k in ("solute_mg", "aroma_mg", "solids_mg")], axis=1
    )
    require((coating >= 0.0).all(), "Negative seasoning")
    score = values("score")
    require(((score >= 0.0) & (score <= 4.0)).all(), "Invalid score")
    outcome = assess(score, coating, served == 1, stats["escaped"])
    require(stats["outcome"] == outcome, "Inconsistent outcome")
    return outcome
