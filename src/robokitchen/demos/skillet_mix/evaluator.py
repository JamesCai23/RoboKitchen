"""Readiness, seasoning and delivery evaluated separately from numerical integrity."""

from . import CFG, NZ


def assess(score, flavor, served, escaped):
    lo, hi = CFG["target"]["score_band"]
    ready = (score >= lo) & (score < hi)
    portions = {}
    for kind, m in zip(CFG["foods"], (slice(0, NZ), slice(NZ, None))):
        portions[kind] = {
            "ready": int(ready[m].sum()),
            "fraction": float(ready[m].mean()),
            "served": int(served[m].sum()),
            "seasoned": bool((flavor[m] > 0).all()),
            "under": int((score[m] < lo).sum()),
            "over": int((score[m] >= hi).sum()),
        }
    ok = all(
        p["fraction"] >= CFG["target"]["min_fraction_each"] and p["seasoned"]
        for p in portions.values()
    )
    return {
        "success": bool(served.all() and not escaped and ok),
        "ingredients": portions,
    }


class Evaluator:
    """Evaluate the actual per-piece record and final burner state."""

    def __init__(self, spec):
        self.spec = spec

    def evaluate(self, folder):
        import json
        from robokitchen.evaluation.episode import check_full, verify_portions

        stats = json.loads((folder / "summary.json").read_text())
        # A policy may complete the clock and still miss the recipe.
        check_full(stats, require_recipe=False)
        outcome = verify_portions(folder, stats)
        target = self.spec["evaluation"]
        portions = outcome["ingredients"]
        checks = {
            "served_all": all(
                v["served"] == size for v, size in zip(portions.values(), CFG["counts"])
            )
            and stats["escaped"] == 0,
            "seasoned": all(v["seasoned"] for v in portions.values()),
            "burner_off": 0 <= stats["last"]["burner_W"] <= target["max_power_W"],
            "turner_contact": stats["contact_pieces"] > 0 and stats["peak_force_N"] > 0,
            **{
                f"{name}_ready": v["fraction"] >= target["min_fraction_each"]
                for name, v in portions.items()
            },
        }
        return dict(success=all(checks.values()), checks=checks, ingredients=portions)
