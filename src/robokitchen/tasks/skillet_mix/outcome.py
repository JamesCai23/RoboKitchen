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
