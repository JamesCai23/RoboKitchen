"""Pilot protocol for the private evaluator. Inputs come from simulator telemetry."""
import math
from statistics import mean

if __package__:
    from .registry import PROTOCOL, IDS, check, config
else:
    from registry import PROTOCOL, IDS, check, config


def settings(task, mode):
    """Use the same deadlines for a matched live/paused pair."""
    check(task in IDS and mode in PROTOCOL["modes"], "unknown task or clock mode")
    return dict(review_s=PROTOCOL["review_s"],
                simulation_budget_s=PROTOCOL["simulation_budget_s"],
                wall_budget_s=PROTOCOL["wall_budget_s"],
                advance_during_deliberation=PROTOCOL["modes"][mode]["advance_during_deliberation"])


def time_report(task, mode, *, simulation_s, wall_s, inference_s):
    """Control wall time includes deliberation, execution and the final hold."""
    for n in (simulation_s, wall_s, inference_s):
        check(type(n) in (int, float) and math.isfinite(n) and n >= 0, "invalid clock measurement")
    check(0 < wall_s and inference_s <= wall_s, "inconsistent elapsed time")
    limits = settings(task, mode)
    ratio = simulation_s / wall_s
    low, high = PROTOCOL["live_rtf"]
    return dict(rtf=ratio, rtf_in_band=low <= ratio <= high if mode == "live" else None,
                simulation_budget_s=limits["simulation_budget_s"], wall_budget_s=limits["wall_budget_s"],
                simulation_over=simulation_s > limits["simulation_budget_s"],
                wall_over=wall_s > limits["wall_budget_s"])


def progress(task, witnesses):
    """One bool per physical milestone as of the cutoff. Never accept a phase counter."""
    keys = config(task)["progress_milestones"]
    check(set(witnesses) == set(keys) and all(type(v) is bool for v in witnesses.values()),
          f"{task} incomplete, unknown or non-Boolean milestones")
    return sum(witnesses.values()) / len(keys)


def outcome(task, *, success, witnesses, timeout=False):
    """Independent physical verdict and diagnostics for a valid attempt only."""
    check(type(success) is bool and type(timeout) is bool, "unscored or malformed attempt")
    return {"task": task, "reward": int(success and not timeout),
            "progress": progress(task, witnesses), "timeout": timeout}


def summary(rows, *, seeds, tasks=IDS):
    """For one model and condition, prevent duplicate or incomplete panels from being pooled."""
    tasks, seeds = tuple(tasks), tuple(seeds)
    check(tasks and seeds and len(set(tasks)) == len(tasks) and set(tasks) <= set(IDS)
          and len(set(seeds)) == len(seeds), "invalid task or seed panel")
    records = {}
    for row in rows:
        key = (row["task"], row["seed"])
        check(key not in records, f"duplicate {key}")
        check(type(row["reward"]) is int and row["reward"] in (0, 1)
              and type(row["progress"]) in (int, float) and 0 <= row["progress"] <= 1,
              f"invalid or unmeasured attempt {key}")
        records[key] = row
    check(set(records) == {(k, s) for k in tasks for s in seeds},
          "panel mismatch, supply an explicit matched subset or recover missing records")

    def aggregate(group, field):
        scores = {k: mean(records[k, s][field] for s in seeds) for k in group}
        return mean(mean(v for k, v in scores.items() if k[:2] == room)
                    for room in sorted({k[:2] for k in scores}))

    results = {}
    for label, group in (("overall", tasks), ("cooking", [k for k in tasks if "C" in k]),
                         ("operations", [k for k in tasks if "C" not in k])):
        if group:
            results[label] = dict(tasks=len(group), attempts=len(group) * len(seeds),
                                  success_pct=100 * aggregate(group, "reward"),
                                  progress_pct=100 * aggregate(group, "progress"))
    return results
