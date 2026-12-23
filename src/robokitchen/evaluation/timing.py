"""Score control deadlines independently of task semantics."""

import math
import numpy as np


def assess(trace, spec):
    rows = trace["samples"]
    n, hz = spec["robot_api_call_limit"], spec["control_hz"]
    if trace["hz"] != hz or [x["tick"] for x in rows] != list(range(n)):
        raise ValueError("Incomplete clock trace")
    live = trace["mode"] == "realtime"
    ms = trace["latency_ms"]
    if (
        trace["mode"] not in ("offline", "latency", "realtime")
        or type(ms) is not int
        or ms < 0
        or (ms and trace["mode"] != "latency")
    ):
        raise ValueError("Invalid delay schedule")
    delay = math.ceil(ms * hz / 1000)
    age, ticks, lag, cost, inference = [], [], [], [], []
    prev = 0.0
    last = -1
    for i, row in enumerate(rows):
        sample, dispatch, finish, end = (
            row[k] for k in ("sample_s", "dispatch_s", "finish_s", "wall_s")
        )
        if not prev <= sample <= dispatch <= finish <= end or not math.isfinite(end):
            raise ValueError("Nonmonotonic control clock")
        index = row["applied"]
        if not live and index != (i - delay if i >= delay else None):
            raise ValueError("Replayed action or wrong simulated delay")
        if index is not None:
            if type(index) is not int or not last < index <= i - int(live):
                raise ValueError("Replayed or future action")
            src = rows[index]
            if not src["sample_s"] <= src["infer_s"] <= src["ready_s"] <= dispatch:
                raise ValueError("Action dispatched before policy returned")
            age.append(dispatch - src["sample_s"])
            inference.append(src["ready_s"] - src["infer_s"])
            ticks.append(i - index)
            last = index
        lag.append(max(0.0, end - (i + 1) / hz))
        paced = row.get("paced_s", 0.0)
        if not 0 <= paced <= finish - dispatch or (paced and not live):
            raise ValueError("Invalid pacing interval")
        cost.append(finish - prev - paced)
        prev = end
    if not prev:
        raise ValueError("Missing wall time")
    rtf = n / hz / prev
    p95 = lambda values: (
        round(float(np.percentile(values, 95)) * 1000, 3) if values else None
    )
    return dict(
        mode=trace["mode"],
        latency_ms=trace["latency_ms"],
        wall_s=round(prev, 4),
        rtf=round(rtf, 5),
        over_budget=sum(t > 1 / hz for t in cost),
        work_p95_ms=p95(cost),
        inference_p95_ms=p95(inference),
        observation_to_dispatch_p95_ms=p95(age),
        simulated_delay_ticks_max=max(ticks, default=None),
        no_action=n - len(age),
        dropped_observations=trace["dropped_observations"],
        superseded=sum(len(r["discarded"]) for r in rows),
        peak_lag_ms=round(max(lag) * 1000, 3) if live else None,
        mean_lag_ms=round(sum(lag) * 1000 / n, 3) if live else None,
        clock_valid=(0.98 <= rtf <= 1.02 and max(lag) < 0.5 and sum(lag) / n < 0.25)
        if live
        else None,
    )
