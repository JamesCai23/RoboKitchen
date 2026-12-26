"""The original board sample must end up in two supported pieces."""

from itertools import pairwise

import numpy as np


def measure(env):
    origin, axes = env.read("board")
    splits = [e for e in env.food.events if e["source"] == "prep_slice"]
    names = splits[0]["children"] if splits else []
    poses = []
    for name in names:
        if (
            name in env.food.pending
            or name not in env.food.pieces
            or tuple(sorted((name, "board"))) not in env.hits
        ):
            continue
        x = axes.T @ (env.read(name)[0] - origin)
        if abs(x[0]) < 0.245 and abs(x[1]) < 0.196 and 0.031 < x[2] < 0.056:
            poses.append(x.tolist())
    knife, rot = env.read("knife")
    edge = knife + np.array([[0, 0.06, -0.04], [0, 0.287, -0.04]]) @ rot.T
    lifted = np.min((edge - origin) @ axes[:, 2]) > 0.045
    return {
        "on_board": poses,
        "knife_clear": bool(lifted)
        and not any(
            "knife" in pair and any(n in pair for n in names) for pair in env.hits
        ),
        "food": env.food.report(),
    }


def score(spec, rows):
    n = spec["hold_ticks"]
    if len(rows) <= n or rows[0]["food"]["splits"]:
        raise ValueError("Invalid initial state or incomplete goal window")
    end = rows[-n:]
    ok = all(len(row["on_board"]) == 2 and row["knife_clear"] for row in end)
    stable = ok and all(
        np.max(np.linalg.norm(np.array(a["on_board"]) - b["on_board"], axis=1)) < 0.005
        for a, b in pairwise(end)
    )
    if "min_fraction" in spec:
        first = rows[0]["food"]["pieces"]

        def valid(row):
            data = row["food"]
            if len(data["splits"]) != 1:
                return False
            e = data["splits"][0]
            pieces = data["pieces"]
            if e["source"] != "prep_slice" or len(set(e["children"])) != 2:
                return False
            others = set(first) - {"prep_slice"}
            if set(pieces) != others.union(e["children"]):
                return False
            ratios = [
                pieces[n]["grams"] / first["prep_slice"]["grams"] for n in e["children"]
            ]
            return (
                e["inventory_error"] < 1e-8
                and min(ratios) >= spec["min_fraction"]
                and abs(sum(ratios) - 1) < 0.001
                and e["work_J"] > 0
                and all(pieces[n]["support_N"] > 0 for n in others)
            )

        stable = stable and all(valid(row) for row in end)
    return {
        "success": bool(stable),
        "pieces_on_board": len(end[-1]["on_board"]),
        "fractures": len(end[-1]["food"]["splits"]),
    }
