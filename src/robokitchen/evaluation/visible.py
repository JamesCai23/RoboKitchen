"""Independent check of deformed display meshes at the saved movie times.

Inspect only the handoff/plate or skillet batch visible in each shot.
Surface crossings do not guarantee measurable vertex embedding. Nested solids
without surface intersection and geometry between frames remain out of scope.
"""

import csv
import json
from itertools import combinations

import fcl
import numpy as np

from robokitchen.backends.isaacsim.geometry import Piece, spatula, tool_pose
from robokitchen.solvers.contact.batch import PAN, PLATE, RESERVE
from robokitchen.tasks.skillet_mix import DT, N
from robokitchen.tasks.skillet_mix.shots import SHOTS, edit

from .geometry.embedding import embedded, solid
from .geometry.shapes import tree


def crossings(meshes, *, fast=True):
    bounds = {key: (v.min(0), v.max(0)) for key, (v, _) in meshes.items()}
    trees = {}
    solids = {}
    for a, b in combinations(meshes, 2):
        lo, hi = bounds[a]
        low, high = bounds[b]
        if np.any((hi < low) | (high < lo)):
            continue
        for k in (a, b):
            if k not in trees:
                trees[k] = fcl.CollisionObject(tree(*meshes[k]))
        if not fcl.collide(
            trees[a], trees[b], fcl.CollisionRequest(), fcl.CollisionResult()
        ):
            continue
        for k in (a, b):
            if k not in solids:
                solids[k] = solid(*meshes[k])
        ab = embedded(solids[a], solids[b], fast=fast)
        ba = embedded(solids[b], solids[a], fast=fast)
        yield dict(
            a=a,
            b=b,
            vertices=ab.tested + ba.tested,
            depth_mm=max(ba.depth_m, ab.depth_m) * 1000,
        )


def check_movie(folder):
    with np.load(folder / "static.npz") as f:
        props = dict(f)
    with np.load(folder / "movie.npz") as f:
        if "offset_m" not in f:
            raise ValueError("Expected a recording with local tissue displacement")
        data = {
            k: f[k]
            for k in (
                "pos",
                "rot",
                "tip",
                "where",
                "tool",
                "scale",
                "offset_m",
                "fields",
                "attached",
                "coat",
            )
        }
    pieces = [Piece(i, props, closed=True) for i in range(N)]
    vertices, faces, _ = spatula()
    schedule = edit()
    if any(len(v) != len(schedule) for v in data.values()):
        raise ValueError("Inconsistent edit lengths")
    found = []
    with (folder / "visible.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=["frame", "time_s", "a", "b", "vertices", "depth_mm"]
        )
        writer.writeheader()
        for j, (s, k) in enumerate(schedule):
            frame = {key: a[j] for key, a in data.items()}
            mode = SHOTS[s][3]
            location = (
                RESERVE
                if mode == "reserve"
                else PLATE
                if mode in ("plate", "hero")
                else PAN
            )
            # Apply only rigid translations common to all objects in the shot.
            meshes = {}
            for i in np.flatnonzero(frame["where"] == location):
                piece = pieces[i]
                v, _, _ = piece.evaluate(frame)
                meshes[f"food_{i}"] = (v @ frame["rot"][i].T + frame["pos"][i], piece.t)
            if frame["tool"] and location == PAN:
                pos, rot = tool_pose(frame["tip"])
                meshes["turner"] = (vertices @ rot.T + pos, faces)
            for event in crossings(meshes):
                event.update(frame=j, time_s=round((k + 1) * DT, 6))
                writer.writerow(event)
                found.append(event)
            if j % 100 == 0:
                output.flush()
                print(f"Reviewed {j + 1}/{len(schedule)} frames", flush=True)
    result = {
        "frames": len(schedule),
        "scope": "displayed food pairs and turner, no pan or bowl",
    }
    for name in ("food", "turner"):
        group = [r for r in found if (r["b"] == "turner") == (name == "turner")]
        result[name] = dict(
            surface_pairs=len(group),
            frames=len({r["frame"] for r in group}),
            unresolved=sum(r["depth_mm"] == 0 for r in group),
            frames_over_1mm=len({r["frame"] for r in group if r["depth_mm"] > 1}),
            peak=max(group, key=lambda r: r["depth_mm"], default=None),
        )
    (folder / "visible.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result
