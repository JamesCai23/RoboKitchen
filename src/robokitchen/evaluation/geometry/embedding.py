"""Optional sampled boundary distances on oriented, closed triangle meshes.

All geometry supplied in a shared world frame in metres. This is a sampled
lower bound, not the global minimum translation or a continuous check.
"""

from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class Sample:
    depth_m: float
    index: int | None
    tested: int


def solid(vertices, faces):
    m = trimesh.Trimesh(
        vertices=np.asarray(vertices),
        faces=np.asarray(faces),
        process=False,
        use_embree=False,
    )
    if not m.is_volume or not np.isfinite(m.vertices).all():
        raise ValueError("Requires a closed oriented positive volume")
    return m


def embedded(target, source, *, fast=False):
    """Sample vertices of source lying inside target's world AABB."""
    lo, hi = target.bounds
    pts = source.vertices.view(np.ndarray)
    idx = np.flatnonzero(((pts >= lo) & (pts <= hi)).all(axis=1))
    if fast and len(idx):
        import igl

        # libigl uses a negative sign inside a watertight outward-oriented
        # surface. Query the same vertices as the trimesh reference path.
        distance, _, _, _ = igl.signed_distance(
            pts[idx],
            np.asarray(target.vertices),
            np.asarray(target.faces, dtype=np.int64),
            igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
        )
        if not np.isfinite(distance).all():
            raise ValueError("Invalid distance sample")
        j = int(np.argmin(distance))
        if distance[j] < 0:
            return Sample(-float(distance[j]), int(idx[j]), len(idx))
        return Sample(0.0, None, len(idx))
    best = 0.0
    vertex = None
    for start in range(0, len(idx), 64):
        block = idx[start : start + 64]
        d = trimesh.proximity.signed_distance(target, pts[block])
        if not np.isfinite(d).all():
            raise ValueError("Invalid distance sample")
        j = int(np.argmax(d))
        if d[j] > best:
            best = float(d[j])
            vertex = int(block[j])
    return Sample(best, vertex, len(idx))
