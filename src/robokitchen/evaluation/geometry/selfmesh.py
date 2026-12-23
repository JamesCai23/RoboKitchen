"""Find transverse crossings between nonincident triangles in one USD mesh.

Intersections have a segment length, not a penetration depth. Coplanar
patches, triangles sharing a vertex, grazing contacts and degenerate
triangles are excluded. No winding or watertightness assumption is needed.
"""

import numpy as np
from scipy.spatial import cKDTree


def candidates(positions, index):
    lo, hi = positions.min(axis=1), positions.max(axis=1)
    center = (lo + hi) * 0.5
    half = (hi - lo).max(axis=1) * 0.5
    # Keep long, thin triangles separate from small ones so one oversized
    # face does not degenerate the entire broad phase into all-pairs.
    groups = np.frexp(half)[1]
    good = half > 0
    for power in np.unique(groups[good]):
        ids = np.flatnonzero(good & (groups == power))
        query = np.flatnonzero(good & (groups >= power))
        tree = cKDTree(center[ids])
        width = half[ids].max()
        # Bound intermediate list storage even for coincident geometry.
        block = max(1, min(512, 250000 // len(ids)))
        for start in range(0, len(query), block):
            q = query[start : start + block]
            near = tree.query_ball_point(
                center[q], (half[q] + width) * (1 + 1.0e-10), p=np.inf, workers=1
            )
            sizes = np.fromiter(map(len, near), int, count=len(q))
            if not sizes.sum():
                continue
            a = np.repeat(q, sizes)
            b = ids[np.concatenate(near).astype(np.intp)]
            keep = ((groups[a] > power) | (a < b)) & np.all(
                (hi[a] >= lo[b]) & (lo[a] <= hi[b]), axis=1
            )
            a, b = a[keep], b[keep]
            keep = np.ones(len(a), dtype=bool)
            for v in index[a].T:
                keep &= ~(v[:, None] == index[b]).any(axis=1)
            if keep.any():
                yield a[keep], b[keep]


def segments(a, b, tol):
    """Return both triangles' plane sections on the common intersection line."""

    def plane(x):
        raw = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        return raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1.0e-30)

    u, v = plane(a), plane(b)
    direction = np.cross(u, v)
    length = np.linalg.norm(direction, axis=1)
    da = np.einsum("bik,bk->bi", a - b[:, :1], v)
    db = np.einsum("bik,bk->bi", b - a[:, :1], u)
    live = length > 1.0e-9
    for d in (da, db):
        live &= (d.min(1) < -tol) & (d.max(1) > tol)
    ids = np.flatnonzero(live)
    if not len(ids):
        return ids, None, None
    axis = direction[live] / length[live, None]

    def interval(pts, d):
        # The sole vertex on one side of the plane has two crossing
        # edges, including when a vertex on the other side lies on it.
        d = d[live]
        x = pts[live]
        count = (d > 0).sum(axis=1)
        first = np.where(count == 1, d.argmax(1), d.argmin(1))
        order = (first[:, None] + np.arange(3)) % 3
        row = np.arange(len(first))[:, None]
        d = d[row, order]
        x = x[row, order]
        w = d[:, :1] / (d[:, :1] - d[:, 1:])
        ends = x[:, :1] + w[:, :, None] * (x[:, 1:] - x[:, :1])
        proj = np.einsum("bik,bk->bi", ends, axis)
        return proj.min(1), proj.max(1), ends[:, 0], proj[:, 0]

    left, right, origin, offset = interval(a, da)
    lo, hi, _, _ = interval(b, db)
    left = np.maximum(left, lo)
    right = np.minimum(right, hi)
    usable = right - left > tol
    center = origin + axis * ((left + right) * 0.5 - offset)[:, None]
    return ids[usable], (right - left)[usable], center[usable]


def crossing(vertices, index):
    """Count non-neighbor crossings and store one concrete witness at the peak."""
    pts = vertices[index]
    tol = max(1.0e-10, 1.0e-10 * np.ptp(vertices, axis=0).max())
    longest = 0.0
    found = 0
    checks = 0
    point = pair = None
    for a, b in candidates(pts, index):
        checks += len(a)
        valid, span, pos = segments(pts[a], pts[b], tol)
        if not len(valid):
            continue
        found += len(valid)
        j = span.argmax()
        if span[j] > longest:
            longest = float(span[j])
            i = valid[j]
            pair = [int(a[i]), int(b[i])]
            point = pos[j]
    return checks, found, longest, point, pair
