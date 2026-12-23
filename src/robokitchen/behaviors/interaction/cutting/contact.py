"""Translate a real blade/support contact into a local, load-limited cut."""

import numpy as np

from robokitchen.solvers.deformable.fracture import Edge, Front

from . import CFG


def press(portion, front, knife_pose, point, load, support, dt):
    """All coordinates in material space. A compliant feed models sub-hull travel."""
    p, r = knife_pose
    blade = r.T @ (point - p)
    if not (
        0.055 < blade[1] < 0.295
        and blade[2] < -0.015
        and abs(blade[0]) < 0.008
        and r[2, 2] > 0.85
        and support > 0.002
    ):
        return front, None
    # The collision proxy is thicker than the cutting edge. Project the contact
    # onto its centre plane. The current edge must span the full section.
    origin = p + r @ np.array([0.0, 0.1735, -0.04])
    if front is None:
        edge = Edge(
            tuple(origin),
            tuple(r[:, 0]),
            tuple(r[:, 2]),
            CFG["tools"]["knife"]["width_mm"] * 0.001,
            0.227,
        )
        candidate = Front(portion, edge)
        if candidate.rejected:
            return None, None
        front = candidate
    if (
        abs((origin - front.o) @ front.n) > 0.004
        or abs(front.n @ r[:, 0]) < 0.98
        or abs((origin - front.o) @ front.axis) + front.span / 2 > 0.1135
    ):
        return front, None
    # A rigid convex proxy cannot follow the internal kerf. Integrate an
    # effective edge displacement only while the measured load exceeds strength.
    feed = front.travel + CFG["feed_m_s"] * dt
    return front, front.advance(feed, min(support, load), dt, True)
