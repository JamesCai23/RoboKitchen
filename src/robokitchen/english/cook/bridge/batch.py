"""World-frame batch transport waypoints for the independent stations."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _align(points, axis, value):
    result = points.copy()
    result[:, axis] += value - points[:, axis].mean()
    return result


def _lanes(xy):
    """Match the carried materials to two narrow lanes past the island pier."""
    n = len(xy)
    slots = np.array([
        [(j - 0.5 * (count - 1) + offset) * 0.052, y]
        for count, offset, y in (((n + 1) // 2, -0.25, -0.022), (n // 2, 0.25, 0.022))
        for j in range(count)
    ])
    centered = xy - xy.mean(0)
    cost = np.sum((centered[:, None] - slots) ** 2, axis=2)
    return slots[linear_sum_assignment(cost)[1]]


def route(room, start, end, alt):
    """Retain the height staggering of a batch during each horizontal leg."""
    if room in ("02", "08") and np.linalg.norm(start[:, :2] - end[:, :2]) > 1e-4:
        alt = alt + max(0.0, 1.164 - float(np.min(alt)))
    a, b = start.copy(), end.copy()
    a[:, 2] = b[:, 2] = alt
    x0, y0 = a[:, 0].mean(), a[:, 1].mean()
    x1, y1 = b[:, 0].mean(), b[:, 1].mean()
    path = [a]
    if room == "09" and y0 > 0 and (y1 < -0.8 or abs(x0 - x1) > 0.34):
        lanes = _lanes(a[:, :2])
        for pose, x in ((a, x0), (b, x1)):
            waypoint = pose.copy()
            waypoint[:, :2] = lanes + [x, 0.005]
            path.append(waypoint)
    if room == "07" and x0 < 0.65 and x1 > 1.20:
        path.extend((_align(a, 1, 0.53), _align(b, 1, 0.53)))
    if room == "09" and x0 < -0.9 and x1 > 0.4:
        path.extend((_align(a, 1, -1.40), _align(b, 1, -1.40)))
    if room == "10" and y1 < -1.0 and y0 > 0:
        path.extend((_align(a, 0, 0.73), _align(b, 0, 0.73)))
    if room == "06" and y1 > -0.3 and y0 < -1.0:
        path.append(_align(a, 0, 0.985))
    return [*path, b, end, end]
