"""World-frame transport waypoints for the first kitchen, in metres."""


def _centered(points, x, y):
    result = points.copy()
    result[:, :2] += (x, y) - points[:, :2].mean(0)
    return result


def route(start, end, turn=False):
    """Clear both endpoints, crossing the aisle only when changing stations."""
    height = max(start[:, 2].max(), end[:, 2].max()) + (0.135 if turn else 0.244)
    takeoff, landing = start.copy(), end.copy()
    takeoff[:, 2] = landing[:, 2] = height
    away = start[:, 0].mean() < -1.15
    path = [takeoff]
    if away != (end[:, 0].mean() < -1.15):
        near = (-0.832, -0.024)
        far = (-1.416, -0.242)
        entry, exit_ = (far, near) if away else (near, far)
        path.extend((_centered(takeoff, *entry), _centered(landing, *exit_)))
    # The second terminal sample is the fixture's fixed settling waypoint.
    return [*path, landing, end, end]
