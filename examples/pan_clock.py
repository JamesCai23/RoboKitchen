"""Negative timing control for a cooking task with the real public robot gateway."""

import time

from robot import robot

# Observe once per wall second while nudging the lift using only the public planner.
start = time.monotonic()
last = -1
for i in range(16):
    time.sleep(max(0.0, start + i - time.monotonic()))
    obs = robot.get_scene_state()
    assert obs["time_s"] > last
    last = obs["time_s"]
    cam = obs["camera"]
    assert cam["thermal"]["valid_pixels"] > 0
    if i:
        assert cam["audio"]["available"] and cam["audio"]["gap_s"] == 0
    if i in (3, 9):
        plan = robot.plan_motion(
            goals=[dict(target="lift", position_z=0.97 if i == 3 else 1.0)],
            endpoint_hold_steps=2,
        )
        assert plan["planner_status"] == "Success"
        robot.step(actions=plan["actions"])
robot.done()
