"""Negative control. Request five RGB + thermal frames per second without moving."""

import time

from robot import robot

t = time.monotonic()
last = -1
for i in range(60):
    time.sleep(max(0, t + i * 0.2 - time.monotonic()))
    obs = robot.get_scene_state()
    assert obs["camera"]["thermal"]["valid_pixels"] == 0
    assert obs["time_s"] >= last
    last = obs["time_s"]
robot.done()
