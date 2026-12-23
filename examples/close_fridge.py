"""No-model integration check for kitchen_01. Scripted path, no access to the judge."""

import itertools
import json
import time
from pathlib import Path

from robot import robot

home = [j["home"] for j in json.loads(Path("robot/description.json").read_text())]
path = [home]
for values in [
    [-0.807, 2.147, -0.772, 1.831, 1.219],
    [-0.663, 2.246, -1.085, 1.831, 1.109],
    [-0.513, 2.361, -1.420, 1.831, 0.921],
    [-0.400, 2.539, -1.783, 1.831, 0.760],
    [-0.311, 2.785, -2.221, 1.831, 0.611],
]:
    path.append(values + home[5:])
robot.get_scene_state()
time.sleep(0.4)
robot.get_robot_state()
targets = []
sequence = path + [path[-1]] + path[-2::-1]
for a, b in itertools.pairwise(sequence):
    for i in range(1, 21):
        targets.append([x + (y - x) * i / 20 for x, y in zip(a, b)])
for start in range(0, len(targets), 10):
    robot.step(actions=targets[start : start + 10])
    robot.get_scene_state()
robot.done()
