"""No-model diagnostic for all six methods. No attempt to complete the door task."""

from robot import robot

initial = robot.get_scene_state()
candidates = [dict(target=k, **pose) for k, pose in initial["end_effectors"].items()]
check = robot.solve_ik(
    candidates=[
        candidates,
        [{"target": "left", "position": [5, 5, 5], "quaternion_wxyz": [1, 0, 0, 0]}],
    ]
)
assert [x["reachable"] for x in check["results"]] == [True, False], check
plan = robot.plan_motion(
    goals=[
        {"target": "base", "position_xy": [-0.09, 0], "yaw": 0.12},
        {"target": "lift", "position_z": 0.97},
    ],
    endpoint_hold_steps=10,
)
assert plan["planner_status"] == "Success", plan
assert robot.get_robot_state()["remaining_steps"] == initial["remaining_steps"]
s = robot.step(actions=plan["actions"])
assert (
    s["base_xy_yaw"][0] < -0.05 and s["base_xy_yaw"][2] > 0.06 and s["lift_m"] < 1.0
), s
goals = []
for k, pose in s["end_effectors"].items():
    pose["position"][0] -= 0.025
    goals.append(dict(target=k, **pose))
plan = robot.plan_motion(goals=goals, endpoint_hold_steps=6)
assert plan["planner_status"] == "Success", plan
robot.step(actions=plan["actions"])
obs = robot.get_scene_state()
assert obs["camera"]["audio"]["available"]
robot.done()
