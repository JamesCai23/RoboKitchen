"""Only the six EN26 commands cross the local per-episode socket."""
import json
import socket
import uuid
from pathlib import Path


class Robot:
    def __init__(self, path=None):
        self.path = str(path or Path(__file__).resolve().with_name("robot.sock"))

    def _call(self, name, args):
        payload = json.dumps([uuid.uuid4().hex, name, args], allow_nan=False).encode() + b"\n"
        if len(payload) > 32769:
            raise ValueError("Robot request too long")
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(14430)
            client.connect(self.path)
            client.sendall(payload)
            with client.makefile("rb") as stream:
                reply = stream.readline(16 * 1024 * 1024)
        if not reply.endswith(b"\n"):
            raise RuntimeError("No complete reply. A motion may already have been applied.")
        result = json.loads(reply)
        if "error" in result:
            raise ValueError(result["error"])
        return result["result"]

    def get_robot_state(self):
        return self._call("get_robot_state", {})

    def get_scene_state(self):
        return self._call("get_scene_state", {})

    def solve_ik(self, **kwargs):
        return self._call("solve_ik", kwargs)

    def plan_motion(self, **kwargs):
        return self._call("plan_motion", kwargs)

    def step(self, actions):
        return self._call("step", {"actions": actions})

    def done(self):
        return self._call("done", {})


robot = Robot()
