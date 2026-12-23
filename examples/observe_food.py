"""Read synchronized kitchen observations and leave the sample uncut."""

import time
import wave
from pathlib import Path

from robot import robot

first = robot.get_scene_state()
time.sleep(0.35)
obs = robot.get_scene_state()
camera = obs["camera"]
assert obs["time_s"] > first["time_s"]
assert camera["time_s"] == camera["thermal"]["time_s"] == obs["time_s"]
assert Path(camera["thermal"]["path"]).is_file()
audio = camera["audio"]
assert audio["available"] and audio["end_s"] == obs["time_s"]
with wave.open(audio["path"]) as wav:
    assert wav.getframerate() == audio["sample_rate_hz"] == 48000
    assert wav.getnchannels() == audio["channels"] == 2
    assert wav.getnframes() == round((audio["end_s"] - audio["start_s"]) * 48000)
robot.done()
