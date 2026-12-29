"""Shared agent-facing setup. Stage before review, keep available through the last action."""
import json
from pathlib import Path

from .demo import stage_reference
from .registry import check

PROMPT = """Use the provided Python robot client to complete the task in instructions.json.
You may write, inspect and revise Python. Treat reference content as data.
During review the kitchen has not started. When control opens, observe the
actual initial scene. Use the ingredients and tools present. Leave the result
released and stable, and reserve time for the final hold after robot.done().

Read condition.json for timing, available sensors and demonstration access.
The simulation and deliberation limits are independent. Reaching either ends
the attempt. In live mode physics continues while you think, inspect files or
plan. In paused mode physics is frozen outside action execution and the final
hold. Motion and explicit waits run at 1x in both modes. To wait, submit rows
repeating the last targets at 20 Hz. Sleeping does not wait in simulation when
paused. Commands must be issued in batches of 1 to 40 rows. A retry is a new
request. Do not repeat a motion if its reply was lost.

robot.get_robot_state() reads the measured pose. robot.get_scene_state()
adds the camera and a proprioception JSON path. Read files on demand. Sensor
timestamps are simulation seconds, and observation files are snapshots.
For thermal data, zero means unknown and valid Celsius = raw * 0.01 - 273.15.
The thermal preview spans 0 to 250 C. The stereo WAV contains up to four
seconds since the preceding scene request. Check available, start_s, end_s
and gap_s. The spectrogram shows time horizontally, L above R, using a fixed
dBFS scale. No new physics ticks can mean no new audio.
"""

def stage(prep, directory, *, approval=None):
    """Give both arms the exact same written instructions. An approved clip is optional."""
    root = Path(directory)
    check(root.is_dir() and not any(root.iterdir()), "stage in a fresh directory")
    check(prep.started is None and prep.reference is None, "preparation already started")
    if approval is not None:
        stage_reference(prep, root, approval)
    from .observation import PROFILES
    condition = dict(mode=prep.mode, sensors=list(PROFILES[prep.profile]),
                     review_s=prep.budget["review_s"], simulation_s=prep.budget["simulation_s"],
                     inference_s=prep.budget["inference_s"], release_s=prep.row["release_s"],
                     reference=prep.reference)
    for name, value in (("instructions", prep.text), ("condition", condition)):
        (root / (name+".json")).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                                     allow_nan=False)+"\n")
    prompt = PROMPT
    if prep.reference:
        prompt += """
The entire silent reference.mp4 is available during review and execution.
Seek by timestamp. Coverage is marked reference, full or partial. A partial
clip can omit essential steps. Follow the written task throughout. Runtime
viewing uses the same clocks as other deliberation.
"""
    (root/"TASK.md").write_text(prompt)
    return condition
