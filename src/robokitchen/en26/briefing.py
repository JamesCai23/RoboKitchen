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
Review lasts up to 300 seconds. Once control starts, one wall-clock budget
covers everything through the final release hold, including thinking, tool
calls, code execution, video viewing and motion. Finish within wall_budget_s.
In live mode physics advances while you think or use tools. In paused mode
thinking and non-motion calls freeze physics while wall time keeps passing.
In both modes motion, explicit waits and the final hold run at 1x. To wait
in simulation, repeat the last targets at 20 Hz. Sleeping in paused mode
spends wall time without advancing physics. Send 1 to 40 rows per batch.
A retry is a new request. Do not repeat a motion if its reply was lost.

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
                     review_s=prep.budget["review_s"], budget_class=prep.budget["budget_class"],
                     wall_budget_s=prep.budget["wall_budget_s"], release_s=prep.row["release_s"],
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
viewing counts toward the same wall-clock budget.
"""
    (root/"TASK.md").write_text(prompt)
    return condition
