# Evaluation

[Browse all tasks](../tasks/) · [Protocol](../src/robokitchen/en26/protocol.json) · [Robot interface](../src/robokitchen/harness/)

## Trial limits

All 80 tasks use the same protocol, `en26-dual-2`. The physical task selection is `en26-unified-1`.

| Interval | Maximum | What counts |
| --- | ---: | --- |
| Review | 600 s | Read instructions and inspect an approved video when present. The agent can start early. |
| Sim Time | 10,800 s | Physical ticks since control opened, including the final hold. The kitchen clock shows elapsed Sim Time. |
| Wall Time | 14,400 s | Elapsed real time since control opened, including reasoning, code, tools, video, motion and the final hold. |

Review precedes both control clocks. Reaching either control limit stops execution. A completed hold may end exactly at the boundary. At 20 Hz the simulation limit is 216,000 ticks. Food process durations follow the instructions for each task.

Live advances physics during deliberation. Paused freezes simulation during reasoning and non-motion tools. In both modes, motion, explicit waits and the final unassisted hold target 1×. Allow five seconds for 06M and one second for other tasks.

## Observations and actions

The base condition provides RGB and proprioception. Thermal adds registered temperatures in centikelvin with zero indicating unknown values. Audio adds 48 kHz stereo. Full provides all four. The video condition adds a silent reference to the same written instructions. A partial reference may omit steps.

The robot client supports `get_robot_state`, `get_scene_state`, `solve_ik`, `plan_motion`, `step` and `done`. Only `step` sends motion, in batches of 1 to 40 joint targets. Repeat measured targets to wait in simulation. Release before `done`.

## Host and scoring

Use `robokitchen tasks --check` to validate the portable catalog. Use `robokitchen prompt 06M --mode paused` for a readable task. Opening a scene loads its initial state. Start the [included host](runtime.md) to load the station, its physical instruments and the selected robot. An approved local clip can be supplied for a video condition.

The [session](../src/robokitchen/en26/session.py) binds the reviewed task and reset. The host records trusted measurements at reset and every 20 Hz control tick. The [judge](../src/robokitchen/en26/task_judge.py) checks the required actions, physical transformations and unassisted end state. Success is binary. Progress reports verified milestones offline. An unfinished timeout scores zero with measured progress retained. Incomplete evidence and infrastructure failures are reported separately.

Measure Live RTF over the episode and Paused RTF over active motion. The [0.90, 1.10] band is a diagnostic. Speed alone does not invalidate the measured result. Record timing exceptions, mean and peak lag, sample gaps and stalls separately. A synchronized RGB and temperature pair is required at least every two control ticks. Keep full trials distinct from short verification windows.
