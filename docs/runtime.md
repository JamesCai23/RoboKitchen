# Robot runtime

[Tasks](../tasks/) · [Evaluation](evaluation.md) · [Station index](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/a0e10bcd171744db34a5ba8ce4facb1866773b7f/scenes/en26/index.json)

Use `robokitchen run` for demonstrations and interactive trials. In either case the caller sends 20 robot targets per control tick. The simulator computes contacts, food state and sensor readings. Both inputs go through the same command validation, release period, recorder and physical judge.

## Install

Use a Linux environment with NVIDIA Isaac Sim and its RTX, Replicator and PhysX extensions installed locally. Use its Python 3.12 environment with Vulkan, FFmpeg and ffprobe on PATH, an executable temporary directory, an AVX2-capable CPU, a C++17 compiler with OpenMP, Python development headers, the CUDA toolkit with nvcc, and Eigen 3.4. The Kit installation must include omni.volume for volumetric steam. Set `EIGEN3_INCLUDE_DIR` if Eigen is outside `/usr/include/eigen3`. Isaac Sim supplies its own OpenUSD bindings. The optional `usd` extra is for a separate CPU inspection environment.

From the repository root in the Isaac environment run

```sh
python -m pip install -e '.[data,live]'
robokitchen tasks --check
robokitchen fetch
robokitchen scene 06M
```

The [data module](../src/robokitchen/data.py) pins one dataset revision. To use an existing copy set `ROBOKITCHEN_ASSETS` to the directory containing `manifest.json`. Preserve its relative paths. Each [configuration](../tasks/06M/config.json) identifies a kitchen, revision, station, physics and clock. The host checks the build, station schema, ID, revision and model paths before loading Kit. Station schema 3 supplies the same initial poses, contact settings and robot solver settings to both modes. If you have an older local copy, fetch the pinned revision before starting an episode.

## Connect a controller

Start one process per episode. Choose an unused, short output path for the Unix socket.

```sh
robokitchen run 06M --mode paused --profile full --out /tmp/robo-06m
```

Once `agent/ready.json` exists, read `agent/TASK.md`, `agent/instructions.json` and `agent/condition.json`. The first robot call ends review early. The host starts control after 600 seconds if no call has arrived.

For a short interface check run this from a second terminal. This example reads the camera, holds position for one simulated second and ends the trial. It leaves the cooking task unfinished.

```sh
cd /tmp/robo-06m/agent
python - <<'PY'
import json
from pathlib import Path
from robot import robot

joints = json.loads(Path("robot/description.json").read_text())["joints"]
state = robot.get_robot_state()
print(robot.get_scene_state()["camera"])
# An encoder at a mechanical stop can read just outside the admissible target range.
hold = [max(j["limits"][0], min(j["limits"][1], q))
        for j, q in zip(joints, state["joint_positions"], strict=True)]
robot.step([hold] * 20)
robot.done()
PY
```

For a policy, use the six methods in [client.py](../src/robokitchen/runtime/client.py) and the joint order in `agent/robot/description.json`. Send 1–40 rows per `step`. Release the objects before calling `done`. Each action or explicit wait advances simulation in either mode. Live also advances during deliberation. Paused suspends simulation during reasoning and non-motion calls. The [budget and hold](evaluation.md) include the final hands-off period. For independent evaluation expose only the agent directory and its socket to the policy, with a separate writable working directory. A local shell running as the host user has access to the evidence.

## Drive a demonstration

Supply a nonempty finite N×20 numerical array in NumPy or JSON format. The [host](../src/robokitchen/runtime/host.py) passes batches to the same robot client and calls `done` at the end. The rows contain joint targets only. They cannot set object poses, temperatures, ingredient transfers or scores.

```sh
robokitchen run 06M --mode paused --actions targets.npy --out /tmp/robo-targets
```

For a video condition add `--reference clip.json`. Supply a local reviewed clip, with the file path relative to the descriptor. The host stages a silent copy, retains the frame count and checks task and revision. The coverage field accepts `reference`, `full` or `partial`. A reference clip is visual context for the policy. It does not drive the simulator.

```json
{"task":"06M","revision":"heat104","coverage":"partial","file":"reference.mp4"}
```

## Inspect a run

The host records each trial from reset through the last simulated tick. Sensor profiles change what the agent can request. The full native recording stays with the host.

| File under `host/` | Contents |
| --- | --- |
| `identity.json`, `result.json` | Task, build, trial conditions, status, timing, decision and invalidation reasons |
| `assessment.json`, `evidence/physical.jsonl.gz` | Judge report when available and measured physical state from reset |
| `recording/recording.mp4` | Robot camera at its simulation timestamps with stereo audio |
| `recording/ticks.jsonl`, `recording/audio.s16le` | Commands, measured motion and 48 kHz stereo PCM |
| `recording/frames.jsonl`, `recording/temperature.bin` | Frame timestamps and registered unsigned 16-bit temperatures in 0.01 K units |
| `recording/report.json` | Coverage, stream counts and recording issues |

Read a temperature plane with [read_temperature](../src/robokitchen/runtime/recording.py). Zero means unknown. Infrastructure failures with missing observations or incomplete recordings carry no valid decision. A measured task failure has reward 0. RTF is diagnostic.

## How a station loads

[station.py](../src/robokitchen/runtime/station.py) creates a fresh writable directory from the selected task code and read-only asset files. The station declares either a composed task layer or a kitchen with objects constructed at reset. This choice belongs to the task and stays identical for both input methods. The standalone USD scene is useful for inspecting the initial layout. [room.py](../src/robokitchen/runtime/room.py) instantiates the robot and task behavior, advances the physical substeps and samples the sensors. [Session](../src/robokitchen/en26/session.py) sends each measurement to the [judge](../src/robokitchen/en26/task_judge.py) at 20 Hz.
