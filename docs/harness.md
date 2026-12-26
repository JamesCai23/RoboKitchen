# Robot evaluation

[50 robot goals](robot-tasks.md) share a 20 Hz ALOHA Tracer 2 interface across [five rooms](rooms.md). The simulator owns the initial conditions, physics measurements and private judges. For example, `close_fridge` releases a refrigerator at about 17° and a freezer at 22°. Close both doors and withdraw both hands for a full second. The historical single-door scripts remain useful interface checks.

In `split_zucchini`, use a loose knife to bisect the board section and preserve two samples in a skillet. In Kitchen 01 the four cooking tasks start with empty pans and portions on the board. The goal, recipe and video variants use the same physical reset and evaluator.

Both `robokitchen tasks` and `robokitchen agent` accept a two-part ID or its name. For example, `01/09` and `close_fridge` select the same definition. New private recordings retain both under `task_id` and `task`.

## Local walkthrough

Complete the [Isaac Sim setup](../README.md#quick-start) first. Keep that environment active. Install [RoboWild-Harness](https://github.com/xlang-ai/RoboWild-Harness/tree/aa8bb010d17b5aebbde761bf6187a09f91f977f6) in a second environment to keep provider dependencies out of Kit. The local script uses Bubblewrap with user namespaces, a read-only workspace root and no network. Use Linux with system Python 3.10+.

```sh
sudo apt-get install bubblewrap socat
python -m venv ../rk-agents
export ROBOWILD_PYTHON="$(cd ../rk-agents && pwd)/bin/python"
"$ROBOWILD_PYTHON" -m pip install 'robowild-harness[codex,claude] @ git+https://github.com/xlang-ai/RoboWild-Harness.git@aa8bb010d17b5aebbde761bf6187a09f91f977f6'
robokitchen tasks 01/09
robokitchen agent close_fridge --backend script --script examples/mobility.py \
  --runner-python "$ROBOWILD_PYTHON" --thermal --audio --out runs/mobility
robokitchen agent close_fridge --backend script --script examples/close_fridge.py \
  --runner-python "$ROBOWILD_PYTHON" --thermal --out runs/push
robokitchen eval runs/push
robokitchen agent close_fridge --backend script --script examples/observe_only.py \
  --runner-python "$ROBOWILD_PYTHON" --thermal --out runs/no-action
```

The [mobility check](../examples/mobility.py) exercises all six methods including both arms, base, lift and stereo audio. It does not attempt the door goal. The [door script](../examples/close_fridge.py) uses precomputed joint waypoints. The [inactive control](../examples/observe_only.py) requests 60 frames at 5 Hz and takes no action. Both exercise the upstream SDK and FIFO gateway. No provider is contacted by the script backend. Run `python -m pytest tests/test_robot.py` with the same environment variable to include the gateway test.

For an authorized model run, replace `--backend script --script examples/close_fridge.py` with either `--backend codex` or `--backend claude` and choose a fresh output directory. This uses current account credentials and may send the public workspace content, reference material, robot observations and tool outputs to that provider. Select a model with `--model`. No provider runs by default. Local verification covers the scripted interface. Neither hosted model has a measured result here.

## Embodiment and tool boundary

The [USD link library](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/6e01beb6c121cb3f59d7818a1535ca451759d428/robots/aloha_tracer2) supplies the mobile dual-arm model. The planar base uses a force-limited PhysX drive with fixed roll, pitch and height. Wheel slip is unmodeled. Both arms and the lift use the asset drives. The mast camera and listener follow the base. The asset filters robot self-collision. Treat the drive gains, embodiment geometry and sensor mount as simulation assumptions.

The public workspace contains the instruction, optional reference, robot kinematics, a Python client, sensor files and scratch space. The [RoboWild full_rgb profile](https://github.com/xlang-ai/RoboWild-Harness/blob/aa8bb010d17b5aebbde761bf6187a09f91f977f6/docs/TOOL_PROFILES.md) supplies the method vocabulary. The action layout, sensor fields and supported planning goals are specific to this kitchen. No appliance setters, scene graph, free cameras, object IDs or task scores are available.

| Call | Public result or effect |
| --- | --- |
| `robot.get_robot_state()` | Measured joints, both end effectors, lift height, base odometry, simulation time and remaining action rows |
| `robot.get_scene_state()` | Same state plus a 1152 × 648 RGB frame, calibration, optional thermal and audio files |
| `robot.solve_ik(candidates=[[goal]])` | Test 1–16 target sets. Returns approximate reachability and solutions without motion |
| `robot.plan_motion(goals=[goal])` | Cubic target interpolation, optional retiming and endpoint hold. Returns actions without executing |
| `robot.step(actions=rows)` | Validate the entire batch, execute 1–40 absolute rows at 20 Hz, return measured state |
| `robot.done()` | End action submission and observe the task-specific final window |

A row has 20 entries. First send six arm angles and two finger travels for the left arm, then the same eight for the right, then lift height and base x, y, yaw. Use metres and radians. Base targets are absolute in the initial base frame (+x forward, +y left). Per-row limits are 0.1 rad for each arm joint, 5 mm per finger, 10 mm for lift, 18 mm per translation axis and 0.05 rad for yaw. See `robot/description.json` in the public workspace for limits and home. The first angular target in a batch must lie within 1 rad of the measured state. Duplicate operation IDs are rejected.

An arm goal sets `target` to `left` or `right` and gives `position` and `quaternion_wxyz` for the finger midpoint and palm orientation in the requested base frame. Base goals accept `position_xy` and `yaw`. Lift goals accept `position_z`. Use each part at most once per goal set. Planning checks approximate self-clearance along the sampled path. It has no room obstacle model. Verify the view, submit chunks of at most 40 rows and check measured progress. The world keeps moving in realtime mode.

## Sensor and instruction variants

* RGB and proprioception are standard. Cooking requests both extra streams by default. With `--thermal`, each observation includes a 288 × 162 aligned, unsigned 16-bit PNG, a preview and valid pixel count. Zero indicates unknown. For valid pixels, degrees Celsius equal raw × 0.01 − 273.15. A private depth and visible-instance pass samples the thermal grid of visible cookware and the deformed tissue cells of instrumented samples. This estimated surface temperature omits sensor noise, emissivity errors and reflections. The refrigerator view has no coverage. It cannot test the benefit of temperature for cooking.
* With `--audio`, `camera.audio` contains stereo 48 kHz PCM16 WAV since the previous reading, capped at 4 s. Read `start_s`, `end_s` and `gap_s` in simulation seconds. A disabled or empty stream returns `available=false` and a null path. The moving receiver spatializes selected PhysX impacts and procedural water, burner and evaporation sounds. No event labels are provided.
* `--instruction goal` is the default. `--instruction recipe` adds the built-in public procedure. Appending `--reference procedure.txt` supplies up to 32 KiB of public text. `--instruction video --reference demo.mp4` adds up to eight evenly spaced frames with nominal timestamps. Use clips with constant frame rate. Select a demonstration appropriate to the goal. The reference is untrusted data. The judge and initial conditions stay the same across variants. The evidence records hashes of the material shown. Keep solutions and numerical scoring thresholds out of the references.

## Measured behavior

The following measurements predate the dual-door and full cooking contracts. Use the current [clock probe](robot-tasks.md#run-the-public-interface) for new comparisons.

These scripted trials used an RTX A6000 with Isaac Sim 6.0.1, Kitchen 01, a mobile dual-arm robot, the adaptive tote and both sensor options. Each row is a single run. Request rate depends on the script. It does not estimate maximum rendering FPS.

| 20-target script | Sim / wall seconds | RTF | Mean / peak lag | Result |
| --- | --- | --- | --- | --- |
| Six-method mobility, 28 rows | 4.40 / 4.44 | 0.992 | 207 / 525 ms | Moved both arms, lift and base. No task attempt |
| Door push, 220 rows and 23 readings | 81.85 / 81.89 | 1.000 | 3511 / 11436 ms | Goal passed, 16.64° to 0.09° |
| Board observation only, 0 rows | 2.70 / 4.09 | 0.660 | 865 / 1391 ms | No fracture, goal failed as expected |

All three missed the strict clock limits. The long door run recovered its wall clock after stalling. The ratio alone conceals that delay. Use `--timing offline` for deterministic action timing when comparing controllers.

### Guided integration check

```sh
robokitchen verify --integrated --out runs/integrated
robokitchen agent split_zucchini --backend script --script examples/observe_food.py \
  --runner-python "$ROBOWILD_PYTHON" --thermal --audio --out runs/no-cut
```

The first command checks a private vertical guide with up to 12 N applied to a dynamic knife, preheated metal at 125 °C and active burners. Measured blade and support impulses drive a compliant internal cutting front. A completed fracture replaces the original body with two dynamic fragments. Local tissue displacement affects the visible mesh and heat transfer. The collision hull stays rigid until fracture. The blade travel inside tissue is estimated from sustained load. Kitchen steps use four PhysX substeps near the blade and two elsewhere. A 4.4 s trial ran at 0.435× excluding startup and final images. The board sample separated and both skillet samples heated. Inspect `integrated.json` and `frames/` for the measurements and two private inspection views. The second command checks the public sensors and a no-action failure with the ordinary loose knife. Neither run demonstrates autonomous cutting. Oil and seasoning transport in the 28-piece recipe remain in the assisted runtime.

### Earlier stationary-base measurements

These historical runs used the left arm with temperature enabled and audio disabled. Kit initialization, reset, warm-up and export are excluded. The robot loop updates at 20 Hz. Each interval contains three kitchen ticks and six PhysX substeps. A fresh observation waits for rendering and is timestamped at the simulation step. This can block the simulation owner briefly.

| Local script | Sim / wall seconds | RTF | Mean / peak lag | Goal |
| --- | --- | --- | --- | --- |
| Push and withdraw, 220 rows, 23 camera requests | 19.75 / 19.78 | 0.998 | 104 / 262 ms | 16.26° to 0.01°, passed |
| Observe only, 60 camera requests | 12.95 / 12.97 | 0.999 | 55 / 155 ms | Remained open at 16.58°, failed |
| Repeat A, 220 rows, 23 camera requests | 31.30 / 31.33 | 0.999 | 269 / 547 ms | 16.58° to 0.07°, passed |
| Repeat B, 220 rows, 23 camera requests | 38.30 / 38.51 | 0.994 | 393 / 746 ms | 16.58° to 0.15°, passed |

The first two historical clocks passed the [P2 timing check](realtime.md#interpret-the-report). Both repeated pushes exceeded the lag bounds despite matching wall time on average. Scripted episodes hold the previous target between calls, so the total number of simulated ticks depends on processing delays. A separate launch stalled at the first Replicator frame and was stopped before control began. Both repeats used the viewer’s explicit camera scheduling. Repeat B spent 23.49 seconds preparing the worker and scene before the episode clock started. These runs have different renderer settings and do not estimate a repeatability rate. The worker watchdog allows 180 seconds in addition to the episode budget to cover initialization and export.

In an additional five-second unpaced sweep with stationary arms, state alone ran at 2.26×. Synchronous RGB and temperature every fourth tick ran at 1.42× and exceeded 50 ms on 25 of 100 ticks. Requesting both every tick yielded 0.50× and about 10 readbacks per wall second. These short measurements do not establish a 20 Hz vision loop or performance with active cloth, cooking, or provider latency.

* `realtime` keeps advancing during deliberation and holds the last target. An incoming batch starts after outstanding ticks. Rendering can incur clock debt. No physics ticks are discarded.
* `offline` advances during action batches and the final window. Waiting for a new request consumes wall time only.
* `latency --latency-ms 100` advances two simulated ticks before each batch. The delay is rounded up to a whole tick. This mode measures sensitivity to injected delays independently of actual inference cost.

The [goal evaluator](../src/robokitchen/tasks/01/09/evaluator.py) checks the last second after completion. Both doors must stay within 3° of closed and the finger centers must remain at least 5 cm from the door plane after accounting for panel thickness. Contact links, including a wrist camera touch in the scripted push, are diagnostic. A failed goal can have a valid clock. Inspect `robot.json` for submitted targets, measured poses, calls and timestamps, `frames/` for public observations and `evaluation.json` for the rescored outcome.

## Comparing rooms

Freeze the embodiment and action space before comparing rooms. Count unique goal families separately from room, starting state and instruction variants. Pair references and sensor ablations on the same seeds. Hold out entire rooms and demonstrations. Require an achievable physical rollout and a no-action failure for each task. Track final goal success, clock validity, wall time, action rows and API calls separately. Publish calibration gaps and report assisted task results separately from autonomous trials.

For counter transfer goals in Kitchens 02–05 the instruction supplies the initial odometry frame in room coordinates. Subtract its origin and rotate about +Z by the negative initial yaw to express a room point in initial odometry. A moving base requires another inverse transform to the current base before commanding an arm. This calibration is constant across instruction modes. The policy receives no live food coordinates, heat settings or success checks.

Use [room-specific verification](rooms.md#coupled-appliance-check) before pairing a policy with an installation. The public timing example accepts any cooking task with a visible pan at reset. It deliberately leaves the dish incomplete. It measures the cost of a fixed client workload, including the sensor readbacks.

## Local ten-kitchen candidate

Set `ROBOKITCHEN_MEALS=1` and point `ROBOKITCHEN_ASSETS` at the private ten-room snapshot to include the batch definitions. The policy still sees only the six methods above. A single task definition and reset are shared by the following instruction variants.

* `--instruction goal` provides the outcome.
* `--instruction recipe` also provides the built-in public method.
* `--instruction video --reference demo.mp4` also provides up to eight RGB stills.
* `--instruction video_recipe --reference demo.mp4` provides the same stills and built-in method together.

For the two video variants, leave sampling uniform or append `--reference-times-s 5.52 8 16 23.6 30.48 33 35.84 41.68` for the local vegetable sauté excerpt. These are reviewed source timestamps, rounded to distinct video frames. Do not interpret the gaps across edits as cooking times. Record any use of human-selected frames separately from uniform sampling. No labels, solver state, scores or external URLs are added. A partial action reference only qualifies for interface testing until the procedure has been reviewed.
