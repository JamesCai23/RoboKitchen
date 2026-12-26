# Add a robot task

## Bind a physical outcome

Read the [room matrix](../../../../docs/rooms.md) and [agent boundary](../../../../docs/harness.md#embodiment-and-tool-boundary). Pick a task in the same room and family. Draft a fresh YAML outside the package. Write a unique instruction, public procedure, observable goal and plausible failure. Goal, recipe and video variants share one task ID, reset and judge. Use cooking footage for process timing. Keep clips and review captures private.

Set `scene` to `scenes/kitchen_NN/scene.usda`. Use metres, radians, seconds and explicit temperature units. At 20 Hz fit `hold_ticks` inside `max_steps` and set `max_calls` and `timeout_s`.

* **Kitchen 01** uses support-local offsets in `food` and the shared `tasks/robot_goals.py`. The paired doors and supported cut have dedicated judges. Preserve the tote reset and archived π₁ replay.
* **Kitchens 02–05** use `tasks/station_goals.py`. Inspect the target USD, `interaction.json` and `function.json`. Map parking `[x, y, yaw]` to `parking_m` of `[x, y, 0]` and `heading_rad` of `yaw`. Check reach and door sweep. Match watched names to joint body1 names. Include ordered joints and appliance switches in `watch`. Pair dials and burners by index.
* For `plate` or `dish`, check the selected `assets/portions/<id>/`, `prep` and `serve` clearances. Check pan radius, local floor and lid clearance. Set `liquid_ml` for poaching and simmering. Store placements and material properties with the dataset, thresholds and budgets with the task.

| Goal | Inspect | Negative control |
| --- | --- | --- |
| `access`, `cold` | Ordered cycles, closure, stock retention and cooling where applicable | Leave a door ajar |
| `wash`, `oven` | Latch, cycle duration or rack and air temperatures | Apply power while open |
| `water` | Two pulses, pause, volume, shutoff and drainage | Deliver one continuous pulse |
| `temper` | Cold start, high then low power, heat absorbed and final temperature | Skip the lower setting |
| `plate`, `dish` | Lift, stable release and raw or cooked finish. Inspect pan entry, contact and shutdown for a dish. | Withhold release or remove before shutoff |

## Create and verify

Choose the next unused two-digit task number within the kitchen. Preserve published numbers and globally unique names, even when the category changes. The generator writes `src/robokitchen/tasks/SS/TT/{robot.yaml,evaluator.py,__init__.py}`. It reads the descriptive name from the command line. If you omit `--task-id` it appends after the last directory in the room. Use `tasks.load_evaluator("SS/TT")` for private scoring. Numeric package names require dynamic import.

Add the ID to `src/robokitchen/evaluation/ingredients/videos.yaml` with a real source and an explicit gap. Only add a time window after viewing the segment. Keep the video itself outside Git. Check [ingredient evidence](../../../../docs/ingredients.md) and update the task matrix and count checks when expanding a release. New families need validation, reset, serializable `measure(env)`, replayable `score(spec, rows)`, a private fixture, near-miss mutation and tests.

```sh
python tools/new_task.py new_name /path/to/spec.yaml --scene 02 --task-id 11
python -m robokitchen.evaluation.ingredients --out runs/task-index
robokitchen tasks --scene kitchen_02 --check
robokitchen tasks --check
python -m pytest -q tests/test_task_suite.py tests/test_station_goals.py tests/test_galley.py
python tools/release.py code
```

Use a matching dataset and fresh directories. Run guarded jobs serially on a free GPU. Recheck the room after asset changes in 02–05.

```sh
robokitchen verify --room kitchen_02 --out runs/room-check
robokitchen tasks new_id --probe runs/reset
robokitchen tasks new_id --probe runs/feasibility --fixtures
```

Require a valid reset, stationary failure, successful physical trace and rejection after breaking one condition. Test wrong order separately. Inspect geometry, contact, the final hold and sensor timestamps. [Rescore](../../../../docs/robot-tasks.md#reproduce-the-checks) only matching task and dataset digests. Preserve failures and compare an unchanged control.

Keep drives and load springs in [private fixtures](../../../../src/robokitchen/harness/station_fixtures.py). Only `step` commands motion. Keep appliance setters, object IDs, USD paths and scores out of the six-method workspace. Use the local script gateway unless explicitly authorized. Report definition checks, physical feasibility, robot reach, timing and autonomous success separately.
