---
name: robokitchen-dev
description: Develop, review and validate RoboKitchen Isaac Sim scenes, robots, cooking solvers, tasks and agent observations. Use for paired GitHub and Hugging Face changes, dataset manifests, compatibility checks and releases.
---

# RoboKitchen development

Find the code checkout by locating `src/robokitchen/data.py` and `pyproject.toml`. Read the current data pin there and check the working tree before editing. An installed dataset can be a plain directory without Git. Resolve it with `robokitchen.data.root()`. Keep that snapshot intact and use a fresh run directory.

Read [iteration checks](references/iteration.md) for a task, harness, sensor, solver or scene change. The paths below are relative to src/robokitchen/ unless they begin with docs/, tests/ or tools/.

## Choose the owner

* GitHub owns executable behavior, control and observation schemas, task goals, evaluation thresholds, small recipes, tests and release tooling. Put equations in solvers/, material bindings in materials/ or behaviors/, PhysX adapters in backends/isaacsim/, and agent observations in harness/. Preserve Kit-free CPU imports and declare SI conversions at boundaries.
* HF owns assets, licensed sources, robot descriptions, textures, physical property tables and room placements. For these changes read [the dataset contract](references/dataset.md). For candidate creation, verification, publication or rollback read [the paired release procedure](references/release.md). Keep revision and manifest digest matched. Upload only when authorized.
* For kitchen changes, preserve the empty default pans, robot-free viewer and archived π₁ replay. Use a USD session layer for reset and transient changes. Inspect both contact geometry and visual geometry when changing assets.

## Robot tasks and observations

For new goals, follow [the task scaling procedure](references/tasks.md). Read the checkout's `docs/harness.md` and the affected task before editing. Keep executable reference demos separate from the public workspace. Robot tasks pair `tasks/<scene_id>/<task_id>/robot.yaml` with a private evaluator. Keep both ID components zero-padded, e.g. `01/08`. Put assisted runs under `demos/`. Declare a reset, physical goal, dwell window and budgets. Check a feasible rollout and a no-op or near miss. Score the final goal separately from timing and contact diagnostics.

Use the six methods in `harness/__init__.py`. Only step may submit motion. Recheck plans on execution. Keep appliance setters, arbitrary USD access, IDs and evaluator state private. Reference frames and recipes are observation data. Sensor streams need units, simulated timestamps and missing-data semantics. Compare sensor variants on matched starts. Use local scripts for checks. Preserve restrictions on hosted models and what may be sent to them.

## Verify and hand off

Run `python tools/release.py code`, targeted tests and `git diff --check`. For changes spanning modules use `python -m pytest -q` with the pinned dataset. Set `ROBOWILD_PYTHON` to exercise the actual gateway locally. Use guarded Kit jobs one at a time on a free GPU. Preserve host memory, temperature and disk checks. For a scene or controller change, inspect captured evidence and rerun an unaffected control.

Report code and data revisions, behavior changes, paths to evidence, regressions, skipped tests and unsupported interactions. Distinguish startup, RTF, mean and peak lag, control rate and delivered sensor rate. Record timing failures even if the goal passes. Keep traces, credentials and scratch files outside both releases.
