# Choose the smallest useful regression

Use a fresh output under runs/ or outside the checkout. Set GPU only after checking host capacity. Keep the default workload guard enabled. All examples below run locally.

## Robot task or observation

1. Inspect src/robokitchen/tasks/close_fridge/ for the goal contract and split_zucchini/ for a task with live food. Create a distinct package with __init__.py, robot.yaml and evaluator.py. Use a stable ID, an instruction that describes a result, a valid scene entry, parking pose, control rate dividing 60, dwell ticks, call and row budgets. Use support for the supporting body. Avoid ambiguous YAML keys such as unquoted on or off.
2. Implement measure(env) and score(spec, rows). Keep measurements serializable, tolerate freshly registered bodies and make the saved trace sufficient to rescore. Require the goal over the final window. Report timing and intermediate contacts separately. Test a no-op, a near miss and a positive trace. Count a distinct instruction modality as a variant of the same goal.
3. Compare the public workspace and the gateway allowlist. The only methods are get_scene_state, get_robot_state, solve_ik, plan_motion, step and done. Plan without side effects. Validate the full action batch before executing. Update docs/harness.md, the workspace API text, examples and tests together for any action or observation schema change. Keep scoring and physical actuator shortcuts out of the public process.
4. Use the scripts below to check the interface. The movement diagnostic deliberately leaves the fridge open. Compare a real goal with an inactive control using examples/close_fridge.py and examples/observe_only.py. Run 'robokitchen eval' on the saved folder and check that the result matches. Treat an inaccessible goal as an open issue, even if a fixture passes.

```sh
python -m pytest -q tests/test_robot.py tests/test_motion_api.py
robokitchen tasks split_zucchini
robokitchen agent close_fridge --backend script --script examples/mobility.py \
  --runner-python "$ROBOWILD_PYTHON" --audio --thermal --out runs/mobility
robokitchen eval runs/mobility
```

## Food, scene or solver

* Reproduce the defect with one specimen and a fixed starting pose. Inspect the matching data paths in assets/<id>/volume/, materials/food/ and scenes/kitchen_01/. Verify support, units, local frames and mass before tuning. Add a CPU test of the constitutive behavior and its failure conditions.
* Connect the solver to the live clock. Use measured contacts. Account for the heat removed from the pan, material inventory at fracture and state inherited by children. Check sustained loads, release and tool misses. Compare solver state, collision proxy and rendered surface. Document any gap.
* With the pinned dataset, run the following. The integrated probe uses a guided load and preheating. Review its images, check the thermal mask against visible objects, listen to the WAV and inspect the checks and timings in integrated.json. Record any changed controls and whether those measurements include rendering.

```sh
python -m pytest -q tests/test_live_food.py
robokitchen verify --integrated --out runs/integrated
```

For changes to assets or scene layers, check the candidate and the archived replay per [release.md](release.md). For timing regressions, follow docs/realtime.md using the same scene, GPU and sensor settings. Report measured throughput separately from the requested control frequency.
