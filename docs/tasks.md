# Assisted simulation tasks

For physical arm control see the [50 robot tasks](robot-tasks.md) and [coding-agent harness](harness.md). These three assisted examples exercise simulator features independently. Their commands and private observations stay outside the robot workspace.

```sh
robokitchen tasks
robokitchen tasks clean_kitchen
robokitchen run clean_kitchen --out runs/close
robokitchen eval runs/close
robokitchen video runs/close
```

Each assisted [task directory](../src/robokitchen/tasks) contains `config.yaml` for the instruction, scene, start state, command budget and tolerances, `runtime.py` for control and observations, and `evaluator.py` for scoring. Run the same policy contract on a fresh episode or evaluate saved evidence without launching Kit. The built-in controllers use guided motions and appliance drives. They do not command robot joints.

## Write a policy

For example, save the following as `my_policy.py` in the working directory and run `robokitchen run clean_kitchen --policy my_policy:act --out runs/my-cleanup`. The worker imports a trusted local module and calls the function once per control step.

```python
def act(instruction, observation):
    if observation["step"] == 0:
        return dict(dial_0=0, dial_1=0, dial_2=0, dial_3=0, tap=0, drain=1)
    if any(observation["degrees"][d] > 3 for d in ("fridge", "freezer")):
        return dict(fridge=0, freezer=0)
    return {}
```

The function receives the natural-language instruction and an observation dictionary. Return a command dictionary. Missing appliance commands leave targets unchanged. The full rollout always runs to the task budget.

| Task | Observations | Controls |
| --- | --- | --- |
| [clean_kitchen](../src/robokitchen/demos/clean_kitchen/config.yaml) · 5 Hz | `step`, measured `degrees`, `burners_W`, `flow_ml_s`, water totals, temperatures and drive targets | `dial_0`…`dial_3`, `tap`, `drain`, `fridge`, `freezer` in [0, 1]. One opens the drain or door fully. |
| [slice_zucchini](../src/robokitchen/demos/slice_zucchini/config.yaml) · 60 Hz | `t` in seconds, `bodies`, `support_N`, `damage`, `cut_mm`. Later steps include measured load, heat and deformation. | `feed_mm` in [0, 50] is absolute blade travel. `limit_N` in [0, 12] bounds the effort on a guided stroke. The fixture limits the contact window. |
| [skillet_mix](../src/robokitchen/demos/skillet_mix/config.yaml) · 20 Hz | `t`, `pan_C`, `core_C`, `pos`, `rotation`, `where`, `pressure`, `water`, `oil` and coating fields | [Action](../src/robokitchen/demos/skillet_mix/task.py) supports `heat` in [0, 1], `hood`, a seven-element `tip` pose in pan-local metres and wxyz quaternion, dosing via `add`, `g`, `point`, and ordered `event` transfers. |

Use `load`, `reserve`, `mushrooms`, `return` and `plate` in that order. The skillet reference controller has access to internal softening and batch-transfer helpers. It is an assisted example, unsuitable as a fair baseline for an agent limited to the public observations.

## Read an evaluation

`run` writes `episode.json` with task identity and controller, then `evaluation.json` with `success` and individual checks. `eval` recomputes the checks from the recorded evidence. An unsuccessful policy can still produce a valid recording. Invalid measurement traces raise an error. Read the Boolean outcome for benchmarking.

* **Cleanup** starts with two lit burners, running water, a plugged sink and open doors. The budget is 625 commands over 125 seconds so the thin water film has time to drain. The entire trajectory must have no spills and a consistent water ledger. During the last five readings, every burner must be at most 1 W, both doors within 3°, flow at most 0.1 mL/s, drain open, remaining water at most 20 mL and at least 90% of the supplied water drained. Evidence is in `states.json`.
* **Preparation** requires supported contact, one transition from one to two bodies, removed bonds and a split surface of at least 1 mm². The evaluator checks the load bound, the last six unloaded steps, the energy and water residuals and inventory and volume at fracture. Evidence is in `summary.json`.
* **Cooking** checks the complete 16,600-tick simulation and PhysX readback, tool contact, final burner power and the inventory and energy ledgers. It recomputes the two ingredient counts and seasoning from `pieces.csv`, checks delivery against `summary.json` and requires at least 11 of 16 zucchini and 8 of 12 mushrooms in [1.5, 2.5). The scores describe this model's cooking state.

For a new instruction, add a directory with the three files above. Implement `run(app, stage, out, spec, controller)` and `Evaluator(spec).evaluate(folder)`. Keep capture and encoding in [video](../src/robokitchen/video). Add both a passing trace and a failing control to the tests. Discovery uses the directory name.
