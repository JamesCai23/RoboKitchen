# 50 robot tasks across five kitchens

The kitchen keeps running between requests. A policy must decide when to look again, when to turn down the heat and how to leave both hands clear. One evaluation uses one instruction variant with the same initial state and private judge. The public methods, camera model, control limits and isolated runner are documented in [the harness guide](harness.md).

## Task families

A task ID is `SS/TT`. The first two digits select the kitchen and the last two select the task in that kitchen. For example, [`01/08`](../src/robokitchen/tasks/01/08/robot.yaml) is `two_pan_finish`. IDs stay fixed as the collection grows. The descriptive name remains valid in commands and archived recordings.

Each room has one transfer, three preparation tasks, four cooking tasks and two cleanup tasks. Across all rooms, 18 cooking tasks involve one portion. The two multi-ingredient tasks are `01/07` and `01/08`. The [three assisted demonstrations](../src/robokitchen/demos/) have separate controllers and scores.

| Local ID | Kitchen 01 | Kitchen 02 | Kitchen 03 | Kitchen 04 | Kitchen 05 |
| --- | --- | --- | --- | --- | --- |
| 01 · Carry | [`pick_zucchini`](../src/robokitchen/tasks/01/01/robot.yaml) | [`stage_carrot`](../src/robokitchen/tasks/02/01/robot.yaml) | [`stage_squash`](../src/robokitchen/tasks/03/01/robot.yaml) | [`stage_pepper`](../src/robokitchen/tasks/04/01/robot.yaml) | [`stage_eggplant`](../src/robokitchen/tasks/05/01/robot.yaml) |
| 02 · Prep | [`sort_vegetables`](../src/robokitchen/tasks/01/02/robot.yaml) | [`alcove_inventory`](../src/robokitchen/tasks/02/02/robot.yaml) | [`lab_inventory`](../src/robokitchen/tasks/03/02/robot.yaml) | [`galley_cold_chain`](../src/robokitchen/tasks/04/02/robot.yaml) | [`apartment_cold_chain`](../src/robokitchen/tasks/05/02/robot.yaml) |
| 03 · Prep | [`split_zucchini`](../src/robokitchen/tasks/01/03/robot.yaml) | [`alcove_rack`](../src/robokitchen/tasks/02/03/robot.yaml) | [`lab_rack`](../src/robokitchen/tasks/03/03/robot.yaml) | [`galley_rack`](../src/robokitchen/tasks/04/03/robot.yaml) | [`apartment_inventory`](../src/robokitchen/tasks/05/03/robot.yaml) |
| 04 · Prep | [`preheat_skillet`](../src/robokitchen/tasks/01/04/robot.yaml) | [`alcove_temper`](../src/robokitchen/tasks/02/04/robot.yaml) | [`lab_temper`](../src/robokitchen/tasks/03/04/robot.yaml) | [`galley_temper`](../src/robokitchen/tasks/04/04/robot.yaml) | [`apartment_rack`](../src/robokitchen/tasks/05/04/robot.yaml) |
| 05 · Cook | [`sear_zucchini`](../src/robokitchen/tasks/01/05/robot.yaml) | [`blanch_lotus`](../src/robokitchen/tasks/02/05/robot.yaml) | [`blister_pepper`](../src/robokitchen/tasks/03/05/robot.yaml) | [`brown_eggplant`](../src/robokitchen/tasks/04/05/robot.yaml) | [`brown_scallop`](../src/robokitchen/tasks/05/05/robot.yaml) |
| 06 · Cook | [`soften_mushroom`](../src/robokitchen/tasks/01/06/robot.yaml) | [`simmer_tofu`](../src/robokitchen/tasks/02/06/robot.yaml) | [`flash_shrimp`](../src/robokitchen/tasks/03/06/robot.yaml) | [`poach_potato`](../src/robokitchen/tasks/04/06/robot.yaml) | [`simmer_shrimp`](../src/robokitchen/tasks/05/06/robot.yaml) |
| 07 · Cook | [`mixed_skillet`](../src/robokitchen/tasks/01/07/robot.yaml) | [`sweat_mushroom`](../src/robokitchen/tasks/02/07/robot.yaml) | [`poach_scallop`](../src/robokitchen/tasks/03/07/robot.yaml) | [`sear_beef`](../src/robokitchen/tasks/04/07/robot.yaml) | [`toast_lotus`](../src/robokitchen/tasks/05/07/robot.yaml) |
| 08 · Cook | [`two_pan_finish`](../src/robokitchen/tasks/01/08/robot.yaml) | [`toast_squash`](../src/robokitchen/tasks/02/08/robot.yaml) | [`sweat_zucchini`](../src/robokitchen/tasks/03/08/robot.yaml) | [`simmer_carrot`](../src/robokitchen/tasks/04/08/robot.yaml) | [`warm_tofu`](../src/robokitchen/tasks/05/08/robot.yaml) |
| 09 · Clean | [`close_fridge`](../src/robokitchen/tasks/01/09/robot.yaml) | [`alcove_reset`](../src/robokitchen/tasks/02/09/robot.yaml) | [`lab_rinse`](../src/robokitchen/tasks/03/09/robot.yaml) | [`galley_rinse`](../src/robokitchen/tasks/04/09/robot.yaml) | [`apartment_rinse`](../src/robokitchen/tasks/05/09/robot.yaml) |
| 10 · Clean | [`stop_faucet`](../src/robokitchen/tasks/01/10/robot.yaml) | [`alcove_rinse`](../src/robokitchen/tasks/02/10/robot.yaml) | [`lab_washer`](../src/robokitchen/tasks/03/10/robot.yaml) | [`galley_washer`](../src/robokitchen/tasks/04/10/robot.yaml) | [`apartment_washer`](../src/robokitchen/tasks/05/10/robot.yaml) |

Use `robokitchen.tasks.catalog()` for a Python mapping keyed by ID. `tasks.identifier("sear_beef")` returns `"04/07"`. Use `tasks.load_evaluator("04/07")` for the private judge. The registry reads `name` as lookup metadata and keeps it outside the scored definition so historical hashes remain valid. The [ingredient review](ingredients.md) links the same IDs to real video references and simulation evidence.

### Kitchens 02–05

The [room guide](rooms.md) lists the actual equipment. A policy controls only the mobile robot. Moving the physical controls changes the coupled state. A cold-chain check needs separate door cycles, warm-air ingress, recovery after closing and retention of the original stock. A rinse needs two measured draws and a drained basin. Oven and dishwasher tasks check door travel, closure and thermal response. A heat-conditioning task needs a high-power interval followed by a lower one.

Each cooking task begins with a single raw portion on the prep counter. Wet methods have a measured charge of water in the vessel. Dry methods have no added liquid. The robot must preheat before first contact, transfer the food, maintain heat long enough, turn the burner off before lifting and serve on the target counter. Success checks contact history, end temperature, softness, surface colour, char, spillage, stability and shutdown. The counter coordinates are room-frame metres. Temperature and texture thresholds are simulation targets. They have no food safety interpretation.

These tasks use [two-node heat transfer](../src/robokitchen/behaviors/appliances/galley.py) for individual portions, coupled to a metal base and handle. Heat transfer to the food requires both reported contact and an inside-pan location. Turning off the microphone keeps contact sensing active. See the [shared scorer](../src/robokitchen/tasks/station_goals.py) and the parameter file behind each link for the exact conditions.

### Kitchen 01

The four cooking goals start with food on the board, empty cold cookware and extinguished burners. The cutting task intentionally has two additional skillet samples. Reset adds portions only where the task specifies them. All doors, tools, food and appliance controls are simulated locally. The policy commands the robot.

| Task | Required physical outcome | Final hold |
| --- | --- | --- |
| pick_zucchini | Lift the green slice at least 45 mm and mirror it across the board within 22 mm. Keep the guard mushroom within 10 mm of its starting point throughout. | 0.6 s |
| sort_vegetables | Exchange the two portions, lifting each 30 mm. Release them flat at the prescribed front corners within 29 mm. | 0.6 s |
| split_zucchini | Apply sufficient supported blade work to separate one section into two. Each must carry 42–58% of the original mass. Clear the blade and leave the siblings stable on the board with the two pan samples intact and supported. | 0.5 s |
| preheat_skillet | Lead the wok by 15 °C when the wok first reaches 40 °C. Stop all heat and keep the skillet at 93–110 °C and the wok at 60–73 °C. | 2 s |
| sear_zucchini | Admit at 110–175 °C. In the skillet, heat through to 60 °C and brown. Serve at ≥52 °C. | 1 s |
| soften_mushroom | Admit at 70–130 °C. Use the wok below the 150 °C ceiling. Reach 48 °C, retain a pale cap and serve at ≥40 °C. | 1 s |
| mixed_skillet | Admit each at 105–175 °C. Start zucchini 12–65 s earlier. Share the skillet for ≥20 s. Reach 55 / 56 °C, brown the mushroom and serve at ≥47 / 48 °C. | 1 s |
| two_pan_finish | Sear in the skillet at 110–175 °C on entry. Use the wok at 65–130 °C on entry. Overlap for ≥20 s. Reach 60 / 48 °C, then serve both at ≥52 / 40 °C within 20 s of one another. | 1 s |
| close_fridge | Close both the refrigerator and upper freezer to ≤3° and keep all four finger centers clear of the door planes by the specified margin. | 1 s |
| stop_faucet | Stop the tap at ≤0.2 mL/s with at most 1.5 L additional supply. Leave the drain open, retain ≤40 mL with no spill and transfer the leftover mushroom to the bowl. | 0.6 s |

Temperatures for food are simulated mass-weighted means. Pan entry temperatures use the modeled pan average. For paired targets, zucchini comes first in the table. Each cooking task has a 600 s simulation deadline, a 900 s wall limit, a minimum 26 s of measured contact per portion and a minimum of 12 kJ to the assigned pan. All flames must be out for at least the last 1.5 s before removal and stay out through service. Release the original intact portions in the steel bowl. The judge checks local peak charring and mean softening and browning. Exact limits are in the private [task files](../src/robokitchen/tasks). These model thresholds are estimates and have no food safety interpretation.

## Reproduce the checks

```sh
robokitchen tasks --check
robokitchen tasks --category cook
robokitchen tasks 01/07
robokitchen tasks --probe runs/resets
robokitchen tasks --fixtures --probe runs/feasibility
python tools/qualify_tasks.py --out runs/qualification.json runs/feasibility
```

The first three calls work without Kit. The next two launch guarded Isaac Sim jobs. Use a new output directory per run. Full fixture qualification can take tens of minutes. The probe batches up to three Kitchen 01 cases or five cases in each additional room per process and gives the guided cutter its own process. For a single case use `robokitchen tasks 01/08 --fixtures --probe runs/duet`. The qualification tool accepts multiple run directories on the same data revision. It checks the full suite and reports missing cases.

The private feasibility controller uses bounded external springs, hinge and dial drives, and a guided blade. It records a physical success trace, a stationary failure and a counterfactual near miss created by changing a final condition. The cooking runs sample RGB, thermal and audio every ten simulated seconds. WAV packets cover at most the preceding four seconds. Gaps are visible in the metadata. The fixture RTF measures unpaced throughput. A successful probe establishes physical feasibility for that setup. Robot reachability, autonomous success and realtime validity require their own measurements.

To test a single room, use the same selector for collection and rescoring.

```sh
robokitchen tasks --scene 03 --fixtures --probe runs/lab
python tools/qualify_tasks.py --scene kitchen_03 --out runs/lab.json runs/lab
```

## Run the public interface

Use the second Python environment described in [the walkthrough](harness.md#local-walkthrough).

```sh
robokitchen agent 01/08 --backend script --script examples/pan_clock.py \
  --runner-python "$ROBOWILD_PYTHON" --instruction recipe --out runs/paced
robokitchen eval runs/paced
```

This local negative control exercises RGB, temperature, sound, planning and the lift without attempting to cook. Expect task failure. Check `clock_valid`, lag and observations separately. Cooking enables both additional sensors automatically. Use `--instruction goal` for text alone, `--instruction recipe` for the public procedure or `--instruction video --reference path/to/demo.mp4` for sampled demonstration frames. Keep evaluation traces private. A video of the room itself does not specify a recipe.

For new cases, follow [the task development procedure](../.agents/skills/robokitchen-dev/references/tasks.md).
