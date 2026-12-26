# Five-kitchen verification · 0.4.0

For the English development branch, see [the paired data and validation guide](english.md). The following measurements refer to the earlier release.

**50 robot goals passed the private feasibility checks.** Each had a measured initial state, a stationary negative control, a positive physical trace and a rejected near miss. Ordered multi-door tasks also rejected swapped travel histories. The audit retained all 54 attempts including four failed first runs. The failures involved silent contact reporting, a pepper resting on edge, a simmer without evaporation and insufficient heat retained after shutdown. The accepted runs cover 54.9 simulated minutes. The tests apply forces and drive controls inside the simulator. These results establish that the physical endpoints were reachable with the fixtures. Autonomous robot performance remains unmeasured.

The [tested source](https://github.com/JamesCai23/RoboKitchen/tree/5bcb9ea63d603267dca908eeb06f980f434db124) is paired with the 0.4 data snapshot. The [asset snapshot](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/5d80f62bd096d217762bec21c2911609552574ef) contains 211 files listed in the manifest. All 47 USD stages resolved on a clean download. Manifest SHA-256 is `97ca652e36fe963c82e2c4c3ce1e06c48efa3f8df7892682706e20952bec88a1`. Task definitions and the six-method robot boundary live in [GitHub](../src/robokitchen/harness). No original video footage or private task traces are distributed.

## Robot clock

One headless Isaac Sim 6.0.1 session at a time on an RTX A6000. The [local script](../examples/pan_clock.py) requests 16 observations at one per wall second and moves the lift twice. Each observation includes a 1152 × 648 RGB view, a registered thermal image and the available stereo PCM window. The benchmark uses a 20 Hz control loop. The script leaves the food untouched so the expected task result is failure. The [clock verdict](../src/robokitchen/harness/evaluate.py) requires an RTF from 0.98 to 1.02, mean lag below 250 ms and peak lag below 500 ms after startup.

| Kitchen | Timing workload | RTF | Mean lag (ms) | Peak lag (ms) | Clock |
| --- | --- | ---: | ---: | ---: | --- |
| 01 | two_pan_finish | 0.9983 | 58.5 | 166.8 | Pass |
| 02 | simmer_tofu | 0.9985 | 35.7 | 116.5 | Pass |
| 03 | flash_shrimp | 0.9983 | 36.4 | 123.0 | Pass |
| 04 | sear_beef | 0.9984 | 42.5 | 163.4 | Pass |
| 05 | brown_scallop | 0.9981 | 52.0 | 175.5 | Pass |

These are short, paced measurements with one client and a sparse camera cadence. They do not establish sustained 20 FPS rendering, long-horizon model latency or clock validity at a higher sampling rate. Repeat for each workload and host. Replace the example task with any entry in the table.

```sh
robokitchen agent flash_shrimp --backend script --script examples/pan_clock.py \
  --runner-python "$ROBOWILD_PYTHON" --instruction recipe --out runs/paced
robokitchen eval runs/paced
```

## Appliance and utensil checks

See the [room guide](rooms.md) for the standalone and coupled checks. Travel uses temporary drives. The coupled test starts with a mobile robot in the room. It tests actual control travel and feedback from reduced-order heat, water and refrigeration models. Refrigeration is checked only in 04 and 05. There is no modeled hood in 03. The hood test measures passive tracer capture.

| Kitchen | Joints opened and closed | Coupled checks passed | Bodies probed | Clean returns |
| --- | ---: | ---: | ---: | ---: |
| 02 | 13 | 19 | 12 | 5 |
| 03 | 27 | 26 | 12 | 11 |
| 04 | 34 | 31 | 22 | 22 |
| 05 | 33 | 24 | 44 | 41 |

The supplementary force test targeted a 27 mm vertical lift at the live centre of mass with capped feedback force, followed by lowering and 1.5 s of free motion. A clean return requires 22–35 mm of lift, at most 6 mm residual vertical offset, 12 mm lateral drift, 10° rotation, 2 mm motion in the last 100 ms and no measured neighbour above the drift threshold. All 90 bodies moved. **79 returned cleanly**. Four had limited lift, including two hooked tools, a stacked pad and one item near a refrigerator shelf. Four moved neighbours and three shifted on release. This protocol does not prove unhooking, grasp reachability or removal from storage.

## Physical feasibility by task

The [task catalogue](robot-tasks.md) gives the reproduction commands and exact instructions. Times exclude process launch and reset. The RTF below is unpaced throughput. Cooking fixtures capture RGB, temperature and audio every 10 simulated seconds. Warm-up, control and capture costs vary by case. The guided split measures its own coupled interval. These are accepted individual runs after development and retries.

| ID | Task | Sim seconds | Unpaced RTF | Goal |
| --- | --- | ---: | ---: | --- |
| 01/01 | [pick_zucchini](../src/robokitchen/tasks/01/01/robot.yaml) | 3.60 | 1.530 | Pass |
| 01/02 | [sort_vegetables](../src/robokitchen/tasks/01/02/robot.yaml) | 7.10 | 1.570 | Pass |
| 01/03 | [split_zucchini](../src/robokitchen/tasks/01/03/robot.yaml) | 4.40 | 1.004 | Pass |
| 01/04 | [preheat_skillet](../src/robokitchen/tasks/01/04/robot.yaml) | 62.25 | 3.852 | Pass |
| 01/05 | [sear_zucchini](../src/robokitchen/tasks/01/05/robot.yaml) | 300.15 | 1.812 | Pass |
| 01/06 | [soften_mushroom](../src/robokitchen/tasks/01/06/robot.yaml) | 115.85 | 1.738 | Pass |
| 01/07 | [mixed_skillet](../src/robokitchen/tasks/01/07/robot.yaml) | 260.15 | 1.377 | Pass |
| 01/08 | [two_pan_finish](../src/robokitchen/tasks/01/08/robot.yaml) | 306.90 | 1.408 | Pass |
| 01/09 | [close_fridge](../src/robokitchen/tasks/01/09/robot.yaml) | 4.60 | 1.173 | Pass |
| 01/10 | [stop_faucet](../src/robokitchen/tasks/01/10/robot.yaml) | 15.15 | 1.722 | Pass |
| 02/01 | [stage_carrot](../src/robokitchen/tasks/02/01/robot.yaml) | 7.90 | 2.404 | Pass |
| 02/02 | [alcove_inventory](../src/robokitchen/tasks/02/02/robot.yaml) | 13.50 | 2.526 | Pass |
| 02/03 | [alcove_rack](../src/robokitchen/tasks/02/03/robot.yaml) | 34.85 | 2.826 | Pass |
| 02/04 | [alcove_temper](../src/robokitchen/tasks/02/04/robot.yaml) | 11.50 | 2.766 | Pass |
| 02/05 | [blanch_lotus](../src/robokitchen/tasks/02/05/robot.yaml) | 82.90 | 1.731 | Pass |
| 02/06 | [simmer_tofu](../src/robokitchen/tasks/02/06/robot.yaml) | 91.00 | 1.818 | Pass |
| 02/07 | [sweat_mushroom](../src/robokitchen/tasks/02/07/robot.yaml) | 69.40 | 1.754 | Pass |
| 02/08 | [toast_squash](../src/robokitchen/tasks/02/08/robot.yaml) | 82.45 | 1.834 | Pass |
| 02/09 | [alcove_reset](../src/robokitchen/tasks/02/09/robot.yaml) | 22.35 | 2.651 | Pass |
| 02/10 | [alcove_rinse](../src/robokitchen/tasks/02/10/robot.yaml) | 13.40 | 2.713 | Pass |
| 03/01 | [stage_squash](../src/robokitchen/tasks/03/01/robot.yaml) | 5.65 | 2.401 | Pass |
| 03/02 | [lab_inventory](../src/robokitchen/tasks/03/02/robot.yaml) | 12.60 | 2.561 | Pass |
| 03/03 | [lab_rack](../src/robokitchen/tasks/03/03/robot.yaml) | 39.10 | 2.736 | Pass |
| 03/04 | [lab_temper](../src/robokitchen/tasks/03/04/robot.yaml) | 11.05 | 2.692 | Pass |
| 03/05 | [blister_pepper](../src/robokitchen/tasks/03/05/robot.yaml) | 63.15 | 1.967 | Pass |
| 03/06 | [flash_shrimp](../src/robokitchen/tasks/03/06/robot.yaml) | 61.45 | 1.843 | Pass |
| 03/07 | [poach_scallop](../src/robokitchen/tasks/03/07/robot.yaml) | 98.75 | 1.775 | Pass |
| 03/08 | [sweat_zucchini](../src/robokitchen/tasks/03/08/robot.yaml) | 96.10 | 1.750 | Pass |
| 03/09 | [lab_rinse](../src/robokitchen/tasks/03/09/robot.yaml) | 13.80 | 2.745 | Pass |
| 03/10 | [lab_washer](../src/robokitchen/tasks/03/10/robot.yaml) | 15.65 | 2.706 | Pass |
| 04/01 | [stage_pepper](../src/robokitchen/tasks/04/01/robot.yaml) | 5.60 | 2.219 | Pass |
| 04/02 | [galley_cold_chain](../src/robokitchen/tasks/04/02/robot.yaml) | 17.70 | 2.462 | Pass |
| 04/03 | [galley_rack](../src/robokitchen/tasks/04/03/robot.yaml) | 43.65 | 2.575 | Pass |
| 04/04 | [galley_temper](../src/robokitchen/tasks/04/04/robot.yaml) | 43.50 | 2.662 | Pass |
| 04/05 | [brown_eggplant](../src/robokitchen/tasks/04/05/robot.yaml) | 176.00 | 1.672 | Pass |
| 04/06 | [poach_potato](../src/robokitchen/tasks/04/06/robot.yaml) | 138.95 | 1.814 | Pass |
| 04/07 | [sear_beef](../src/robokitchen/tasks/04/07/robot.yaml) | 169.65 | 1.839 | Pass |
| 04/08 | [simmer_carrot](../src/robokitchen/tasks/04/08/robot.yaml) | 142.30 | 1.827 | Pass |
| 04/09 | [galley_rinse](../src/robokitchen/tasks/04/09/robot.yaml) | 15.10 | 2.510 | Pass |
| 04/10 | [galley_washer](../src/robokitchen/tasks/04/10/robot.yaml) | 17.95 | 2.408 | Pass |
| 05/01 | [stage_eggplant](../src/robokitchen/tasks/05/01/robot.yaml) | 5.55 | 1.887 | Pass |
| 05/02 | [apartment_cold_chain](../src/robokitchen/tasks/05/02/robot.yaml) | 22.35 | 1.321 | Pass |
| 05/03 | [apartment_inventory](../src/robokitchen/tasks/05/03/robot.yaml) | 13.50 | 2.019 | Pass |
| 05/04 | [apartment_rack](../src/robokitchen/tasks/05/04/robot.yaml) | 47.75 | 2.112 | Pass |
| 05/05 | [brown_scallop](../src/robokitchen/tasks/05/05/robot.yaml) | 122.75 | 1.627 | Pass |
| 05/06 | [simmer_shrimp](../src/robokitchen/tasks/05/06/robot.yaml) | 106.90 | 1.547 | Pass |
| 05/07 | [toast_lotus](../src/robokitchen/tasks/05/07/robot.yaml) | 128.25 | 1.582 | Pass |
| 05/08 | [warm_tofu](../src/robokitchen/tasks/05/08/robot.yaml) | 115.70 | 1.542 | Pass |
| 05/09 | [apartment_rinse](../src/robokitchen/tasks/05/09/robot.yaml) | 15.20 | 2.111 | Pass |
| 05/10 | [apartment_washer](../src/robokitchen/tasks/05/10/robot.yaml) | 19.95 | 2.114 | Pass |

The narrowest throughput margin warrants remeasurement on the deployment hardware. Kit reported Hydra primvar warnings for some inherited robot UVs and normals. All required RGB and infrared captures decoded. The checks cannot certify texture fidelity or culinary accuracy.
