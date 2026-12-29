<div align="center">

<img src="robokitchen_banner.svg" width="82%" alt="RoboKitchen: An Omni-Modal Simulation Gym for Kitchen Robotics">

<br/>

[![Hugging Face Dataset](https://img.shields.io/badge/🤗_Dataset-RoboKitchen-yellow)](https://huggingface.co/datasets/JamesCai678/RoboKitchen)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-6.0.1.0-76B900.svg)](https://docs.isaacsim.omniverse.nvidia.com/)

[Kitchen Assets](https://huggingface.co/datasets/JamesCai678/RoboKitchen) · [Interactive Viewer](apps/kitchen/README.md) · [50 Robot Tasks](docs/robot-tasks.md) · [Room Guide](docs/rooms.md) · [Measured Results](docs/qualification.md) · [Video Guide](docs/video.md) · [Validation](docs/validation.md) · [Real-Time Checks](docs/realtime.md)

</div>

## EN26 task catalog

[Inspect the EN26 pilot](docs/en26.md) with `robokitchen-en26 --catalog --check`. The catalog covers 80 tasks, 10 kitchens and matched live and paused budgets. The [paired material collection](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/e9b755eb35ff4cffeb06d8ec42eae2df8e06c41b/materials/en26) includes four standalone ingredient samples and 15 reset layers. Complete procedures and runtime trials require a matching task workspace. The legacy English command retains its original task mapping.

## English edition candidate

[Browse 80 English tasks](docs/english-tasks.md) across ten kitchens. The suite pairs 50 recipes and 30 kitchen operations with 81 physical interventions. Each task has an independent replay evaluator. Use `robokitchen-en list` to find an ID and `robokitchen-en show 03C4 --recipe` to inspect a public instruction. [Installation, trials and limitations](docs/english.md) cover the pinned dataset and the assisted controller.

This branch is under physical and visual review. A task definition or a negative test prescription alone establishes no robot success rate. The original robot benchmark and its scores remain separate.

**Can a robot get dinner ready while the kitchen keeps running?**

A robot sears zucchini while a mushroom softens in a second pan. It has twenty seconds to get both into the bowl. While the policy thinks, the burners keep heating. [Try this task](src/robokitchen/tasks/01/08/robot.yaml) or [watch the π₁ reconstruction](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/e9b755eb35ff4cffeb06d8ec42eae2df8e06c41b/scenes/kitchen_01/pi1/simulation.mp4).

## Why Kitchen?

The original robot benchmark brings **five kitchens and 50 robot tasks** into Isaac Sim. The policy can see a pan, hear a change in the sizzle and request a thermal image registered to the camera. Cooking, moving objects and managing multiple appliances all share a clock. The evaluator reports task success and timing validity separately.

| [Kitchen](docs/rooms.md) | Example challenge |
| --- | --- |
| 01 · π₁ | Coordinate a wok and a skillet, or split a supported vegetable |
| 02 · FOTILE | Simmer tofu on gas and serve it across the alcove |
| 03 · Mobile ALOHA | Poach a scallop on induction and avoid browning |
| 04 · Helix | Sear beef or check cold storage without dislodging the stock |
| 05 · TidyBot++ | Manage a three-door cold chain or brown a scallop in the apartment kitchen |

The [HF dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen) holds scene geometry, bindings, material profiles, the robot and archived playback. This repository holds the simulators, robot interface, scoring and video utilities.

## What you can run

| Entry point | What happens | What it measures |
| --- | --- | --- |
| [Robot episode](docs/harness.md) | Drive an ALOHA Tracer 2 with a mobile base, lift, two arms and two grippers. Try [50 tasks](docs/robot-tasks.md), from precise placement to simultaneous cooking in two pans. | Contact history, temperature, serving order and sustained final state. Timing is scored separately. |
| [Assisted tasks](docs/tasks.md) | Run a guided cut, a 28-piece skillet recipe or kitchen cleanup. | Material fracture, cooking and seasoning, or appliance state and water balance. |
| [Interactive kitchen](apps/kitchen/README.md) | Explore Kitchen 01, pick up groceries and operate appliances without a robot. | Explore contacts, cloth, water and heat by hand. |

**20 cooking, 15 preparation, 10 cleanup and 5 pick-and-place episodes.** The [task catalogue](docs/robot-tasks.md) describes the families and their variations. A private fixture tests physical feasibility with forces and drives. The robot interface exposes six methods and no appliance commands. Autonomous task completion remains an open evaluation.

Use `robokitchen tasks --scene 01` to list a room or `robokitchen tasks 01/08` to inspect the two-pan challenge. The [ingredient review](docs/ingredients.md) tracks video coverage, temperature, moisture and synchronized sensor evidence by task ID.

[Release checks](docs/qualification.md) cover all 50 goals with private physical fixtures. Each kitchen also passed a short, paced 20 Hz robot check with one multimodal observation per second. These two measurements answer different questions. See the scorecard for per-task throughput, client lag and utensil tests.

## Quick start

Use Linux, Python 3.12, an RTX GPU and a working Isaac Sim Python environment. We tested Isaac Sim 6.0.1.0. Install the [Isaac Sim Python packages](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) first and complete NVIDIA's license setup. The native solvers use a C++17 compiler and Eigen 3. The videos use FFmpeg with libx264, DejaVu and WenQuanYi Zen Hei.

```sh
git clone https://github.com/JamesCai23/RoboKitchen.git
cd RoboKitchen
# In your Isaac Sim environment, on Ubuntu
sudo apt-get install g++ libeigen3-dev ffmpeg fonts-dejavu-core fonts-wqy-zenhei
python -m pip install -e '.[data,live]'
hf auth login
robokitchen fetch
robokitchen verify --usd
```

Use a Hugging Face account with dataset access. The default download is `~/.cache/robokitchen/<revision>`. For an existing copy, set `ROBOKITCHEN_ASSETS` to the directory containing `manifest.json`. The CLI checks the pinned manifest and payload hashes. Use `GPU` to select an available physical GPU, default 0.

```sh
robokitchen tasks --check
robokitchen tasks --scene kitchen_03 --category cook
robokitchen tasks poach_scallop
robokitchen run slice_zucchini --video
```

The last command runs the guided cut, scores it and saves `evaluation.json` and `cut.mp4` in `runs/slice_zucchini/`. Use a fresh output directory for each repeat. The [robot walkthrough](docs/harness.md) starts with an isolated script and covers the optional Codex and Claude Code adapters. Provider calls require explicit backend selection.

## Real2Sim pipeline

### Scene Real2Sim from a robot demonstration

We used the π₁ video to reconstruct the layout, props, robot motion and camera path in [Kitchen 01](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/e9b755eb35ff4cffeb06d8ec42eae2df8e06c41b/scenes/kitchen_01). The interactive USD scene starts with empty pans and movable groceries. A separate 1,079-frame replay preserves the edited take. Robot episodes reuse the ALOHA Tracer 2 link library and simulate new contacts.

### Task Real2Sim from a recipe and cooking video

[Skillet Zucchini and Mushrooms](https://diethood.com/skillet-zucchini-mushrooms/) supplied the cooking reference. Its 46-second edit skips long intervals. We mapped [visible events](src/robokitchen/demos/skillet_mix/footage.yaml) to an [830-second simulated recipe](src/robokitchen/demos/skillet_mix/recipe.yaml) and scored all 16 zucchini pieces and 12 mushrooms individually. The recipe uses assisted transfers. The [task format](https://github.com/xlang-ai/RoboWild/tree/369116eb3d5c2434f3b7bd83507a69b80be58fd7/source/robowild/robowild/tasks/robowild/01-01) follows RoboWild.

## Omni-modal simulation and cooking behavior

In Kitchens 02–05 a robot can pick up a raw portion, preheat a vessel, regulate a simmer or sear, switch off and transfer the food to a serving location. The physical control moves a dial. Cookware alignment determines power transfer. Food contact heats the surface, the core lags behind, and water absorbs latent heat. A browned face can hide an underheated centre. These twelve portion models are rigid with estimated thermal parameters. The guided cut, local material deformation and multi-piece skillet have dedicated implementations in Kitchen 01.

### Kitchen 01 and the assisted recipe

PhysX supplies motion and contacts. Heat, moisture, oil and seasoning evolve over time and affect softening, browning and charring. The skillet film uses the resulting states to drive appearance and spatial sound. Portions have rigid collision hulls and local material deformation. The guided cut creates separate fragments.

Robot observations include RGB and measured joint positions. Cooking tasks enable both thermal and audio streams automatically. Use `--thermal` for aligned temperature images of visible pans and modeled food. Use `--audio` for time-stamped stereo WAV windows from a moving listener. In `split_zucchini`, the robot, blade, board and two foods on the same skillet share a kitchen and clock. The 28-piece assisted recipe still has a dedicated runtime. Parameters are estimates pending physical calibration. See [limits and measurements](docs/validation.md) and [real-time checks](docs/realtime.md).

RoboKitchen uses the coding-agent runners, robot SDK and capability gateway from [RoboWild-Harness](https://github.com/xlang-ai/RoboWild-Harness/tree/aa8bb010d17b5aebbde761bf6187a09f91f977f6). The [harness guide](docs/harness.md) explains the action boundary, instruction formats and local measurements.

## Developing RoboKitchen

Use [the RoboKitchen development skill](.agents/skills/robokitchen-dev/SKILL.md) for agent-assisted changes. It includes [regression checks](.agents/skills/robokitchen-dev/references/iteration.md), [the asset contract](.agents/skills/robokitchen-dev/references/dataset.md) and [paired releases](.agents/skills/robokitchen-dev/references/release.md). From this checkout run `python tools/release.py code` to check the GitHub file boundary. Run `robokitchen verify --integrated --out runs/integrated` to exercise the guided knife and heated skillet in one live room.
