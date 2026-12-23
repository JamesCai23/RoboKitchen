<div align="center">

<img src="robokitchen_banner.svg" width="82%" alt="RoboKitchen: An Omni-Modal Simulation Gym for Kitchen Robotics">

<br/>

[![Hugging Face Dataset](https://img.shields.io/badge/🤗_Dataset-RoboKitchen-yellow)](https://huggingface.co/datasets/JamesCai678/RoboKitchen)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-6.0.1.0-76B900.svg)](https://docs.isaacsim.omniverse.nvidia.com/)

[Kitchen Assets](https://huggingface.co/datasets/JamesCai678/RoboKitchen) · [Interactive Viewer](apps/kitchen/README.md) · [Robot Tasks](docs/tasks.md) · [Video Guide](docs/video.md) · [Validation](docs/validation.md) · [Real-Time Checks](docs/realtime.md)

</div>

## Why Kitchen?

- **Real-time & time-sensitive:** Cooking imposes strict temporal constraints. Agents must act under wall-clock deadlines and respond to emergent events as they unfold.
- **Inherently omni-modal:** Judging doneness, heat, and tool contact requires coupled **visual, acoustic, thermal, and mechanical** feedback—making kitchens a natural testbed beyond vision-only robotics.
- **Hard-to-simulate multi-physics:** Thermal, mechanical, and chemical state transitions continuously reshape the scene. Existing benchmarks rarely model fine-grained ingredients, utensils, or non-mechanical dynamics.
- **Core household milestone:** Reliable manipulation and multi-step cooking are foundational capabilities for general-purpose household robots.

> **Repository layout:** This GitHub repo hosts the simulator, policies, evaluators, and video utilities. The [Hugging Face dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen) hosts the ready-to-load USD scenes, 3D assets, materials, robot models, and $\pi_1$ replay.
---

## Quick Start

### Prerequisites

- **OS & Hardware:** Linux (Ubuntu tested) with an NVIDIA RTX GPU
- **Python & Simulator:** Python 3.12 and a working [Isaac Sim Python environment](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) with NVIDIA's license configured (tested on **Isaac Sim 6.0.1.0**)
- **System Dependencies:** A C++17 compiler and Eigen 3 (for native solvers); FFmpeg with `libx264`, DejaVu, and WenQuanYi Zen Hei fonts (for video rendering)

### 1. Install & Fetch Assets

```sh
git clone https://github.com/JamesCai23/RoboKitchen.git
cd RoboKitchen

# Inside your Isaac Sim environment (Ubuntu)
sudo apt-get install g++ libeigen3-dev ffmpeg fonts-dejavu-core fonts-wqy-zenhei
python -m pip install -e '.[data,live]'

# Authenticate and download assets
hf auth login
robokitchen fetch
robokitchen verify --usd
```

- **Dataset access:** Requires a Hugging Face account with access to the dataset. The CLI automatically verifies pinned manifest and payload hashes.
- **Asset cache:** Assets download to `~/.cache/robokitchen/<revision>` by default. To reuse an existing copy, set `ROBOKITCHEN_ASSETS` to the directory containing `manifest.json`.
- **GPU selection:** Set `GPU` to select an available physical GPU (defaults to `0`).

### 2. Run a Task

```sh
robokitchen tasks
robokitchen run slice_zucchini --video
```

This runs the assisted reference policy, evaluates the recorded episode, and writes `evaluation.json` and `cut.mp4` to `runs/slice_zucchini/`.

- Pass a fresh `--out` directory for each repeated run.
- Pass `--policy my_policy:act` to plug in a local Python controller.
- **Interface scope:** The current action interface exposes tool and appliance commands; arm motion planning and physical grasping remain separate work.

---

## Tasks

| Task | Instruction | Success Criteria |
| --- | --- | --- |
| [slice_zucchini](src/robokitchen/tasks/slice_zucchini) | Cut a supported sample in two and release the knife. | Single material split, bounded load, clean release, and mass conservation checks. |
| [skillet_mix](src/robokitchen/tasks/skillet_mix) | Sauté zucchini and mushrooms, season, plate, and shut off the burner. | All 28 pieces seasoned and plated, valid tool contact, burner off, and $\ge 2/3$ of each ingredient within the target doneness band. |
| [clean_kitchen](src/robokitchen/tasks/clean_kitchen) | Turn off the stove and tap, drain the sink, and close both refrigerator doors. | Verified power, flow, water balance, and door angles over the final second, with zero spills throughout. |

See [real-time checks](docs/realtime.md) for the loaded tote benchmark, simulated policy delays, and wall-clock evaluation.

---

## Real2Sim Pipeline

### 1. Scene Real2Sim from Robot Video Demos

Photorealistic Real2Sim from unlabeled, uncalibrated video was previously intractable. With frontier models, agentic pipelines can now reconstruct interactive, high-fidelity scenes from scratch.

- **Example ($\pi_1$ demo -> [Kitchen 01](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/d8887ef079334bd830a1a3343e19deecdb854737/scenes/kitchen_01)):** The $\pi_1$ video demo supplies the room layout, prop placement, robot motion, and camera reference. From it, we build **Kitchen 01**—an interactive USD scene paired with the original 1,079-frame simulation replay.
- **Interactive inspection:** The [viewer](apps/kitchen/README.md) opens with empty pans, movable groceries, and no robot, using a session layer that leaves the recorded take intact.

### 2. Task Real2Sim from Recipes & Cooking Videos

Trustworthy RL training and evaluation require both realistic scenes and grounded tasks. We introduce `omni-sim` to support **visual, mechanical, thermal, and acoustic simulation**, enabling tasks built directly from real-world cooking videos.

- **Example ([Skillet Zucchini and Mushrooms](https://diethood.com/skillet-zucchini-mushrooms/)):** We map [observed video events](src/robokitchen/tasks/skillet_mix/footage.yaml) to a structured [recipe](src/robokitchen/tasks/skillet_mix/recipe.yaml) specifying ingredient amounts, timing, and heat targets. While the edited 46-second clip skips passive cooking time, the simulated recipe spans the full 830 seconds.
- **Task format:** Each task pairs its instruction and initial state with a programmatic evaluator following the [RoboWild task format](https://github.com/xlang-ai/RoboWild/tree/369116eb3d5c2434f3b7bd83507a69b80be58fd7/source/robowild/robowild/tasks/robowild/01-01).

---

## Omni-Sim & Cooking Physics

### Simulation Architecture

- **Mechanics & contacts:** Powered by PhysX.
- **Cooking solvers:** Track heat transfer, moisture, oil, seasoning, softening, browning, and charring over time.
- **Multi-modal rendering:** Contact events, evaporation, and appliance states drive both visual appearance changes and spatial audio. The skillet video combines saved simulation states, rendered frames, and synthesized sound.
