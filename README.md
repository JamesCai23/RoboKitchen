# RoboKitchen

**Omni-modal Simulation Gym for Robotics from Kitchen.**   

[Kitchen assets](https://huggingface.co/datasets/JamesCai678/RoboKitchen) · [Interactive viewer](apps/kitchen/README.md) · [Robot tasks](docs/tasks.md) · [Video guide](docs/video.md) · [Validation](docs/validation.md)

```
Why Kitchen ? 
- Real-time. Cooking is a time-sensitive task. Agents must follow time constraints and handling emerging events.
- Unique and hard to simulate. Thermal / Mechanical / Chemical changes influence the scene. Existing robotics benchmarks lack fine grained modeling of ingredients, cooking utensils and non-mechanical behaviors, making realistic and demanding kitchen environments unexplored.
- Important for household robots. 
```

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
robokitchen tasks
robokitchen run slice_zucchini --video
```

This runs the assisted reference policy, evaluates the recorded episode and writes `evaluation.json` and `cut.mp4` under `runs/slice_zucchini/`. Use a fresh `--out` for each repeat. Pass `--policy my_policy:act` to run a local Python controller. The current interface exposes tool and appliance commands. Arm planning and grasping remain separate work.

| Task | Instruction | What counts as success |
| --- | --- | --- |
| [slice_zucchini](src/robokitchen/tasks/slice_zucchini) | Cut a supported sample in two and release the knife. | One material split, bounded load, release and conservation checks. |
| [skillet_mix](src/robokitchen/tasks/skillet_mix) | Sauté zucchini and mushrooms, season, plate and shut off the burner. | All 28 pieces seasoned and served, tool contact, heat off and at least two thirds of each ingredient in the target band. |
| [clean_kitchen](src/robokitchen/tasks/clean_kitchen) | Turn off the stove and tap, drain the sink and close both refrigerator doors. | Verify measured power, flow, water balance and door angles over the final second. No spills at any time. |

See [real-time checks](docs/realtime.md) for the loaded tote benchmark, simulated policy delays and wall-clock evaluation.

GitHub hosts the simulator, policies, evaluators and video tools. The Hugging Face dataset contains the ready-to-load scene, assets, materials, robot model and π₁ replay.

## Scene Real2Sim from a robot video demo
- Photorealistic Real2Sim from unlabeled and no-camera video was impossible. Now with frontier models, agentic system could build a wonderful scene from scratch.

**Example: The π₁ demo supplies the room layout, prop placement, robot motion and camera reference.**
We build [Kitchen 01](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/d8887ef079334bd830a1a3343e19deecdb854737/scenes/kitchen_01) from the π₁ demo, which includes an interactive USD scene and the original 1,079-frame simulation replay. The [viewer](apps/kitchen/README.md) starts with empty pans, movable groceries and no robot. Its session layer leaves the recorded take intact.

## Task Real2Sim from a recipe or cooking video
- RL environments or trustworthy evaluation for robotics needs scene + tasks.
- We introduce `omni-sim` to support **visual + mechanical + thermal + audistic simulation** and build tasks from real-life cooking videos.

**Example: [Skillet Zucchini and Mushrooms](https://diethood.com/skillet-zucchini-mushrooms/) supplies a separate cooking demonstration.**
We map [observed events](src/robokitchen/tasks/skillet_mix/footage.yaml) to a [recipe](src/robokitchen/tasks/skillet_mix/recipe.yaml) with ingredient amounts, timing and heat targets. The 46-second edit skips cooking time. The simulated recipe spans 830 seconds. Each task pairs its instruction and initial state with an evaluator, following the [RoboWild task format](https://github.com/xlang-ai/RoboWild/tree/369116eb3d5c2434f3b7bd83507a69b80be58fd7/source/robowild/robowild/tasks/robowild/01-01).

## Omni-sim and cooking behavior

PhysX supplies motion and contacts. The cooking solvers update heat, moisture, oil, seasoning, softening, browning and charring over time. Contact, evaporation and appliance state drive visual changes and spatial audio. The skillet video combines saved states, rendered frames and synthesized sound.

The 28 portions use rigid collision hulls with local material deformation. The guided knife task creates new fragments. In-pan fracture, individual spice grains and physical grasp-and-serve actions are outside the current model. Material and cooking parameters are estimates. See [measurements and limitations](docs/validation.md).
