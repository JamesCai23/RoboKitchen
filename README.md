<p align="center">
  <img src="./robokitchen_banner.svg" width="100%" alt="RoboKitchen — an omni-modal simulation gym for kitchen robotics">
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="docs/en26.md#selected-tasks"><strong>80 tasks</strong></a> ·
  <a href="https://huggingface.co/datasets/JamesCai678/RoboKitchen"><strong>Hugging Face dataset</strong></a> ·
  <a href="https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/assets/library/README.md"><strong>Model library</strong></a> ·
  <a href="docs/en26.md#experiment-protocol"><strong>Evaluation</strong></a>
</p>

**RoboKitchen** is a simulation benchmark for robots that cook and work in kitchens. The EN26 suite pairs **50 recipes and 30 kitchen operations** with OpenUSD starting scenes in ten kitchens. An agent can use RGB, proprioception, temperature and stereo sound to decide when to act.

| Try a task | What the robot has to do | OpenUSD scene |
| --- | --- | --- |
| [01C3 · Garlic butter shrimp](src/robokitchen/en26/tasks/01C3/instructions.json) | Start with 14 raw shrimp, remove the veins, marinate, sear and serve with lemon. | [Kitchen 01](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/scenes/en26/01C3/scene.usda) |
| [06M · Two temperatures](src/robokitchen/en26/tasks/06M/instructions.json) | Bring two vessels to 80 °C and 52 °C. Hold both within ±3 °C on their trivets for five seconds. | [Kitchen 06](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/scenes/en26/06M/scene.usda) |
| [07C1 · Thin pancake](src/robokitchen/en26/tasks/07C1/instructions.json) | Mix the batter, cook both sides of one pancake and measure what remains. | [Kitchen 07](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/scenes/en26/07C1/scene.usda) |

## Quick start

### 1. Read a task

Use Python 3.12. The catalog and instructions work before you download any assets.

```sh
git clone https://github.com/JamesCai23/RoboKitchen.git
cd RoboKitchen
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,usd]'

robokitchen-en26 --catalog --check
robokitchen-en26 --catalog --task 01C3 --text
robokitchen-en26 --catalog --task 06M --mode paused
```

The check lists 80 tasks, 160 task–clock combinations and 571 ingredient quantities. The next two commands show a recipe and a task with its control settings. `robokitchen-en` is an alias for `robokitchen-en26`.

### 2. Get the matching assets

Sign in with a Hugging Face account that has access to the [dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen). The fetch command downloads the revision pinned by this checkout into `~/.cache/robokitchen/<revision>`.

```sh
hf auth login
robokitchen fetch
```

Already have the matching snapshot? Set `ROBOKITCHEN_ASSETS` to the directory containing `manifest.json`. Keep its layout intact so OpenUSD can resolve the shared layers.

### 3. Open a scene

```python
from pxr import Usd
from robokitchen.en26.catalog import instructions, reset_path

print(instructions("01C3")["start"])
stage = Usd.Stage.Open(str(reset_path("01C3")))
print(stage.GetDefaultPrim().GetPath())  # /World
```

Browse [all 80 starting scenes](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/scenes/en26/README.md), [699 reusable models](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/assets/library/README.md) and [material previews](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/materials/en26/README.md). The loader resolves stable object IDs across the original and grouped directory layouts.

```python
from robokitchen.data import asset_path

trivet = asset_path("assets/en_06m_rust80/model.usdc")
print(trivet)
```

For direct filesystem access, use `models[id]` in the [library index](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/dac3205f5779f4bb399a734ca36f7c94a0ac94ec/assets/library/index.json) as a directory relative to the dataset root.

## Evaluation

After up to five minutes of preparation, each trial has one wall-clock budget of **one or two hours**. In **Live**, cooking continues while the agent reasons. In **Paused**, reasoning and non-motion tools freeze the simulation. Motion, explicit waits and the final unassisted hold run at 1× in both modes.

The evaluator checks physical measurements, required operations and the final state. **Success** is binary. **Progress** is a separate offline diagnostic. See the [protocol and task list](docs/en26.md) for budgets, observation settings and timing coverage.

## What the release includes

GitHub contains the EN26 task instructions, configurations and evaluation code. Hugging Face provides the starting scenes, shared kitchens, robots and objects. An interactive EN26 trial also requires an instrumented simulator host and, for video conditions, access to the approved reference clips. The release excludes private recordings and model traces.

For separate interactive examples, see the [Isaac Sim kitchen viewer](apps/kitchen/README.md) and [robot control guide](docs/harness.md).
