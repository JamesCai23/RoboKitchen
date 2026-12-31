<p align="center">
  <img src="./robokitchen_banner.svg" width="100%" alt="RoboKitchen">
</p>

<p align="center">
  <a href="./tasks/"><strong>Browse all 80 tasks</strong></a> ·
  <a href="https://huggingface.co/datasets/JamesCai678/RoboKitchen"><strong>Scenes and assets</strong></a> ·
  <a href="./docs/evaluation.md"><strong>Evaluation</strong></a>
</p>

RoboKitchen is a simulation benchmark for robots cooking and working in kitchens. The [task directory](tasks/) contains **50 recipes and 30 kitchen operations** across ten kitchens. Each task has a written goal, an initial state, a matching OpenUSD scene and physical success criteria.

| Task | What the robot does |
| --- | --- |
| [01C3 · Garlic butter shrimp](tasks/01C3/) | Devein 14 raw shrimp, marinate, sear and serve with lemon. |
| [06M · Two temperatures](tasks/06M/) | Heat two vessels to 80 °C and 52 °C, turn off both zones and hold both targets on trivets. |
| [07C1 · Thin pancake](tasks/07C1/) | Mix the batter, turn one pancake, measure the leftover batter and plate the pancake. |

## Quick start

The catalog works on CPU without downloading assets. Use Python 3.12.

```sh
git clone https://github.com/JamesCai23/RoboKitchen.git
cd RoboKitchen
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,usd]'
robokitchen tasks --check
robokitchen prompt 01C3 --mode live
robokitchen tasks 06M --text
```

Run `robokitchen tasks` for the complete list. The [task pages](tasks/) and CLI use the same definitions.

## Open a scene

Sign in to [Hugging Face](https://huggingface.co/datasets/JamesCai678/RoboKitchen) if required. Use `robokitchen fetch` to download the matching revision, or set `ROBOKITCHEN_ASSETS` to the root of an existing copy.

```python
from pxr import Usd
from robokitchen.en26.catalog import reset_path

stage = Usd.Stage.Open(str(reset_path("01C3")))
print(stage.GetDefaultPrim().GetPath())
```

## Run conditions

Agents can review the task for up to **10 minutes**. Control ends at **3 hours of simulation time** or **4 hours of wall time**, whichever comes first. Live keeps cooking during reasoning. Paused freezes physics during reasoning and non-motion calls.

The [evaluator](src/robokitchen/en26/task_judge.py) scores measured physical events and the released result. An interactive run needs an instrumented Isaac Sim host and the approved clip for video conditions. This repository includes task definitions, control interfaces and judges. The [dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen) supplies reset scenes, robots and models. See the [evaluation guide](docs/evaluation.md) for the host boundary and sensor settings.
