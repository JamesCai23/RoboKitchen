# RoboKitchen

**EN26 · en26-638** contains 80 task definitions across ten kitchens. The [task list](docs/en26.md) pairs 50 recipes and 30 kitchen operations with their selected OpenUSD starting scenes. The two English commands read the same catalog.

## Quick start

Use Python 3.12. Install the package from this checkout and inspect a complete task before downloading the assets.

```sh
python -m pip install -e '.[data,usd]'
robokitchen-en26 --catalog --check
robokitchen-en26 --task 01C3 --text
robokitchen-en26 --task 06M --mode paused
robokitchen fetch
```

Open the first shrimp preparation scene in Python.

```python
from pxr import Usd
from robokitchen.en26.catalog import instructions, reset_path

print(instructions("01C3")["start"])
stage = Usd.Stage.Open(str(reset_path("01C3")))
print(stage.GetDefaultPrim().GetPath())
```

The [pinned Hugging Face dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/b486587cffb55bd50506bc28951d77a811a1bb0d/scenes/en26) contains the 80 reset scenes, shared kitchen layers, material libraries and robot assets. Keep their relative paths intact. See [the protocol and task list](docs/en26.md), [robot controls](docs/harness.md) and [interactive kitchen viewer](apps/kitchen/README.md).

The package includes instructions, task configurations, measurement rules and the evaluation library. Running an interactive benchmark additionally requires the instrumented simulator and authorized reference media. A reset stage alone does not execute the cooking process. Private recordings, model traces and workstation-specific processes are excluded.
