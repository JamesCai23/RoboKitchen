# English kitchen tasks

[All 80 tasks](english-tasks.md) span ten kitchens. Each has five recipes and three kitchen operations. The operations include preparation, appliance use, portioning, cleaning and service. The reference controllers apply forces to utensils and ingredients. They provide assisted trajectories. They do not establish autonomous robot performance.

This candidate is under review. Its 80 task packages define 81 physical interventions, with two independent heat errors for the four salmon fillets. Counts describe the test design. A missing step, a diagnostic run, an interrupted trajectory or a partial batch cannot qualify a recipe.

## Install and inspect

Use the [project setup](../README.md#quick-start) with an authorized data account. Use a fresh cache when changing data revisions.

```sh
python -m pip install -e '.[data,live,test]'
robokitchen fetch
robokitchen verify --usd
robokitchen-en check
robokitchen-en list --kitchen 03
robokitchen-en show 03C4 --recipe
python -m robokitchen.english.cook.worker --keys 01C1 03C4 07C1 --check-only
```

The [pinned dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/6e01beb6c121cb3f59d7818a1535ca451759d428) checks manifest SHA-256 `808867fd2aff04d4cfb5aeb8dd619cb9ac23c41c51700044db541119afb9887d`. The payload has 1,661 inventoried files. Set `ROBOKITCHEN_ASSETS` to its root when using a separate copy. Run `robokitchen-en check --assets "$ROBOKITCHEN_ASSETS"` to check every file and the task references.

English IDs have a stable numeric alias. In each kitchen, `16` through `20` map to `C1` through `C5`, and `21`, `22`, `23` map to `P`, `M`, `E`. The earlier robot IDs and the optional meal suite retain their original meanings. In particular, the previous CPU service fixtures and the English operations use separate registries. Keep the edition with each result. The original robot action schema is unchanged.

## What to measure

Each recipe specifies ingredients, ordered changes to the food and a service condition. For scrambled eggs, assess the butter, the pour, successive folds, moist curds and transfer. A browned pancake still needs two cooked surfaces, the full batch and the prescribed finish. For salmon, separate the interior, surface, fork response and four intact servings. An opaque exterior can coexist with a cold centre. A cooked centre can coexist with excessive surface charring. These are simulated material states and carry no food safety guarantee.

Task instructions come from `robokitchen.english.catalog.instruction`. The recipe option adds quantities and cooking steps. Keep reset coordinates, score thresholds, negative prescriptions, trajectories and audit outputs in the evaluator process. Source cards cite Good Food pages. The recorded tutorials are private, and no clips are distributed here.

## Assisted trials

Use the Isaac Sim environment on an admitted GPU with `GPU` and `CUDA_VISIBLE_DEVICES` supplied by the host. Use one fresh output directory per trial. Keep outputs outside the checkout. Run both sides with identical code, installed data, starting state, camera configuration and scoring settings.

```sh
python -m robokitchen.english.cook.worker --keys 03C4 --out ../trials/salmon
python -m robokitchen.english.cook.worker --keys 03C4 --negative raw --out ../trials/salmon-early
python -m robokitchen.english.cook.worker --keys 03C4 --negative burnt --out ../trials/salmon-late
python -m robokitchen.english.ops --keys 06E --out ../trials/serve
python -m robokitchen.english.ops --keys 06E --negative --out ../trials/serve-five
robokitchen-en replay 03C4 ../trials/salmon/03C4 --sensors
robokitchen-en replay 06E ../trials/serve-five/06E --sensors
```

The cooking switch `raw` selects each recipe's primary intervention. It can shorten a heating or resting step, omit an addition or disrupt a critical action. For salmon, `burnt` selects an additional oven overrun. The operation switch `--negative` changes the action sequence. On the tortilla task it omits lifting the sixth tortilla before cleanup. A valid pair needs a successful baseline and a recorded change that causes its intended failure. Replaying altered observations tests the evaluator in isolation. Keep these results separate.

## Representation and limits

- Cooking uses 586 prototype IDs and 571 distinct models. Fifteen lightweight USD layers reference identical geometry by relative path. Keep the dataset together when copying it. Each ID retains its model path and metadata. The loader checks both the entry point and any shared geometry. The 100 operation assets describe reusable objects, while task-specific articulated assemblies and moving parts can require session geometry. Thirteen additional models provide movable cookware, utensils, dishes, jars and mills. Each reusable USD asset has a metric model and an adjacent metadata file. The background assemblies move as a unit.
- Cooking and handling rely on approximations such as coarse liquid parcels, fixed fracture seams and reduced heat models. Some controllers start with prepared ingredients or omit steps. Track missing ingredients and steps explicitly against the reference.
- The physics control clock runs at 20 Hz. Camera images are sparse. Thermal samples use simulated temperatures and a visibility mask. Stereo audio at 48 kHz is synthesized from simulated motion, contact and thermal activity. A completed recording still needs manual image, sound and synchronization review.
- Episode budgets are provisional envelopes for scripted trials. Recalibrate them from complete runs before ranking policies. No blanket certification of visual realism, contacts, recipe fidelity or negative coverage is implied.

For regression tests run `python -m pytest -q` with the pinned data. Run `python -m pytest -q src/robokitchen/english/recipe_policy src/robokitchen/english/operation_policy` for independent evaluator tests. For the previous code and dataset pair, see [the archived release source](https://github.com/JamesCai23/RoboKitchen/tree/cf4ce6b6b31b0be3bcff8931c58e92263e077c7a) and [the previous dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/5d80f62bd096d217762bec21c2911609552574ef).
