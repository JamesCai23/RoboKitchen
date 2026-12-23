# RoboKitchen

Explore a reconstructed kitchen, replay the 45-second π₁ scene with its recorded camera, or cook zucchini and mushrooms in a live skillet. The cooking task follows [Skillet Zucchini and Mushrooms by Katerina Petrovska](https://diethood.com/skillet-zucchini-mushrooms/). The π₁ clip supplies the room and the original replay. The cooking reference is a separate edited demonstration.

[Versioned assets](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/8546ad74a20e068f5ef137beb36abdf785423a5b) · [Recipe and timings](src/robokitchen/tasks/skillet_mix/task.yaml) · [Observed video events](src/robokitchen/tasks/skillet_mix/footage.yaml) · [Evaluation](docs/validation.md)

## Start on CPU

Use Linux with Python 3.12 and a C++17 compiler. A first launch compiles the air solver into the user cache. The optional finite-strain lattice kernel also needs Eigen 3 headers. No compilation writes into the package.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cpu,data,test,review]'
hf auth login
robokitchen fetch
robokitchen verify --usd
robokitchen replay
robokitchen smoke --backend mujoco
python -m pytest -q
```

The dataset is access-controlled. Use a Hugging Face account that can read it. The default location is `~/.cache/robokitchen/<revision>`. For an existing download, set `ROBOKITCHEN_ASSETS` to the directory containing `manifest.json` before starting Python. Fetch and verify pin both the revision and the manifest digest. Verification checks all payload files. The extra USD check opens layers and rejects unresolved references and dependencies outside the dataset. No USD, URDF, texture, capture, solver data archive or video is stored in Git.

## Isaac Sim

Use a Linux Python environment with a working Isaac Sim installation. Tested with Isaac Sim 6.0.1.0 and Python 3.12. Install this package with `python -m pip install -e '.[data,review]'` in that environment. The data directory can be shared across environments. The CLI uses a single-device Kit process, CPU PhysX, a per-user lock and a Linux memory, disk and GPU monitor. Choose a free physical GPU with the GPU environment variable. The launcher uses device zero by default.

```sh
robokitchen smoke
robokitchen cook --out runs/service
robokitchen review runs/service
robokitchen film runs/service --preview
robokitchen film runs/service
robokitchen cut --out runs/cut
robokitchen render 0 539 1078 --out runs/pi1
```

Film captures one still per shot with `--preview`. The full command encodes `cook.mp4` with a stereo track and a shot table. It needs FFmpeg, DejaVu Sans Mono and WenQuanYi Zen Hei on Linux. Measurements are recorded during cooking. Film reads them offline. For a fixed-schedule control use `robokitchen cook --baseline --out runs/control`. Use different output folders for each trial. `review` checks the episode ledgers, prints recipe readiness separately and runs FCL on selected saved PhysX poses. MuJoCo is a reduced comparison backend without native contact patches.

## Interactive kitchen

The [live viewer](apps/kitchen/README.md) launches a robot-free Isaac Sim camera with spring forces, mobile controls and ten camera views. Start with empty pans, turn the four gas rings on independently, fill or drain the sink, and move the groceries in both refrigerator compartments. See the [scene builder](tools/kitchen/README.md) for the asset layout and product references. The runtime and viewer stay in this repository. Meshes, textures, USD layers and archival footage stay on Hugging Face.

## Scene and policy API

* Open `scenes/kitchen_01/scene.usda` in Isaac Sim for the layered interactive kitchen. Python owns room and food evolution. A skillet rollout mounts a session-only local physics scene containing the source skillet, turner, portions and serving vessel. Room state stays bound to the kitchen.
* Open `scenes/kitchen_01/pi1/playback.usdc`, choose `/World/director` and scrub frame 0 through 1078. Physics is disabled for the recorded bodies. `robokitchen replay` prints the camera and archived simulation video paths. `render` captures selected frames with RTX. The alternate playback is adjacent. The original PI source video is excluded.
* Ingredient meshes, appearance, estimated internal tissue volumes and photo provenance live in `assets/<ingredient>/`. Cookware mass and geometry come from the stage and the material tables. The archived ALOHA URDF requires its own ROS mesh dependencies. The USD replay uses its packaged visual link library.

```python
from robokitchen.tasks.skillet_mix.task import Task
from robokitchen.tasks.skillet_mix.service import Service

with Task(backend="mujoco") as env:
    service = Service()
    for tick in range(260):
        env.step(service.command(env))
    observation = env.observe()
    print(observation["t"], observation["core_C"])
```

The feedback controller uses the simulator's tissue and coating estimates. Its command method can transfer eligible cohorts directly via the motion backend. Each transfer releases bodies above the target and lets them settle. Use `env.expert()` for the scheduled control or submit an `Action` to `step` for your own policy. No robot arm performs these transfers.

| Code in src/robokitchen | Responsibility |
| --- | --- |
| core, scenes | World, clock, state, events and kitchen binding |
| backends | MuJoCo and Isaac Sim motion, contact readback and session layers |
| materials, solvers | Food profiles, energy, atmosphere, liquid film, deformation and fracture |
| behaviors | Appliance models, exchanges, food response and transfers |
| tasks | Recipe, service policy, hot-cut trials and recording |
| renderers | Spatial audio, trace-driven cookware rendering and recorded-camera playback |
| evaluation | Conservation, contact and outcome checks |

The full skillet uses 28 rigid bodies with local tissue response. Its collision hulls stay fixed during each episode. The separate hot-cut task uses live fragment creation with heated and cold material controls. Arbitrary fracture inside the 28-body task remains outside the current implementation. Ingredients and thermal coefficients are modeled estimates. Water and oil are thin films. Onion, herbs and seasonings contribute inventory rather than separate resolved bodies. Real-time factors exclude Kit startup and offline rendering.

## Inspect a recording or another USD scene

```sh
robokitchen review runs/service --visible
robokitchen film-cut runs/cut
robokitchen-geometry --scene /path/to/scene.usda --out runs/geometry --mode both --times 0
robokitchen-geometry --scene /path/to/scene.usda --out runs/geometry --check
```

The first command recomputes ingredient counts from `pieces.csv`, checks the episode ledger, tests collision proxies at 702 recorded poses and inspects the actual deformed meal meshes in each shot. See `clearance.json` and `visible.json`. The visible pass covers displayed food pairs and the turner. It measures the deepest sampled embedded vertex in either direction only where two triangle surfaces intersect. Mesh containment without a crossing, pan and serving bowl depths, self-intersections and motion between frames need separate checks.

The standalone geometry command works without the RoboKitchen dataset. Install the cpu and review extras. Give each audit a new output folder. It creates a browsable report with prim pairs and timestamps, records unsupported schemas, and hashes the stage and its source layers. The check command verifies evidence integrity. Read the actual status in `audit.json` or use `--strict` during a scan. For animation, replace `--times 0` with `--start 0 --end 60 --step 0.5 --knots`. Limit a costly scan with `--focus '/World/Tool/*'`. To inspect nonincident triangles within visible meshes, choose `--mode render --self-crossings`. Sampled geometry cannot prove continuous clearance.
