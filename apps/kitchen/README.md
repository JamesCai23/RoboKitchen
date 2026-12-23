# Live kitchen

The viewer streams 1152 × 648 RTX frames from a shared Isaac Sim session. It opens the versioned kitchen in an anonymous USD session layer, hides the recorded robot and actuators, releases the recorded drives and keeps joint limits. Interactive handles and valves have their own controls. It uses GPU dynamics and a cloth preset tuned for an interactive frame budget. It leaves the dataset and π₁ replay unchanged.

## Run locally

Use the repository checkout and the Isaac Sim Python environment described in the [main guide](../../README.md). Install the extra dependencies with `python -m pip install -e '.[live,data]'`, accept the applicable Isaac Sim license and fetch the dataset first. Set GPU to an available host device index. The launch guard shares a lock with the offline tasks. The second command runs in another terminal with the same environment.

```sh
GPU=0 python apps/kitchen/supervisor.py sim
python apps/kitchen/supervisor.py web
```

The default viewer listens on a mode-restricted Unix socket inside `/dev/shm/rk-$UID`. To view it over a private SSH connection, replace USER, HOST and REMOTE_UID with the simulation account details. Run on your own workstation and visit http://127.0.0.1:8989.

```sh
ssh -N -L 127.0.0.1:8989:/dev/shm/rk-REMOTE_UID/live.sock USER@HOST
```

Keep this trusted socket private. Do not publish it to the Internet. An operator can install a separate authenticated access adapter via RK_ACCESS_DIR. Its `access.listeners(root,local)` must return distinct private and authenticated Unix socket paths and an aiohttp middleware that checks the bound socket, identity, issuer, audience, expiry, host and origin. The web session closes when the authenticated expires timestamp is reached. Credentials and deployment adapters stay on the host. The optional RK_FONT_DIR serves outfit.woff2 and dmmono.woff2. System fonts are the fallback.

## Operate

* **Stove** starts with an empty skillet and wok on the two front burners. Click a gas knob or drag it right or up to raise the flame. On the fascia the two left knobs operate the left pair and the last two operate the right pair. The extra oven knob does not operate a gas ring. Alternatively press a burner button, then adjust Flame. Press it again to close it, or choose All off. Power and the two mean metal temperatures come from the simulation.
* **Sink** lets you click or drag the small lever beside the spout. Water on and the flow slider also control it. Plug sink closes the drain. Drain sink reopens it. The outlet follows the faucet. The readouts show litres per minute and water stored in the basin.
* **Fridge** gives separate buttons for the lower and upper doors. Pulling a door by hand releases its motor assist. Bottles and packages are independent bodies. Drag the items themselves or pull a crisper.
* **More** includes Freezer, Pantry, Prep and Glass door. Open the freezer before inspecting it closely. In Glass door, drag the brass pull to the right.
* Room, Drawers and Table offer wider or lower views. WASD flies relative to the camera, Q and E lower and raise it. Hold Shift to move faster.
* In **Table**, set the force limit to 70 N. Left-drag the middle of the hanging loop. Look for **tote handles** in the selection overlay. Move up about a third of the screen over 1.5 simulated seconds, hold for a second, then lower before releasing. Allow more time at low frame rates. Either loop actuates both handles together. Picking a fabric panel instead selects **tote insert** and pulls at a shared shoulder point. The default 24 N is insufficient for a steady lift of the full bag. See the [load tests](../../docs/tote.md).
* Right drag rotates the camera. Left drag applies a damped spring at a raycast hit on a dynamic rigid body. Look mode swaps the buttons. Scroll to fly. While holding a handle, scroll up to pull and down to push. On touch screens use pinch for depth.
* The slider caps force at 1–80 N. A second mass-dependent cap protects light objects. The overlay shows applied force and distance traveled by the grab point. Space pauses, F enters fullscreen. Reset reloads the scene for everyone.
* A single viewer controls the shared view at a time. Control becomes available after four seconds of inactivity or on disconnect. Missing drag and key updates expire after about 0.65 seconds.
* The worker integrates at 60 Hz with 120 Hz physics substeps. It targets 15 display frames per second and keeps outstanding physics steps when the display falls behind. Set `RK_DISPLAY_HZ=20` to test faster display, or `RK_IDLE_TOTE=0` for continuous cloth. See [timing and wake checks](../../docs/realtime.md). A few seconds without viewers pauses updates. After another 300 seconds the worker exits and releases its memory and the shared lock. The next viewer starts a fresh session. RK_IDLE_SECONDS configures this delay.

The camera flies freely within a bounded volume and can pass through scene geometry. The loaded tote has a moving 180 g insert. A few stitched seam and base points follow it. The panels and handles use cloth during interaction. A settled bag retains its last shape until contact or a pick wakes the rig. Picking the fabric moves the reinforcement through a force at the sole. The constrained seams limit compression. Static architectural surfaces and appliance fixtures stay fixed. The dishwasher panel, electrical outlets and kettle markings are visual details. Independent handle pinching, recipe control, food fracture and sound are outside this viewer.

## Runtime and verification

The live solver reads actual joint angles after PhysX integration. A stuck knob cannot light a gas ring from a requested target alone. A reduced combustion model supplies energy to the pan grids using the measured pan positions and orientations. Flame geometry is a display of the solver state. Water uses airborne parcels and a depth field, including outflow and overflow. It does not resolve arbitrary objects intercepting the stream or filling a held cup. The turner retains its broad contact envelope across the visual slots. Opening a USD in isolation loads the geometry and joints. Use this runtime for appliance effects.

Run the native probe with the viewer idle. It uses the same workload guard and a separate scene session. It writes JPEG views and an acceptance report to RK_REPORT. It does not need a browser.

```sh
GPU=0 RK_REPORT="$PWD/runs/kitchen-probe" python apps/kitchen/supervisor.py probe
```
