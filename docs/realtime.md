# Timing and the interactive tote

## Run checks

Use a new output directory per run. The [setup instructions](../README.md) cover Isaac Sim and the pinned dataset.

```sh
robokitchen verify --realtime --out runs/tote-clock
robokitchen run clean_kitchen --timing realtime --out runs/cleanup-live
robokitchen run slice_zucchini --timing offline --out runs/cut-sync
robokitchen run slice_zucchini --timing latency --latency-ms 100 --out runs/cut-delay
robokitchen eval runs/cut-delay
```

The viewer and interactive cleanup use the complete kitchen. The skillet task uses its own pan-local PhysX scene and thermal solver. The assisted cutting task uses its own support and fracture fixture. The experimental split_zucchini robot task integrates three physical portions into Kitchen 01. See the [integration check](harness.md#guided-integration-check). These tests measure different workloads. The assisted timings below exclude a robot arm, vision model and network transport. See [robot timing](harness.md#measured-behavior) for the separate ALOHA Tracer 2 workload.

The public [pan clock check](robot-tasks.md#run-the-public-interface) uses the robot gateway with planning, lift motion, RGB, thermal and stereo audio. Keep its paced result separate from viewer throughput and unpaced feasibility controllers.

## Rest and wake

The interactive web worker, timed cleanup runs, robot episodes and the dedicated benchmark opt into adaptive cloth. The ordinary tote stress suite and archival replay retain their original settings. The worker advances the complete room for up to eight simulated seconds at startup or reset so the loaded bag can settle before starting the wall clock.

The gate checks insert pose, payload bounds, translation and rotation over a quiet window, nearby rigid bodies and active grabs. It only handles the original loaded tote on its table. The visible surface stays at its last simulated pose. The cloth simulation mesh, stitched attachments, strap masses and tension joints leave the solver together. The sole and all 27 grocery bodies retain their original dynamic and collision settings. PhysX decides whether those bodies go to sleep.

A pick on the bag or groceries restores the rig before computing the grip forces. The worker also checks for approaching rigid bodies, waking contents and external substep callbacks. The proximity check is a discrete box query. It cannot guarantee detection of arbitrary high-speed or teleported objects. Integrations applying forces outside the viewer should call `env.idle_tote.wake("external")` before applying loads when the optimization is enabled, or leave the default `Kitchen(app)` settings in place.

`verify --realtime` opens one loaded kitchen, turns on all four burners and the faucet, then measures RGB readbacks with full cloth and with a resting bag. It verifies continued water supply and pan heating. The handle test uses the viewer ray cast and a 70 N force limit. The report includes the lift trace, landing, drift, and individual grocery centers tested against the capped cloth at 20 Hz. Surface overlap between samples or at protruding corners can escape this test. The command saves three stills and `benchmark.json`. A successful run indicates functional checks passed. Inspect the per-batch deadlines and throughput separately.

## Display and control clocks

The [web worker](../apps/kitchen/worker.py) owns Kit, PhysX, USD and RGB readback on one thread. The 60 Hz integration loop retains time owed across slow frames and uses two physics substeps per tick. It serves the most recent display request and counts skipped requests. A separate worker receives copied image buffers and state snapshots, compresses JPEGs and atomically publishes frames. One waiting frame can be replaced. The header records display skips, compression queue drops, clock lag and request-to-JPEG duration. Asynchronous Replicator readback can return an older frame. These timestamps do not establish sensor exposure time or browser display age.

| Task mode | How commands reach the simulator |
| --- | --- |
| `offline` | Synchronous policy call and immediate action. Report unpaced throughput. |
| `latency` | Delay each response by the requested number of simulated milliseconds rounded up to control ticks. Policy compute cost remains in wall-time measurements. |
| `realtime` | Send detached observations to one policy thread while simulation continues. Each boundary consumes the latest completed response at most once. Slow inference can skip observations. No catch-up physics ticks are deleted. |

The default run without timing flags retains the synchronous task API. Use the same policy across comparisons. On missing responses the cleanup task leaves setpoints alone, the knife requests zero feed and force, and the skillet holds the last heat, tool and hood commands. Doses and transfers are never repeated by the hold action. Policies should check state before issuing a one-shot command. A skipped response can lose an event.

Timed skillet runs require a detached policy. The usual assisted batch service directly relocates portions in the live simulator. This example uses the recipe clock and observed mean pan temperature and has no assisted batch service. It can produce different cooking outcomes.

```sh
robokitchen run skillet_mix --timing realtime --policy robokitchen.demos.skillet_mix.runtime:recipe --out runs/pan-clock
```

## Interpret the report

`timing.json` records observation sampling, inference start and completion, dispatch, tick completion and pacing relative to the first policy sample. Startup and file export after the control loop are excluded. `eval` recomputes task success and timing separately. The task uses state observations. Observation-to-dispatch delay measures wall time from sampling to the control boundary, before physical response.

Following [RUABench §4.1](https://arxiv.org/html/2612.25287v1), the wall-clock check uses a peak lag below 500 ms and a mean lag below 250 ms. RoboKitchen additionally requires an overall real-time factor between 0.98 and 1.02. Only wall-paced runs receive a clock verdict. The benchmark also reports the number of control periods whose work exceeds the budget. A valid clock alone does not certify visual freshness, policy quality or task completion.

## Single-host measurements

One RTX A6000 with Isaac Sim 6.0.1, one 1152 × 648 view, four fully open burners and a fully open faucet. The short runs below are unpaced and include JPEG worker drain. The per-batch deadline ends at submission to the encoder.

| Cloth | Requested RGB Hz | Readbacks per wall second | RTF | Batches over budget |
| --- | ---: | ---: | ---: | ---: |
| Active | 20 | 8.50 | 0.425 | 50 / 50 |
| Resting | 20 | 19.15 | 0.958 | 48 / 80 |
| Resting | 15 | 15.88 | 1.059 | 7 / 60 |

The paced viewer delivered 14.90 JPEGs per second over a 60.34 s local interval with six skipped display slots and zero encoder drops. The simulation advanced 60.33 s. The camera switched between stove, sink and room. A separate 125 s cleanup run passed all five functional checks and the clock check at a 5 Hz state policy rate. A 60 Hz knife run cut successfully at 0.58× and failed the clock check. The first 13 s of a skillet recipe run with thermal, contact and audio updates reached 0.95× with a peak lag of 669 ms. No full-recipe real-time result is claimed.
