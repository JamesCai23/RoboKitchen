# Validation protocol

## 0.4 · Five kitchens

The [release scorecard](qualification.md) records the paired data pin, room checks, task-level physical feasibility and five separate robot clock trials. Use [the reproduction commands](robot-tasks.md#reproduce-the-checks) to test a single room or the full set. The earlier measurements below retain their original workload and data versions.

## Interactive tote · reinforced webbing

The [load protocol](tote.md) produced 31 Isaac Sim recordings across 23 conditions. A separate kitchen regression exercised 87 movable bodies and the appliances. The upper webbing averaged 348 mm after settling and 347 mm after that cycle.

| Test | Observations |
| --- | --- |
| Loaded rest, 60 s | Minimum rim P10 of 316 mm after settling. Removing the stitches and shoulder constraints reduced it to 104 mm and triggered local folding and collapse. |
| Squeeze, 25 N per side | Empty midsection width changed from 228 to 102 to 231 mm. With 3.724 kg of groceries and a longer 3 s hold it went from 235 to 149 to 243 mm. |
| Base pulse, 64.8 N | All three trials retained all 14 groups. The insert rose 52–53 mm (rounded). |
| Table panel drag, 24 N limit | Three trials retained the payload. Peak tilt was 0.18°. The short drag scarcely moved the base. |
| Table loop drag, 70 N limit | Three lifts with a shared payload and sole rise of 76–88 mm. All three settled upright. |
| Two-handle transport, 105 mm target | All three met the placement checks, including retention. Peak joint rise was 183–190 mm. Landing error ranged from 13.9 to 19.2 mm. |
| Stress controls | 24 N did not sustain a loaded lift. Unregulated pulls of 50 and 80 N for 1.5 s over-lifted the insert by reaching heights of 1.42 and 1.62 m above its start. These tests exercise failure modes outside normal use. |

These are observations from a small sample. Item-center checks do not certify full surface clearance. The live viewer uses an assisted two-handle pickup. The recorded robot does not perform this grasp.

## 0.3 · Archived instruction tasks and interactive kitchen

The [runtime dataset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/d8887ef079334bd830a1a3343e19deecdb854737) contains 161 files in its manifest. All 29 USD stages resolved within the package. The interactive scene opened with 5,553 prims and the π₁ replay retained all 1,079 frames.

| Check | Recorded evidence |
| --- | --- |
| [Preparation](../src/robokitchen/demos/slice_zucchini) | The guided stroke split at tick 28 with 410.12 mm² exposed and a 7.47 N split load. Zero feed and zero force left one body and failed the contact and split checks. |
| [Cleanup](../src/robokitchen/demos/clean_kitchen) | Supplied 395.44 mL, drained 378.15 mL, residual basin water 17.29 mL. Four burners off, tap off, both doors closed, no spills. The 24 s and 50 s development runs failed at 65.94 mL and 30.99 mL respectively. The 125 s task allows the last film of water to drain. All runs used the same 20 mL threshold. |
| [Cooking](../src/robokitchen/demos/skillet_mix) | Rescored two archived 830 s recordings. The feedback run passed with 15/16 and 12/12 ready. The earlier batch transfer control failed with 12/16 and 7/12. A separate new smoke test covered 260 steps. |
| [Original tote](../src/robokitchen/scenes/kitchen/tote.py) | The upper webbing averaged 343 mm above the bottom after settling and 340 mm after the appliance cycle. The camera picked the cloth. Six 60 Hz upward pulses at 64.8 N on its mobile insert moved the insert up 80 mm. A [separate load audit](tote.md) reproduced loss of contents despite a short lift. In three 64.8 N repeats, 7, 8 and 1 items ended outside. One of three default-limit viewer drags tipped the tote. |
| [Viewer probe](../apps/kitchen/probe.py) | 87 individual force responses including stacked items, 65 cold products retained after door cycling, four burners, pan temperatures, faucet, drain and reset passed together. |

These are observations from specific runs. GPU cloth dynamics can vary. The cooking result checks archived state with the new evaluator. It is independent of the guide's smoke test.

### Reproduction

Use the [main installation](../README.md) with `python -m pip install -e '.[review,test]'` for the full test and geometry suite. To run an offline geometry audit in a separate Python environment, install `.[usd,review]` there. Keep standalone usd-core out of the Isaac Sim environment.

```sh
python -m pytest -q
robokitchen verify --smoke
robokitchen verify --fracture
robokitchen eval runs/skillet_mix --geometry
robokitchen-geometry --scene /path/to/scene.usda --out runs/geometry --mode both --times 0
robokitchen-geometry --scene /path/to/scene.usda --out runs/geometry --check
```

The episode audit checks collision proxies and visible meshes at the saved poses. The standalone command needs no kitchen dataset. It creates a browsable report, records unsupported schemas and hashes source layers. Read `audit.json` for the result. The `--check` flag verifies report integrity. For animation use `--start 0 --end 60 --step 0.5 --knots` in place of `--times 0`. To inspect nonincident triangles of a single mesh, use `--mode render --self-crossings`. Sampling cannot exclude collisions between frames.

## Earlier interactive kitchen measurements

The previous interactive release used [dataset 8546ad7](https://huggingface.co/datasets/JamesCai678/RoboKitchen/tree/8546ad74a20e068f5ef137beb36abdf785423a5b). All 161 payload hashes and the manifest matched remote Git or LFS metadata. The manifest, scene entry and furnished layer were also downloaded and checked byte for byte. The 29 USD stages resolve within the package. The PI replay files are unchanged.

The [viewer probe](../apps/kitchen/README.md) opens a fresh Isaac Sim session with no robot and no food in the cookware. The results below describe a single run. The effect sizes are simulation outputs with uncalibrated mass, power, heating and flow parameters.

| Check | Measured result |
| --- | --- |
| Door retention | Both doors opened to 100.94 degrees and closed to under 0.1 degrees. The largest net shift of 65 stock items after cycling was 5.821 mm. |
| Independent movement | 87 rigid bodies responded to an upward force applied one at a time for three 60 Hz ticks. The first test used 18 N/kg. Nine responses under 1 mm were repeated at 45 N/kg. Both use a 24 N cap. Smallest final upward motion was 1.62 mm. |
| Heating | The front left burner delivered 869 W on the low command. Full settings reached about 2.03 kW per burner. The skillet and wok rose from 22 °C to 29.11 and 27.45 °C. The off command brought power back to zero. |
| Sink | Full flow reached 6.30 L/min. After the plug and drain sequence 603.65 mL supplied matched 200.13 mL drained plus 403.51 mL retained within rounding. Reset cleared the water. |
| Static geometry | 7,351 pair checks at time zero. The three geometry iterations yielded 61, 3 and 0 explicit intervals above 1 mm. The last audit still requires review of 884 surface-only intervals. Ten BasisCurves and the bag simulation mesh were skipped. This does not certify dynamic clearance. |

The native probe measures individual displacement, not successful extraction of every product from behind other objects. A separate 260-tick Isaac Sim skillet smoke test on the furnished scene returned all 260 readbacks, with a peak force of 0.192 N and no escaped food. The earlier whole-recipe validation below is independent of this viewer check.

## Original package and scene

The release test built a clean wheel, installed it in a separate directory and verified a download of revision `0d8c7b6b3c4578ecf710b32b86d3ffc2a2399af6`. All 124 payload entries and the manifest matched their SHA-256 digests. Every USD stage resolved within the dataset. The original asset migration was checked layer by layer by reversing the asset-path remap before comparison. The cooktop entry contains 4,783 prims. Each PI replay contains 4,446 prims. Both versions of the playback retain their authored samples. The original 1,079-frame simulation MP4 decodes to the end and matches the archive byte for byte. The robot-free interactive deployment is a separate session configuration.

The unit suite ran against the wheel in Linux with Python 3.12, USD 25.11, NumPy 2.5, SciPy 1.17, manifold3d 3.5, python-fcl 0.7, libigl 2.6 and trimesh 4.11. Native checks use Isaac Sim 6.0.1.0. The historical smoke tests ran the first 260 thermal ticks through loading and a turner stroke. A passing native smoke test requires a nonzero measured tool load, no escapes, and all 260 feedback samples. The separate hot-cut run exercises three foods under cold turner, hot turner and cold knife loads. It uses a prescribed stroke and live support forces. It does not test arm manipulation.

## Initial scene clearance

The same static frame was tested with `robokitchen-geometry --mode both --times 0 --tol-mm 1`. No pair exemptions were used.

| Revision | Explicit intervals over tolerance | Change |
| --- | ---: | --- |
| Migrated | 45 | Static render overlaps at the soffit, wall bracket, apple stem and can stack |
| First fit | 1 | Soffit flush to upper cabinet top, outlet moved, tab clearance, shortened apple stem |
| Released | 0 | Rolled the apple away from the zucchini, preserving the original stem geometry |

The released result is **review**. 4,010 shapes generated 6,982 narrow-phase tests. The report distinguishes 790 surface intersections with no conclusive depth, 347 touches and 11 unsupported BasisCurves. Intra-body construction details were out of scope. The static result provides no guarantee for continuous motion. Only the live kitchen uses this stronger sublayer. The PI replay still references the original base layer.

## Recipe and feedback

Use the same seed 43 and 830 s schedule for comparisons. PhysX uses 300 Hz with additional substeps during strokes and settling. The thermal clock is 20 Hz. The default controller uses hot-core and softening feedback for transfers. It estimates conduction and radiation across a shallow air gap, raises the pan target while mushroom cores are cool, and withdraws the turner when measured food resistance exceeds 1.15 N. The gap model assumes projected area, an effective 2 mm cutoff and a decaying view factor. Both sides of the transfer enter the energy ledger. These are design estimates without experimental calibration.

The recipe requires every piece delivered and seasoned, no escape, and at least two thirds of **each ingredient** in the interval [1.5, 2.5). Scores are continuous estimates derived from the food state. The policy never reads the final score. The dosages are scaled estimates. Portions can leave before the final broth and garnish. The recipe criterion checks salt, aroma and particulate uptake, without requiring every piece to receive every late addition.

The native fixed schedule yielded 8/16 zucchini and 8/12 mushrooms in band. Adding batch transfers alone yielded 12/16 and 7/12. That candidate is a failed control. Its 702 saved film frames had sampled visible depths up to 0.74 mm for food and 0.76 mm for the turner. A separate full episode witness reached 9.50 mm of PhysX proxy overlap at 743.54 s, outside the edit. This is why the runtime ledger, independent hull check and visible mesh audit are reported separately.

## Full feedback run

With the same seed and scoring interval the feedback controller served all 28 portions. The zucchini finished with 15 of 16 in band and one under. All 12 mushrooms were in band. Both groups met the seasoning test. Twenty-five pieces registered tool contact and none escaped. The controller withdrew 143 times and accounted for 4.65 kJ of shallow-gap heat transfer. Service moves batches to the plate by command. Nineteen pieces left before the final liquid addition. This acceptance test covers the simulated recipe. A physical robot would need its own serving controller.

The 830 s run took 815.6 s of wall time for 16,600 coupled ticks, 1.018× average. Median tick latency was 38.0 ms and p95 was 73.7 ms. Of these ticks 6,452 exceeded 50 ms. This throughput excludes the separate RGB rendering and stereo soundtrack. The 35.1 s edit samples 702 frames. It compresses time and skips intervals.

| Check | Observation | Scope |
| --- | --- | --- |
| PhysX contact ledger | Maximum reported overlap 2.01 mm | Full run, solver-reported contacts |
| Independent FCL witness | 9.61 mm against the pan at 767.21 s | Saved peak state, rebuilt collision proxies |
| Independent FCL food pairs | 37 frames over 1 mm, peak 21.59 mm | Rigid proxy hulls at the 702 sampled times |
| Deformed food mesh test | 27 frames over 1 mm, peak 5.00 mm | Sampled vertices at the same 702 times |
| Deformed food vs turner | No detected crossings | Same sampling, excludes pan and serving bowl |

The largest food-pair witness was pieces 3 and 8 at 640.15 s, frame 422 of the edit. The hull result and visible depths use different representations. The independent checks remain open geometry issues. Unsampled motion can contain other crossings.

For each of zucchini, mushroom and eggplant the cold turner control left the piece intact. The warm turner and cold knife strokes each produced a split in the separate fracture test. Material properties and heat transfer remain estimates.

The original full-run dynamics used the initial exported scene. The final archive adds the live clearance layer. The final wheel and downloaded assets were checked with the native smoke case, stage traversal and movie replay. The full episode has not been rerun after that placement adjustment.
