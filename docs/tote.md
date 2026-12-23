# Cloth tote load tests

Use the [Isaac Sim installation](../README.md#quick-start) with the live extras. Each trial reopens kitchen_01 in a new session layer with the interactive cloth settings, groceries, table, camera and 60 Hz physics clock. A new process is unnecessary between repeats. The tests run under the existing Isaac resource guard. A live viewer on the same account and host can keep a run queued.

```sh
robokitchen verify --tote --out runs/tote
robokitchen verify --tote empty lift65 drag24 squeeze25 --profile balanced --repeat 3 --out runs/compare
robokitchen eval runs/tote
robokitchen video runs/tote --preview
robokitchen video runs/tote
```

The first two commands generate and evaluate recordings. Use a fresh output directory. The last three read local evidence without starting Kit. Preview creates one diagnostic image per trial. The movie shows every recorded camera sample and the measured paths of the contents. Its overlays indicate playback speed. The charts use physics time. The viewer's asynchronous camera may lag during short pulses.

## Protocol

Let the scene finish its normal startup, then record two seconds before the first command. Observe unloaded recovery for three seconds after the actuator stops. Each condition starts from a reset. All groceries remain dynamic in loaded trials. The 27 component bodies form 14 groups weighing 3.724 kg in this revision.

| Case | Motion and purpose |
| --- | --- |
| `rest`, `empty` | Observe a loaded bag for 60 s or a cleared bag for 12 s. Compare local sag with and without contents. |
| `unstitched` | Remove all insert stitches, keep the sole and groceries, and observe 10 s. This control should detect failure. |
| `lift24`, `lift65` | Apply 24 or 64.8 N upward at the insert for 0.10 s. Measure initial rise, tilt and loss of contents. |
| `single24`, `pair24`, `pair50` | Pull one handle with 24 N or split 24 or 50 N equally between two handles for 0.60 s. Each test clip is a free 55 g rigid body attached to 12 tagged cloth vertices, speed limited to 0.60 m/s. Clips stay attached during recovery. |
| `carry50`, `carry80` | Extend the two-clip pull to 1.50 s at 50 or 80 N total. Examine load transfer once the handle slack is taken up. |
| `side12`, `side35` | Apply 12 or 35 N along world +X at the sole for 0.30 s. Check sliding, tipping and loss of support. |
| `drag24`, `drag80`, `slow80` | Use the viewer's Table pick and drag from (0.45, 0.55) to (0.47, 0.44). Force limits are 24 and 80 N. Ramp for 0.50 s and hold for 0.50 s. The slow 80 N variant ramps over 100 ticks and holds for 20. The viewer transfers this force through the insert. No browser latency is simulated. |
| `press8`, `press30` | Drive a guided upper platen down with 8 or 30 N for 1.20 s. |
| `squeeze5`, `squeeze25`, `hold25`, `empty25` | Drive opposed plates at 5 or 25 N per jaw for 1.20 s. Hold25 extends the 25 N push to 3 s. Empty25 removes the groceries. |

The press and jaws retract at 5 N for 0.60 s. The effort log records actuator inputs. Guide limits, damping and contacts affect the force transmitted to the cloth. No contact load cells are modeled.

## Reading results

`tote.json` records the plan and asset revision. `summary.csv` and `evaluation.json` aggregate individual trials. A zero exit code means the run produced valid evidence. Check the independent diagnostics for each trial. Stress cases and the negative control can intentionally fail.

* **Shape** uses a 96-vertex mouth loop extracted from the fabric boundary with the handles excluded. Express the cloth in the moving sole frame. Compute heights above the median base, projected opening area and the separation of two central fabric bands. Compare to the authored shape. Mark collapse at mean height below 70% or area below 50%, local folding at the 10th percentile of height below 65%, and compression at width below 70%. Compression alone is allowed.
* **Upright** flags tilt of at least 60° or a base falling below 0.60 m world height. This is a drop indicator for the 0.75 m table. Horizontal travel is reported separately.
* **Retention** closes the moving mouth with a virtual triangle fan for a ray parity test. Test each component's transformed bounding-box center independently. A partial exit can indicate a projecting end. Count a whole item outside when all its component centers are outside. Inspect initial, ever and final losses separately.
* **Floor bound** flags item centers below −0.10 m world height. This catches bodies falling through or beyond the room after an ejection. Later motion in those trials is unreliable.
* **Handle lift** requires the sole and the mass-weighted payload center to rise together by at least 30 mm, with all items retained and tilt below 60°. A low-load control may fail to lift as intended. Compare `front_travel_mm` with `joint_rise_mm`. The 95th percentile of handle edge lengths divided by their individual rest lengths measures stretching. A clip-to-patch gap exceeding 30 mm invalidates the test.

Require eight consecutive pose samples for each sustained event and report the first sample in the run. These are engineering thresholds. They have no calibration against a real bag. Minima in the summary start at the two-second mark. The event detector includes the initial settling period.

Each trial contains the following evidence.

* `motion.npz` stores the mesh, topology, part masses, center offsets, rigid transforms and input vectors. Poses put the insert first, then the loaded parts in manifest order, then the fixtures. `forces.csv` records the 60 Hz inputs. For opposed jaws it reports the front jaw vector. For two clips it reports their sum.
* `bag.csv` and `items.csv` use 30 Hz. The first includes the handle patches, pose diagnostics and fixture travel. The second records each group's mass-weighted center, relative displacement, world speed, relative rotation of its middle component and membership counts. Empty trials omit the second file. Changes use the pre-command sample as their origin.
* `result.json` includes each item's first sustained partial and full exit times. At the transition to a full exit, `crossing_by_part` intersects the newly leaving centers with linearly moving triangles between two samples. The virtual cap represents the mouth. Fabric triangles whose rest vertices are all below 20 mm represent the bottom (`floor`). Remaining fabric is classed as wall. Ambiguous or missing hits stay uncertain. `below_rim_exit` independently checks that every part center was at least 30 mm below the lowest rim vertex on both samples.
* `frames/` contains the Table camera images indexed by simulation tick. Instantaneous orange markers in the movie can flash before an event becomes sustained.

A folded surface, a distorted cap or subsample motion can affect the estimates. Center tests cannot certify full-mesh clearance. Repeat conditions to capture variability in GPU contacts and initial packing.

## Construction controls

The default `live` profile uses the unchanged 290 × 168 × 2 mm, 180 g mobile insert. `wide` tests 422 × 264 × 3 mm at the same mass. `seams` spaces 14 mouth stitches by rest arc length and distributes 24 floor and 18 webbing attachments. `balanced` combines the two changes. The latter three are experimental and confined to test sessions. The comparisons do not change the website or the archived π₁ take.
