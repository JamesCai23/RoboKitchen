# Choosing a kitchen

An empty gas burner can fire. An induction zone waits for compatible cookware. All five kitchens use a mobile dual-arm ALOHA Tracer 2 and the same [six robot methods](harness.md#embodiment-and-tool-boundary). Each room has ten task definitions covering one pick-and-place goal, three preparation goals, four cooking goals and two cleanup goals.

| Room | Work area | What changes for the robot | Example task |
| --- | --- | --- | --- |
| `kitchen_01` | π₁ grocery and prep kitchen | Mobile manipulation, a loaded tote, supported cutting and [two-pan cooking](robot-tasks.md). The archived π₁ replay is separate from robot episodes. | [`two_pan_finish`](../src/robokitchen/tasks/two_pan_finish/robot.yaml) |
| `kitchen_02` | Compact Chinese cooking alcove | Two 3.6 kW gas burners, two steamers with removable lids, a hood, oven and return sink. Prep and service are on opposite sides of the hob. The hanging tools must clear their hooks. | [`simmer_tofu`](../src/robokitchen/tasks/simmer_tofu/robot.yaml) |
| `kitchen_03` | Maple teaching kitchen | Five induction zones, two small pans, an oven and dishwasher. Two taps face different work areas. The primary tap is at the island across the aisle from the hob. | [`lab_washer`](../src/robokitchen/tasks/lab_washer/robot.yaml) |
| `kitchen_04` | Dark corner kitchen | Six gas burners, a skillet, a casserole with a loose lid, a hood, oven and dishwasher. Check door and drawer clearance at the refrigerator. | [`galley_cold_chain`](../src/robokitchen/tasks/galley_cold_chain/robot.yaml) |
| `kitchen_05` | Apartment with a breakfast bar | Four gas burners, a frying pan, three bowls, a sliding hood control, oven and dishwasher. Two fridge leaves share a lower freezer drawer. Stools and a bin narrow the approach. The knife, turner and board can move independently. | [`apartment_rinse`](../src/robokitchen/tasks/apartment_rinse/robot.yaml) |

## Inspect a room

List and validate definitions offline. For the last two commands, use a [matching dataset](../README.md#quick-start) containing the room, a free GPU and fresh output paths.

```sh
robokitchen tasks --scene kitchen_02
robokitchen tasks --scene kitchen_02 --check
robokitchen tasks simmer_tofu
robokitchen verify --room kitchen_02 --out runs/alcove
robokitchen tasks --scene kitchen_02 --probe runs/alcove-resets
```

`verify --room` exercises a bare room in kitchens 02–05. Open `Review.png`, `Detail.png` and `Review_open.png` beside `checks.json`. Temporary drives move the listed joints. Water and heat are toggled separately. The task probe then loads the robot, checks resets and tests whether doing nothing fails. Add `--fixtures` to a fresh probe for privileged feasibility tests. Use [the public harness](harness.md#local-walkthrough) to evaluate a policy.

## What runs during an episode

Kitchens 02–05 have independent USD stages. [Station](../src/robokitchen/backends/isaacsim/galley.py) adds the robot in the session layer. It pairs burner sites in `interaction.json` with control names in `function.json` by list position. The controller reads physical joint travel. A policy can affect an appliance only through robot motion.

[Galley](../src/robokitchen/behaviors/appliances/galley.py) estimates vessel support from position and tilt. Induction also checks a material threshold. A serving portion exchanges heat with cookware when PhysX reports contact inside the vessel. Separate surface and core temperatures drive moisture loss, softening, browning and charring. These rooms model one rigid portion at a time. Kitchen 01 has a separate fracture model.

The primary tap can fill upright cookware. Kitchen 03 combines both taps in one water balance. Water, smoke and humidity use aggregate quantities. The oven exchanges heat between air and rack. The washer tracks a closed-door cycle, water and heat, with no soil removal model. Cold compartments respond to door travel. Parameters are estimates.

## What the checks established

Each Isaac Sim room probe passed eight checks covering motion, settling, one lift and return, water supply and drainage, heat input and transfer. A separate test applied vertical forces to selected bodies in sequence, targeting a 27 mm lift. Clean returns count items that settled within tolerance without disturbing neighbors.

| Room | Joints opened and reclosed | Loose bodies | Maximum settling displacement | Clean returns in the separate lift test |
| --- | ---: | ---: | ---: | ---: |
| 02 | 13 / 13 | 12 | 2.02 mm | 3 / 11 |
| 03 | 27 / 27 | 12 | 3.50 mm | 8 / 9 |
| 04 | 34 / 34 | 22 | 3.00 mm | 10 / 10 |
| 05 | 33 / 33 | 44 | 7.69 mm | 16 / 17 |

The hanging tools in 02 rose only 14–19 mm. One oil dispenser kept moving and the cookware shifted. A stacked pad in 03 barely moved. In 05, lifting the loaded basket moved its contents. These tests cannot establish grasp feasibility.

A separate robot-mounted sensor check used private control drives in all four rooms. The loaded pans warmed, the taps stopped and the sinks drained. The three empty induction zones stayed at zero power. In 04 and 05, cold compartments warmed on opening and began cooling after closure. These short trials leave autonomous success, real-time performance and visual fidelity open.

See [how to add and qualify a task](../.agents/skills/robokitchen-dev/references/tasks.md).

## Coupled appliance check

```sh
robokitchen verify --usd
robokitchen verify --appliances --out runs/devices
```

The first command resolves all USD dependencies and checks task bindings against each room. The second runs the four additional rooms in sequence with the mobile robot present. It measures settled control travel, low and high power, vessel and handle heating, oven air and rack response, and water supply versus drainage. Interlocks suppress unloaded induction zones. On equipped models it checks dishwasher heating, uses one unit of passive tracer to test the hood sink term, and checks air and stock temperatures while opening and closing the refrigerator and freezer. These are engineering checks using approximate models. A passing tracer check establishes scalar decay under extraction. It cannot validate the shape or velocity of a smoke plume.

Inspect `checks.json` and the room directories. Each contains `evidence.json`, RGB frames, aligned surface temperature PNGs and audio windows. The verifier uses private joint drives. The six public robot methods never grant this access. Use the [clock test](robot-tasks.md#run-the-public-interface) for the paced robot client. The room checks report unpaced simulation throughput between observations. Kitchen 01 retains its [physical checks](validation.md) and [ten robot fixtures](robot-tasks.md#kitchen-01).
