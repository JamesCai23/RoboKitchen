# 07M · Diagnose two unresponsive induction zones

Kitchen 07 · Kitchen operation

## Goal

Identify the two faults using the indicators. Restore sustained heating on both zones, then leave both zones off with the rejected pan on its rack.

## Time limits

Review for up to **10 minutes** before control. You can start early.
At control start you have **3 hours of Sim Time** and **4 hours of Wall Time**. The first limit reached ends the task.
Allow 1 second for the final unassisted hold. Wall Time includes reasoning, tools, actions and waits.

- **Live** advances the simulation during reasoning and tool use.
- **Paused** freezes the simulation while you reason or use non-motion tools.

Motion, explicit waits and the final hold run at 1×. The kitchen clock shows Sim Time.

## Start

One zone has an incompatible pan. A magnetic pot sits off-centre on the other. One compatible replacement is on a rack. Test vessels contain water.

## Procedure

1. Test at low power, switch off before changing vessels, swap the incompatible pan, centre the second and confirm energy transfer separately.

---

[All tasks](../) · [Instructions](instructions.json) · [Configuration](config.json) · [OpenUSD reset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/ecd685820d29848bcba24ad1a23318203fa2fa1f/scenes/en26/07M/scene.usda) · [Station](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/ecd685820d29848bcba24ad1a23318203fa2fa1f/scenes/en26/07M/station.json) · [Behavior](behavior.py) · [Physics](physics/) · [Criteria](criteria.json) · [Run](../../docs/runtime.md)
