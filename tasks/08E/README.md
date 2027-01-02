# 08E · Restore clean and dirty sink separation

Kitchen 08 · Kitchen operation

## Goal

Protect the clean dishes, degrease both boards, rinse them at the clean station, stand them apart on the rack and leave both taps off.

## Time limits

Review for up to **10 minutes** before control. You can start early.
At control start you have **3 hours of Sim Time** and **4 hours of Wall Time**. The first limit reached ends the task.
Allow 1 second for the final unassisted hold. Wall Time includes reasoning, tools, actions and waits.

- **Live** advances the simulation during reasoning and tool use.
- **Paused** freezes the simulation while you reason or use non-motion tools.

Motion, explicit waits and the final hold run at 1×. The kitchen clock shows Sim Time.

## Start

Water is running at both sinks. Two oily boards are in the dirty sink. Clean tableware and two marked brushes are at the other station.

## Procedure

1. Stop uncontrolled flow, move the clean dishes to a dry rack, use the designated brush to remove oil and move only degreased boards to the final rinse.

---

[All tasks](../) · [Instructions](instructions.json) · [Configuration](config.json) · [OpenUSD reset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/ecd685820d29848bcba24ad1a23318203fa2fa1f/scenes/en26/08E/scene.usda) · [Station](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/ecd685820d29848bcba24ad1a23318203fa2fa1f/scenes/en26/08E/station.json) · [Behavior](behavior.py) · [Physics](physics/) · [Criteria](criteria.json) · [Run](../../docs/runtime.md)
