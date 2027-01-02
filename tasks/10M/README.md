# 10M · Vent the oven and recover residual heat

Kitchen 10 · Kitchen operation

## Goal

Move the hot meal to a dry support. Vent until the humidity indicator clears, warm the serving tray in the remaining heat, then leave both trays stable and the oven off.

## Time limits

Review for up to **10 minutes** before control. You can start early.
At control start you have **3 hours of Sim Time** and **4 hours of Wall Time**. The first limit reached ends the task.
Allow 1 second for the final unassisted hold. Wall Time includes reasoning, tools, actions and waits.

- **Live** advances the simulation during reasoning and tool use.
- **Paused** freezes the simulation while you reason or use non-motion tools.

Motion, explicit waits and the final hold run at 1×. The kitchen clock shows Sim Time.

## Start

A hot meal tray, a cold serving tray, a damp trivet, a dry trivet and oven grips are available.

## Procedure

1. Keep the heat off. Move the damp pad aside. With grips, place the meal on a dry pad. Vent to 50% humidity or less while keeping the rack at least 55 °C. Use the remaining heat to warm the serving tray to at least 40 °C, then take it out for service.

---

[All tasks](../) · [Instructions](instructions.json) · [Configuration](config.json) · [OpenUSD reset](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/e2b26c4d601897d1fcad7c4e9f157bf2ab9a2797/scenes/en26/10M/scene.usda) · [Station](https://huggingface.co/datasets/JamesCai678/RoboKitchen/blob/e2b26c4d601897d1fcad7c4e9f157bf2ab9a2797/scenes/en26/10M/station.json) · [Behavior](behavior.py) · [Physics](physics/) · [Criteria](criteria.json) · [Run](../../docs/runtime.md)
