# RoboKitchen development

Use the definitions under `tasks/<ID>/` for all 80 tasks. The registry, commands and tests share them. Keep references, recordings, predictions and private host paths out of the repository. Store assets in the matched Hugging Face dataset. Preserve the selected scene, initial material state and physical evidence when editing a task.

After changing definitions run `python tools/task_docs.py`, then `python tools/task_docs.py --check`, `robokitchen tasks --check` and `python -m pytest -q` from a development install. Test Live and Paused independently. Keep instrumented physics and robot evaluation separate from CPU contract tests. Do not publish without authorization.
