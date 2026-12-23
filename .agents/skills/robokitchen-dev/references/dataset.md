# RoboKitchen runtime data

Keep this directory self-contained and data-only. Use the matching [GitHub tools](https://github.com/JamesCai23/RoboKitchen/blob/main/.agents/skills/robokitchen-dev/SKILL.md) for validation and release. Never edit a pinned installation in place.

* Place a complete room under scenes/<room_id>/ with a scene.usda entry point, room descriptor, behavior bindings and relative layers. Use metres, kilograms, seconds and Z-up. Declare orientation and scale for each imported asset. Preserve existing public prim paths or migrate their bindings and tests together.
* Reusable objects belong in assets/<id>/ with model.usd[c/a], texture/ and optional volume/, cut meshes and capture records. Keep attribution, units, material partitions, collision proxies, mass and provenance with the asset. Remove developer paths and external dependencies. Preserve third-party terms. Do not ship source videos or construction tools.
* Store physical property tables in materials/, robot definitions in robots/<id>/ and task-independent placements with the scene. Controllers, task success thresholds, executable code, private observations and experiment outputs belong outside this repository. The archived URDF requires the original ROS meshes when used independently.
* Keep the π₁ replay immutable. Its simulation-only movie is an archival exception. New demonstrations require an explicit distribution and licensing decision. Document any additional data format in the GitHub validator first.
* Generate manifest.json with the GitHub tool. Check all sizes, hashes and USD dependencies from a clean candidate. Include the exact Hugging Face commit and manifest SHA-256 in the matching GitHub change. Keep previous releases reproducible.
