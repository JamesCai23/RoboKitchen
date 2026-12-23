# Paired development and release

Run commands from the GitHub checkout. The [dataset instructions](dataset.md) are the source for the HF copy of AGENTS.md. GitHub owns reproducible behavior. HF owns the runtime payload. The code release selects a complete HF commit and a manifest digest in `src/robokitchen/data.py`. Never rely on a moving HF branch at runtime.

## Start a change

1. Check the working tree and record the Git and pinned data revisions. Reproduce the issue in a new output directory. Identify whether the fault is geometry, material properties, the physics bridge, sensing, controls or scoring.
2. Keep static physical parameters with the dataset and solver equations in the code package. Keep task initialization, scoring and example policies separate. A model-visible reference is never the initialization script. Put reusable sensors behind get_scene_state and validate action batches before touching drives.
3. Add a regression and a negative control. Compare an unchanged task on the same asset version. For hardware changes record the measured timestep, camera rate, peak and mean lag, operating GPU, startup and any timing failures. Preserve failed evidence outside Git.
4. Run the lightweight CI checks locally, then use the full tests with Isaac Sim and the authorized dataset. Report untested components. Include the affected task, any action schema migration and the dataset pin in code review.

```sh
python tools/release.py code
python -m pytest -q tests/test_robot.py tests/test_motion_api.py tests/test_release.py
robokitchen verify --usd
python -m pytest -q
git diff --check
```

## Stage a dataset change

Use a new directory outside both repositories. Start from a verified snapshot. If the source is a Hugging Face cache of symlinks, materialize the files. Exclude local download metadata and Git internals. The validator never uploads. It checks the working candidate against its own manifest independently of the installed pin.

```sh
export ROBOKITCHEN_ASSETS=/absolute/path/to/verified-snapshot
candidate="$(mktemp -d)"
robokitchen verify
cp -RL "$ROBOKITCHEN_ASSETS"/{.gitattributes,README.md,manifest.json,scenes,materials,robots,assets} "$candidate/"
cp .agents/skills/robokitchen-dev/references/dataset.md "$candidate/AGENTS.md"
# Edit only the candidate payload and its dataset card.
python tools/release.py manifest "$candidate"
python tools/release.py check "$candidate" --usd
```

Review the manifest diff for unexpected changes. A new room needs a stable ID, a self-contained scene and a reset smoke test. A new ingredient needs attribution, SI dimensions, collision geometry, partition and material mapping, plus a contact, heating or fracture test appropriate to its behavior. Preserve compatibility with the original replay and verify new references are relative.

## Publish and roll back

Publish the reviewed payload to a candidate revision on HF when release is authorized. Exclude .git and .cache. Download that immutable commit into a clean location and run the candidate check again. Update REVISION and MANIFEST together in data.py, update pinned documentation links, verify and run the regression matrix, then publish the matching GitHub change. Keep the old pair available. To roll back, restore the previous code and data pin together and select a fresh cache. Never regenerate the manifest to silence a failed integrity check in an installed copy.
