# Ingredient and video review

Use the same [task ID](robot-tasks.md) for the instruction, evaluator, recorded fixture and reference video. Review runs are private. No network access, model calls or Isaac Sim process are required to read existing recordings.

```sh
# Inventory only. Works without the dataset.
python -m robokitchen.evaluation.ingredients --out runs/index

# Use a fresh directory and an existing positive fixture suite.
python -m robokitchen.evaluation.ingredients --out runs/review \
  --probes runs/feasibility --cooklab /path/to/CookLab --split validation
```

Each run produces `tasks.csv` and `report.json`. The CSV includes the reference, interval, limitations and number of attempts. JSON records per-attempt results and separate real-data summaries. It can contain private paths. Empty attempt lists mean no evidence was supplied. The inventory can be run independently of either evidence source.

## Real demonstrations

[Video references](../src/robokitchen/evaluation/ingredients/videos.yaml) separate a **candidate** (a title and link for review) from a **segment** (a time interval for a particular subskill). Several tasks can share a source. A grocery transfer may illustrate how to grasp zucchini while leaving board placement unverified. The register includes explicit gaps for every task. A window is in media seconds. Edited or accelerated footage cannot establish heating time without an independent clock.

For a complete instruction, verify the ingredients, amount, starting temperature, tools, actions, timing and serving or cleanup condition against the task. Confirm the right to use the clip. None of the current pointers certifies all these conditions. The [robot workspace](harness.md) only receives sampled images when the operator supplies a local video with `--instruction video --reference FILE`. It receives no audit results or automatic downloads.

## Simulation evidence

Pass one or more directories from `robokitchen tasks --fixtures --probe PATH` to `--probes`. The pinned dataset must be installed. Each suite needs its original `suite.json`, recordings, sensor files and reset index. Include retries to preserve failed attempts.

* Verify dataset identity and definition hashes, re-score every attempt, and check sensor times, thermal coverage and stereo windows on cooking tasks. Silent windows and unobserved intervals have different meanings.
* For rooms 02–05 replay the two-node food model from logged pan temperature, contact and water. Check seven state variables, heat accounting and the balance of water in the vessel. Replay uses the same food dynamics and measures reproducibility. A successful goal can still produce a physics warning.
* Room 01 records individual tissue means. Check bounded irreversible state and temperature for each uncut serving. Report the guided cut's inventory residual separately. A successful force fixture establishes feasibility under its controller. It gives no policy success rate.

## Independent observations

The optional [CookLab dataset](https://huggingface.co/datasets/GeneralRoboticsLab/CookLab_dataset) input expects the original `sequences.csv`, `protocols/{tasks.json,pairs.json,formation/}` and `sequences/<run_id>.zip` for steak and mushroom. Use a local copy with the original paths. The reader processes training and validation independently and excludes test. Use training for parameter selection and validation for held-out diagnostics. The review was exercised on revision `5b2890c840a44af680ebeda07a3d7c7b0da2e5bd`.

Each physical flip uses one camera. Compare pre/post RGB, visible and hidden surface annotations, input audio and eligible thermal samples. Thermal values describe the masked pan region, not a core probe. RMS is recording-dependent. The surface labels and temperatures remain separate. Pair two probe channels at eligible timestamps with no extrapolation and brackets of at most two seconds. Maximum 20-second temperature rise requires an uninterrupted grid. Report the number of qualifying runs and the two-probe disagreement alongside any comparison. Match thickness, initial state, contact history, probe site and cooking medium before fitting or claiming an error.
