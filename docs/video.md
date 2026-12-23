# Recording and video

All capture, shot selection, playback and encoding code is in [robokitchen.video](../src/robokitchen/video). A task run saves the evidence needed for its video. Add `--video` to encode immediately, or use `robokitchen video` later. These commands write local files. They never upload media.

| Command | Result |
| --- | --- |
| `robokitchen video runs/slice_zucchini` | `cut.mp4` at one third speed, showing local deformation, knife feed, force and fragment count |
| `robokitchen video runs/skillet_mix` | RTX shots from saved poses and material fields, a shot table and `cook.mp4` with stereo audio |
| `robokitchen video runs/clean_kitchen` | `cleanup.mp4` with 5 Hz action shots and a 20× view of the long drain. The time, water ledger and burner power are printed on screen. |
| `robokitchen video runs/tote` | [Tote tests](tote.md) with recorded Table frames, payload paths and motion charts in `tote.mp4` |
| `robokitchen video pi1` | Copies the archived simulation clip to `runs/pi1/pi1.mp4` after checking its USD camera track |
| `robokitchen video pi1 --frames 0 539 1078` | Renders the selected director frames in RTX. Only π₁ accepts `--frames` and an output directory on the video command. |

Use `--preview` for stills. The skillet renderer produces a draft per shot, the knife renderer writes a displacement image, cleanup returns the saved frame directory and π₁ renders frames 0, 539 and 1078 by default. RTX rendering uses a guarded Isaac Sim process. Encoding a saved cut or cleanup episode needs no simulator. A skillet movie shows selected intervals, with the simulation time printed on screen.

## Previous commands

| Earlier usage | Current usage |
| --- | --- |
| `smoke` | `robokitchen verify --smoke` checks 13 seconds of skillet motion and native contact feedback |
| `cook --out runs/service` | `robokitchen run skillet_mix --out runs/service` also scores the result |
| `review runs/service` | `robokitchen eval runs/service` recomputes success. Add `--geometry` for both hull and visible surface checks. |
| `film runs/service [--preview]` | `robokitchen video runs/service [--preview]` |
| `cut --out runs/cut` | `robokitchen run slice_zucchini --video` for a single instruction. Use `robokitchen verify --fracture` for the original nine material controls. |
| `film-cut runs/cut` | `robokitchen video runs/cut` for saved controls, or `robokitchen video runs/fracture` for a new control run |
| `render 0 539 1078 --out runs/pi1` | `robokitchen video pi1 --frames 0 539 1078` |

The command auto-detects older skillet and fracture directories from their saved files. Material controls compare cold and warm turner pressure with a cold knife across three ingredients. They have no robot success score.
