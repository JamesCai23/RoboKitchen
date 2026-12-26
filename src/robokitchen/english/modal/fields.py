"""Private, same-readback support for spatial temperature fields in EN cook runtime."""
from pathlib import Path

import numpy as np

from .evidence import RGB, THERMAL, digest, require


def _filename(obs):
    return "surface-fields/" + Path(obs["rgb"]).stem + ".npz"


def record_surface_fields(root, obs, camera, extra):
    """Call immediately after RobotCamera.capture and before another render or physics step.

    Store actual frontmost instance IDs (at sensor stride) and all independently modeled food
    temperatures in camera sample units. No heat or coverage is filled in from RGB.
    """
    root = Path(root)
    filename = _filename(obs)
    path = root/filename
    path.parent.mkdir(exist_ok=True)
    now = camera.env.t
    result = camera.ann[1].get_data()
    labels = result["info"]["idToLabels"]
    grid = result["data"].squeeze()
    require(grid.shape == RGB[:2], "instance grid differs from RGB")
    grid = grid[2::4,2::4]
    owner = np.zeros(THERMAL, dtype=np.uint16)
    names, offsets, codes = [], [0], []
    for index, (name, field) in enumerate(sorted(extra.items()), start=1):
        require(index < 65535 and name and "/" not in name, "invalid surface name")
        world = "/World/" + name
        temp = np.asarray(field.T)
        require(temp.shape == (len(field.xyz),) and np.isfinite(temp).all(), "bad temperature field")
        codes.append(np.clip(np.rint((temp+273.15)*100), 1, 65535).astype(np.uint16))
        offsets.append(offsets[-1] + len(temp))
        names.append(world)
        ids = [int(k) for k, v in labels.items()
               if isinstance(v, str) and (v == world or v.startswith(world + "/"))]
        if ids:
            mask = np.isin(grid, ids)
            require(not np.any(owner[mask]), "ambiguous instance label")
            owner[mask] = index
    require(camera.env.t == now, "physics advanced during segmentation readback")
    with path.open("xb") as handle:
        np.savez_compressed(handle, owner=owner, offsets=np.asarray(offsets, dtype=np.int64),
                            codes=np.concatenate(codes) if codes else np.zeros(0, dtype=np.uint16))
    return {"time_s": obs["time_s"], "names": names, "path": filename, "sha256": digest(path)}


def verify_fields(root, obs, raw, names, hashes, *, ranges=None, sample=None):
    """Check visible samples against their own temperature field, including labels invisible at reset."""
    info = obs["surface_fields"]
    filename = _filename(obs)
    require(info["time_s"] == obs["time_s"] and info["path"] == filename, "surface index mismatch")
    path = root/filename
    require(not path.is_symlink() and not path.parent.is_symlink() and path.is_file(),
            "missing or linked surface fields")
    hashes[filename] = digest(path)
    require(info["sha256"] == hashes[filename], "surface field digest mismatch")
    indexed = info["names"]
    require(indexed == sorted(set(indexed)) and set(indexed) <= set(names), "bad surface names")
    require(all(k in indexed for k,v in obs["pixels"].items() if k in names and v), "food field missing")
    with np.load(path, allow_pickle=False) as z:
        owner, codes, offsets = z["owner"], z["codes"], z["offsets"]
    require(owner.dtype == np.uint16 and owner.shape == THERMAL and owner.max() <= len(indexed),
            "bad surface instance mask")
    require(codes.dtype == np.uint16 and codes.ndim == 1 and not np.any(codes == 0)
            and offsets.dtype == np.int64 and offsets.shape == (len(indexed)+1,)
            and offsets[0] == 0 and offsets[-1] == len(codes) and np.all(np.diff(offsets) > 0),
            "bad temperature array")
    for i, name in enumerate(indexed):
        visible = raw[(owner == i+1) & (raw > 0)]
        require(len(visible) == obs["pixels"].get(name, 0), f"visible field count differs for {name}")
        require(np.isin(visible, codes[offsets[i]:offsets[i+1]]).all(),
                f"thermal sample outside field for {name}")
        if ranges is not None and len(visible):
            ranges[name] = (int(visible.min()), int(visible.max()))
    if sample is not None:
        sample(raw, indexed, owner)
    return int(((owner != 0) & (raw != 0)).sum())
