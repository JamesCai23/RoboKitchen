"""Private native checks. Zero is the cK no-data value, never a measured temperature."""
import numpy as np

# These adapters have explicit thermal bindings. Other tasks keep the original gate.
EXPECTED_PATHS = {
    "06C2": ("/World/Bakery/Tin_metal", "/World/Bakery/ServicePlate_china"),
    "06C5": ("/Soda/rack", "/Soda/sheet"),
    "07C1": ("/World/Recipe/Pan", "/World/Recipe/Paper", "/World/Recipe/Turner",
             "/World/Recipe/Plate/Glaze"),
}


def explain_empty(task, tick, rgb, heat, z, ids, labels, fields, known):
    """Inspect the same native 4x sample centres, without another render."""
    def reject(reason):
        return {"state": reason, "tick": tick}
    if tick <= 0 or len(fields)<2:
        return reject("unsupported_empty")
    if (z.shape != (162, 288) or ids.shape != z.shape or heat.shape != z.shape
            or z.dtype != np.float32 or ids.dtype != np.uint32 or heat.dtype != np.uint16
            or rgb.dtype != np.uint8 or rgb.shape != (648, 1152, 3)
            or not np.any(rgb) or np.any(heat)):
        return reject("bad_planes")
    required = EXPECTED_PATHS.get(task, ()) + ("/World/KitchenClock",)
    if any(key not in fields for key in required):
        return reject("missing_binding")
    # The truth of this predicate is independent of the pixel projection.
    if not all(np.isfinite(float(v)) and 0 < round(float(v) * 100) <= 65535
               for v in fields.values()):
        return reject("invalid_kelvin")
    if len(known):
        return reject("thermal_hit_no_value")
    if np.isnan(z).any() or np.isneginf(z).any():
        return reject("bad_depth")
    finite = np.isfinite(z)
    if not finite.any() or np.any(finite & ((z < .012) | (z > 40))):
        return reject("bad_depth")
    # A registered surface with invalid depth is a readout fault, not an empty view.
    # A black/unlabelled finite-depth region cannot establish negative visibility.
    counts = np.bincount(ids.ravel())
    valid_counts = np.bincount(ids[finite], minlength=len(counts))
    paths = 0
    for i in np.flatnonzero(counts):
        k = int(i)
        path = str(labels.get(k, labels.get(str(k), "")))
        if not path.startswith("/"):
            if valid_counts[k] or k not in (0, 1):
                return reject("missing_label")
            continue
        ref = path
        while ref and ref not in fields:
            ref = ref.rpartition("/")[0]
        if ref or path.startswith("/World/GasOnGlass/"):
            return reject("thermal_hit_no_value")
        if task == "07C1" and path.startswith("/World/Recipe/"):
            return reject("missing_recipe_binding")
        if valid_counts[k] != counts[k]:
            return reject("geometry_without_depth")
        paths += 1
    if not paths:
        return reject("missing_geometry")
    return dict(state="outside_thermal_support", tick=tick, depth_pixels=int(finite.sum()),
                geometry_ids=paths, registered_hits=0, fields=len(fields))

"""Host-side check on private per-exposure records."""
def coverage(frames, task):
    empty = 0
    faults = 0
    for row in frames:
        n = row["valid"]
        if type(n) is not int or not 0 <= n <= 288 * 162:
            faults += 1
        elif n == 0:
            diag = row.get("empty_view", {})
            if (row["tick"] > 0
                    and diag.get("tick") == row["tick"]
                    and diag.get("state") == "outside_thermal_support"
                    and diag.get("registered_hits") == 0
                    and 0 < diag.get("geometry_ids", 0) <= diag.get("depth_pixels", 0) <= 288*162
                    and diag.get("fields", 0) >= max(2,len(EXPECTED_PATHS.get(task, ()))+1)
                    and row.get("minimum_cK") == row.get("maximum_cK") == 0):
                empty += 1
            else:
                faults += 1
        elif "empty_view" in row:
            faults += 1
    return dict(measured_frames=len(frames)-empty-faults, empty_views=empty,
                thermal_faults=faults, reset_pixels=frames[0]["valid"])
