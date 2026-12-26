"""Private, registered food appearance from native mast JPEGs and visible thermal samples.

No masks or scores leave the review environment. Colour coordinates summarize the
decoded display values. They do not establish lighting calibration or doneness.
"""
import math

import numpy as np

from .evidence import THERMAL, require


def lab(rgb):
    """Convert displayed 8-bit sRGB to approximate CIELAB using a D65 white."""
    v = np.asarray(rgb, dtype=np.float64) / 255.
    linear = np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.3575761,.1804375],
                             [.2126729,.7151522,.0721750],
                             [.0193339,.1191920,.9503041]]).T
    t = xyz / [.95047, 1., 1.08883]
    s = 6/29.
    f = np.where(t > s**3, np.cbrt(t), t/(3*s**2)+4/29.)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]), 200*(f[...,1]-f[...,2])], axis=-1)


def coordinates(rgb, raw, selected):
    """Sample the exact sensor centres. Zero thermal values are unknown, never cold."""
    require(selected.shape == raw.shape == THERMAL and rgb.shape == (*THERMAL,3),
            "dish sample grid mismatch")
    rows, cols = np.nonzero(selected)
    count = len(rows)
    result = {"rgb_samples": count, "primary_frame_percent": round(count*100/selected.size, 5),
              "thermal_samples": 0, "rgb_bbox_xyxy": None, "lab_median": None,
              "rgb_median": None, "visible_C_p10_p50_p90": None, "hotspot": None}
    if not count:
        return result
    x0,x1 = int(cols.min()), int(cols.max())
    y0,y1 = int(rows.min()), int(rows.max())
    color = rgb[rows,cols]
    colors = lab(color)
    median = np.median(colors, axis=0)
    result.update(rgb_bbox_xyxy=[4*x0+2,4*y0+2,4*x1+2,4*y1+2],
                  on_frame_boundary=bool(x0 == 0 or y0 == 0 or x1 == THERMAL[1]-1 or y1 == THERMAL[0]-1),
                  rgb_median=np.median(color, axis=0).tolist(),
                  lab_median=np.round(median, 3).tolist(),
                  lab_radius_p90=round(float(np.percentile(np.linalg.norm(colors-median, axis=1),90)),3),
                  lightness_p10_p90=np.round(np.percentile(colors[:,0], [10,90]),3).tolist())
    values = raw[rows,cols]
    valid = values[values != 0]
    if len(valid):
        peak = int(np.argmax(values))
        result.update(thermal_samples=len(valid),
                      visible_C_p10_p50_p90=np.round(np.percentile(valid,[10,50,90])*.01-273.15,2).tolist(),
                      hotspot={"C":round(float(values[peak])*.01-273.15,2),
                               "rgb_xy":[4*int(cols[peak])+2,4*int(rows[peak])+2]})
    return result


def change(a, b):
    """Separate the surface colour and temperature deltas. No learned or task score."""
    out = {"delta_E76":None, "delta_L":None, "delta_visible_median_C":None,
           "outside_both_p90_radii":None}
    if a and b:
        if a.get("lab_median") and b.get("lab_median"):
            distance = math.dist(a["lab_median"], b["lab_median"])
            out.update(delta_E76=round(distance,3),
                       delta_L=round(b["lab_median"][0]-a["lab_median"][0],3),
                       outside_both_p90_radii=distance>max(a["lab_radius_p90"], b["lab_radius_p90"]))
        if a.get("visible_C_p10_p50_p90") and b.get("visible_C_p10_p50_p90"):
            out["delta_visible_median_C"] = round(b["visible_C_p10_p50_p90"][1] -
                                                      a["visible_C_p10_p50_p90"][1],2)
    return out


def body_state(row, include):
    """Read simulator values from primary bodies only. No inference from colour or task phase."""
    selected = [body for i, body in enumerate(row.get("pieces", [])) if i in include]
    state = {"parts":len(selected)}
    for key in ("C", "core_C", "set_frac", "brown"):
        if selected and all(key in v and isinstance(v[key], (int,float)) and math.isfinite(v[key])
                            for v in selected):
            values = [v[key] for v in selected]
            state[key+"_min_max"] = [round(min(values),5), round(max(values),5)]
    return state


class Appearance:
    """Keep named keyframes, the hottest observed frame and an action-independent range."""

    def __init__(self, groups, main):
        self.names = {k for k,v in groups.items() if v in main}
        self.indices = {i for i, name in enumerate(groups) if name in self.names}
        self.views = []
        self.hottest = self.first = self.last = None
        self.color_ticks = self.surface_ticks = self.frames = 0
        self.current = None

    def sample(self, rgb, raw, indexed, owner):
        uses = np.asarray([False]+[k in self.names for k in indexed])
        selected = uses[owner]
        self.current = coordinates(rgb, raw, selected)

    def frame(self, stat, row):
        if self.current is None:
            return
        sample = self.current
        self.current = None
        self.frames += 1
        record = {"time_s": stat["sim_s"], "tag":stat["tag"], "rgb":stat["rgb"],
                  "thermal":stat["thermal"], "closeup":stat.get("closeup"),
                  "visible":sample, "solver":body_state(row, self.indices)}
        if sample["rgb_samples"]:
            self.color_ticks += 1
            self.first = self.first or record
            self.last = record
        if sample["thermal_samples"]:
            self.surface_ticks += 1
            if self.hottest is None or sample["hotspot"]["C"] > self.hottest["visible"]["hotspot"]["C"]:
                self.hottest = record
        if stat["tag"] != "sensor" or stat.get("closeup"):
            self.views.append(record)

    def finish(self):
        return {"registered_frames":self.frames, "rgb_visible_frames":self.color_ticks,
                "temperature_visible_frames":self.surface_ticks, "named_views":self.views,
                "first_visible":self.first, "last_visible":self.last, "hottest_visible":self.hottest,
                "first_to_last":change(self.first and self.first["visible"],self.last and self.last["visible"]),
                "scope":"Food instance samples only. Sensor pixel centres every four pixels. Visible surface and model state are distinct."}
