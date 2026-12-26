"""Private physical-signal diagnostics for the original EN20 native streams.

An observed contact, a waveform and thermal visibility are separate facts.
Coincidence is not proof of causation. No policy input or score is created.
"""
from collections import Counter, defaultdict
import hashlib
import math
import re

import numpy as np

from .evidence import RATE, close, plan, require
from .appearance import Appearance

HZ = 20
BLOCK = RATE // HZ
# Body group names used for utensils and process media, never the served food.
_NON_MEAL = {"tool", "vessel", "pudding_tin", "bath", "oil", "butter", "salt"}
_MAIN = {"01C1": {"egg", "mixture", "cream"}, "03C4": {"salmon"}, "07C1": {"pancake"}}

# Physical actor pairs are matched in either direction. Neither the phase nor the
# controller's verdict supplies positive evidence. Follow the existing labelling
# conventions instead of inferring extra sounds from a generic kitchen recording.
_CONTACTS = {
    "01C1": {"spoon and mixture": ("ENSpoon", r"ENWet\d+"),
              "spoon and pan": ("ENSpoon", "skillet")},
    "03C4": {"tray and rack": ("ENMix", r"(?:grate|Rack)\d+"),
              "fork and fish": ("ENTastingFork", r"ENFillet\d+")},
    "07C1": {"pancake and pan": (r"ENRound\d+", "Crepe"),
              "turner and pancake": ("ENTurner", r"ENRound\d+"),
              "measure and bowl": ("ENMeasure", "ENMix")},
    "06E": {"turner and bread": ("SlottedBlade", r"Tortilla\d+(?:Toe|Heel)?"),
             "turner and pad": ("SlottedBlade", "LinenPad")},
    "09E": {"ladle and vegetables": ("SoupLadle", r"(?:Potato|Carrot)\d+"),
             "ladle and rest": ("SoupLadle", "SpoonRest")},
}
# Some operation tasks have no consumable pieces. Register only measured task
# actors for the added diagnostics. Visibility does not require an open lid.
_ANCHORS = {
    "01M": ["BasketStrainer", "Colander", "ScrapReceiver"],
    "02M": ["FilterDisk", "BristleBrush", "Funnel", "RinseJug", "RackResident"],
    "02P": ["Steamer0", "Steamer1", "GlassJug", "SteamInsert0", "SteamInsert1", "Lid0", "Lid1"],
    "08M": ["GlassJug", "Graduate", "DryPad", "Braiser", "Saute"],
    "08E": ["MeatBoard", "HerbBoard", "Tableware", "TealBrush", "AmberBrush", "CleanRack"],
    "06E": ["CornPlateA", "CornPlateB", "SlottedBlade", "StoneRest"],
    "09E": ["Serving0", "Serving1", "Serving2", "SoupLadle", "SpoonRest"],
    "06M": ["Saute", "Casserole"], "07M": ["Crepe", "Saucier", "AlloyPan"],
    "09M": ["LowBake", "HighBake"], "10M": ["HotSupper", "ColdDish"],
}


def _duration(mask):
    """Return the longest run of true intervals without interpolating samples."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    if not len(edges):
        return {"duration_s": 0., "start_s": None, "end_s": None}
    ranges = edges.reshape(-1, 2)
    a, b = max(ranges, key=lambda v: v[1]-v[0])
    return {"duration_s": int(b-a)/HZ, "start_s": int(a)/HZ, "end_s": int(b)/HZ}


def _contact_match(left, right):
    one, two = re.compile(left).fullmatch, re.compile(right).fullmatch
    return lambda a, b: (one(a) and two(b)) or (one(b) and two(a))


def _point(x):
    return isinstance(x, (list, tuple)) and len(x) == 3 and all(math.isfinite(v) for v in x)


def _decibels(power):
    return round(10*math.log10(float(power)/(32768**2)), 3) if power > 0 else None


def _operations(row):
    pieces = row.get("pieces", {})
    if isinstance(pieces, list):
        pieces = {item["id"]: item for item in pieces if isinstance(item, dict) and "id" in item}
    if not isinstance(pieces, dict):
        return {}
    return {name: str(item.get("kind") or item.get("family") or item.get("source") or name)
            for name, item in pieces.items() if isinstance(item, dict)}


class ContentReview:
    """Stream short statistics. Never keep a trial's full audio, masks or RGB in RAM."""

    def __init__(self, key, parts, *, material_audio=None):
        self.key = key
        self.cook = plan(key)["category"] == "cooking"
        self.groups = {"/World/"+p["name"]: str(p.get("group", p["name"])) for p in parts}
        self.material_audio = material_audio
        self.issues = []
        self.pcm_features = []
        self.phase = []
        self.events = {label: _contact_match(*pair) for label, pair in _CONTACTS.get(key, {}).items()}
        self.event_ticks = defaultdict(list)
        self.event_points = Counter()
        self.event_impulses = Counter()
        self.members = {}
        self.last_hits = set()
        self.signal_rows = 0
        self.emissions = defaultdict(list)
        self.latest = None
        self.room_only = self.positive = 0
        self.stills = []
        self.rgb_prev = None
        self.rgb_tick = -1
        self.rgb_codes = Counter()
        self.pcm_codes = Counter()
        self.texture = []
        self.appearance = Appearance(self.groups, self.main_groups()) if self.cook else None

    def main_groups(self):
        groups = set(self.groups.values())
        return _MAIN.get(self.key, groups-_NON_MEAL if self.cook else groups)

    def tick(self, i, row):
        require(i == len(self.phase), "missing signal tick")
        self.phase.append(row["phase"])
        if not self.cook:
            if not i:
                self.groups = _operations(row)
            for name in _ANCHORS.get(self.key, []):
                if name in row.get("temperature_C", {}):
                    self.groups.setdefault(name, name)
        hits = row["contacts_Ns"]
        present = set()
        other = False
        for name, impulse in hits.items():
            if impulse <= 0:
                continue
            present.add(name)
            if "ENRoom" in name:
                continue
            other = True
            if not self.events:
                continue
            if name not in self.members:
                a, sep, b = name.partition("/")
                self.members[name] = [k for k, test in self.events.items() if sep and test(a, b)]
            for k in self.members[name]:
                self.event_impulses[k] += impulse
                # Do not credit reset impacts with confirming a later action.
                if name not in self.last_hits and i > 1:
                    self.event_ticks[k].append(i)
                    point = (row["contacts"][name][1] if self.cook else row["contact_m"][name])
                    self.event_points[k] += int(point is not None)
        self.positive += int(bool(present))
        self.room_only += int(bool(present) and not other)
        self.last_hits = present
        if "sound_block" in row:
            self._sources(i, row)
        self.latest = row

    def _sources(self, i, row):
        sound = row["sound_block"]
        require(type(sound["end_sample"]) is int and sound["end_sample"] == i*BLOCK,
                "material sound clock mismatch")
        if self.cook or "lag_s" in sound:
            close(sound["lag_s"], 0, "material sound has nonzero lag")
        if self.material_audio and not self.cook:
            require(sound.get("version") == self.material_audio, "material audio revision mismatch")
        sources = sound["sources"]
        require(isinstance(sources, dict) and (i > 0 or not sources), "invalid material source inventory")
        if i:
            self.signal_rows += 1
        for name, source in sources.items():
            xyz, gain = (source["xyz_m"], source["gain"]) if isinstance(source, dict) else source
            require(name.startswith("en_") and _point(xyz) and 0 < gain <= .08,
                    "invalid material sound excitation")
            self.emissions[name].append(i)
        inputs = row.get("sound_inputs")
        if inputs is not None and "evaporated_g" in inputs:
            vapor, rate, speed = (inputs[k] for k in ("evaporated_g", "vapor_g_s", "immersed_speed_m_s"))
            require(all(math.isfinite(v) and v >= 0 for v in (vapor, rate, speed)),
                    "invalid measured audio input")
            close(vapor*HZ, rate, "material mass rate does not match audio interval")
            if i and self.latest is not None:
                # An emitting subset can be smaller than the entire batch.
                pairs = zip(row["pieces"], self.latest["pieces"])
                available = sum(max(0., a["vapor_g"]-b["vapor_g"]) for a,b in pairs)
                require(vapor <= available + 1e-7, "audio evaporation exceeds measured vapor increment")
            transmission = inputs.get("vapor_transmission", 1.)
            if transmission != 1.:
                require("oven" in row and "door" in row["oven"], "unexplained attenuation")
                close(transmission, .14+.86*row["oven"]["door"], "incorrect oven audio attenuation")
            for label, gain in (("en_surface_vapor", min(.048, 1.8*rate)*transmission),
                                ("en_wet_stir", min(.026, .060*max(0., speed-.002)))):
                require((label in sources) == (gain > 0), "material audio source does not match measured input")
                if gain > 0:
                    close(sources[label]["gain"], gain, "material gain mismatch")

    def pcm(self, decoded):
        """Consume one continuous interval ending on a control tick, in stereo sample order."""
        require(decoded.size % (BLOCK*2) == 0, "audio cuts a control interval")
        pcm = decoded.reshape(-1, BLOCK, 2)
        peak = np.max(np.abs(pcm.astype(np.int32)), axis=(1, 2))
        energy = np.mean(np.square(pcm, dtype=float), axis=1)
        stereo = np.count_nonzero(pcm[:,:,0] != pcm[:,:,1], axis=1)
        clipped = np.count_nonzero((pcm == 32767) | (pcm == -32768), axis=(1,2))
        for j, block in enumerate(pcm):
            if peak[j]:
                self.pcm_codes[hashlib.sha256(block.tobytes()).digest()] += 1
            self.pcm_features.append((int(peak[j]), float(energy[j,0]), float(energy[j,1]),
                                      int(stereo[j]), int(clipped[j])))

    def rgb(self, tick, rgb):
        """Measure changes only across time, never movement between simultaneous views."""
        if self.appearance:
            self.visible_rgb = rgb[2::4,2::4]
        tile = rgb[2::8, 2::8].astype(np.int16)
        if self.rgb_tick != tick:
            if self.rgb_prev is not None:
                self.texture.append(float(np.abs(tile-self.rgb_prev).mean()))
            self.rgb_prev, self.rgb_tick = tile, tick

    def surfaces(self, raw, indexed, owner):
        self.appearance.sample(self.visible_rgb, raw, indexed, owner)

    def frame(self, stat, raw, row, code):
        """Summarize verified masks and measured body histograms, independent of hot background."""
        self.rgb_codes[code] += 1
        if self.appearance:
            self.appearance.frame(stat, row)
        counts = stat["visible_samples"]
        heat = stat.pop("_surface_ranges", {})
        grouped = Counter()
        low, high = {}, {}
        for part, group in self.groups.items():
            pixels = counts.get(part, 0)
            if not pixels:
                continue
            grouped[group] += pixels
            if self.cook:
                if part not in heat:
                    continue
                mi, ma = heat[part]
            else:
                mi = ma = max(1, min(65535, round((row["temperature_C"][part]+273.15)*100)))
            low[group] = min(low.get(group, mi), mi)
            high[group] = max(high.get(group, ma), ma)
        self.stills.append((stat["tick"], stat["tag"], stat["rgb"], grouped, low, high))

    def _audio(self):
        data = np.asarray(self.pcm_features)
        require(len(data) == len(self.phase)-1 and len(data) > 0, "audio blocks differ from trace ticks")
        if self.signal_rows or self.material_audio:
            require(self.signal_rows == len(data), "material sound blocks missing from trace")
        active = data[:,0] > 0
        sound = {
            "interval_s": 1/HZ, "ticks": len(data), "nonzero_ticks": int(active.sum()),
            "nonzero_percent": round(100*float(active.mean()), 3),
            "rms_dBFS": [_decibels(v) for v in data[:,1:3].mean(axis=0)],
            "clipped_channel_samples": int(data[:,4].sum()),
            "stereo_difference_samples": int(data[:,3].sum()),
            "longest_exact_silence": _duration(~active),
            "most_repeated_nonzero_block": max(self.pcm_codes.values(), default=0),
            "distinct_nonzero_blocks": len(self.pcm_codes), "material_source_ticks": self.signal_rows,
            "sources": {}, "phase_intervals": {}, "contact_windows": {},
        }
        if active.sum() and not active[HZ:].any() and len(active) > HZ:
            self.issues.append("all nonzero PCM is confined to the first second")
        if len(self.pcm_codes) == 1 and active.sum() > 1:
            self.issues.append("identical nonzero PCM repeated across all active intervals")
        for name, ticks in self.emissions.items():
            idx = np.asarray(ticks)-1
            n = int(active[idx].sum())
            sound["sources"][name] = {"reported_ticks": len(idx), "nonzero_ticks": n,
                                      "first_end_s": ticks[0]/HZ, "last_end_s": ticks[-1]/HZ}
            if not n:
                self.issues.append(f"claimed source {name} has no nonzero PCM in any reported interval")
        groups = defaultdict(list)
        for tick, phase in enumerate(self.phase[1:]):
            groups[phase].append(tick)
        for name, ticks in groups.items():
            sound["phase_intervals"][name] = {"ticks": len(ticks), "nonzero_ticks": int(active[ticks].sum()),
                                              "peak_pcm": int(data[ticks,0].max())}
        # An onset is a positive impulse after absence or zero. The trailing two
        # blocks allow short propagation delays, never future contacts as causes.
        for name in self.events:
            ticks = self.event_ticks[name]
            matched = [i for i in ticks if np.any(active[i-1:i+2])]
            sound["contact_windows"][name] = {
                "positive_onsets": len(ticks), "point_samples": self.event_points[name],
                "positive_impulse_Ns": round(self.event_impulses[name], 8),
                "nonzero_at_or_within_100ms": len(matched),
                "first_end_s": ticks[0]/HZ if ticks else None,
                "last_end_s": ticks[-1]/HZ if ticks else None}
            if ticks and not matched:
                self.issues.append(f"all measured {name} onsets have silent PCM through the next two ticks")
        return sound

    def _surfaces(self):
        groups = sorted(set(self.groups.values()))
        main = self.main_groups()
        heat = {"role": "meal groups" if self.cook else "tracked operation bodies",
                "groups": {}, "main_groups": sorted(main), "review_frames": []}
        ticks = {}
        for i, tag, path, visible, low, high in self.stills:
            total = sum(visible[g] for g in main)
            ticks[i] = max(total, ticks.get(i, 0))
            if self.cook and tag != "sensor":
                heat["review_frames"].append({"tag": tag, "time_s": i/HZ, "rgb": path,
                                               "main_pixels": total, "visible_pixels": dict(visible)})
        for group in groups:
            seen = [(i, v[group]) for i, _, _, v, _, _ in self.stills if v[group]]
            span = [(lo[group], hi[group]) for _,_,_,_,lo,hi in self.stills if group in lo]
            heat["groups"][group] = {
                "parts": sum(g == group for g in self.groups.values()),
                "captures": len(seen), "max_pixels": max((px for _,px in seen), default=0),
                "first_seen_s": seen[0][0]/HZ if seen else None,
                "last_seen_s": seen[-1][0]/HZ if seen else None,
                "final_pixels": self.stills[-1][3][group],
                "visible_range_C": [round(min(a for a,b in span)*.01-273.15, 2),
                                    round(max(b for a,b in span)*.01-273.15, 2)] if span else None}
        heat.update(capture_ticks=len(ticks), main_visible_ticks=sum(v > 0 for v in ticks.values()),
                    final_main_pixels=sum(self.stills[-1][3][g] for g in main))
        if not groups:
            self.issues.append("no task body registered for independent temperature coverage")
        elif not heat["main_visible_ticks"]:
            self.issues.append("no primary target visible in calibrated thermal stream")
        elif self.cook and not heat["final_main_pixels"]:
            self.issues.append("final primary camera excludes the meal even if tools are visible")
        if self.key == "01C1":
            mixing = [x for x in heat["review_frames"] if x["tag"] in ("mixing", "whisked")]
            if mixing and not any(x["main_pixels"] for x in mixing):
                self.issues.append("no egg mixture visible in calibrated mixing or whisked frames")
        return heat

    def finish(self):
        sound, heat = self._audio(), self._surfaces()
        if self.positive == self.room_only:
            self.issues.append("no positive contact impulse outside background equipment")
        return {"schema": "en.content.1", "issues": self.issues, "audio": sound,
                "thermal": heat,
                "appearance": self.appearance.finish() if self.appearance else None,
                "rgb": {"distinct_images": len(self.rgb_codes), "captures": len(self.stills),
                        "inter_tick_median_abs_change_8bit": round(float(np.median(self.texture)),4)
                        if self.texture else None},
                "background_only_contact_ticks": self.room_only,
                "other_contact_ticks": self.positive-self.room_only,
                "scope": "Private diagnostics. Neither a score nor proof of sound source or visual quality."}
