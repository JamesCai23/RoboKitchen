"""Shape measured material excitations before the native stereo propagation.

The physics adapters supply positions and positive amplitude estimates. A
material selects the spectral response of an existing input. No task outcome,
action, phase, frame index or recipe can switch on a source. Parameters are
empirical approximations, with no microphone pressure calibration.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import zlib

import numpy as np

RATE = 48_000
BLOCK = RATE // 20
VERSION = "material-spectrum-1"


@dataclass(frozen=True)
class _Profile:
    # Passbands in Hz, sparse event density per second, event power fraction,
    # approximate gain at which the event density reaches its upper bound.
    body: tuple
    detail: tuple
    density: tuple
    share: float
    reference: float


_WATER = _Profile((115, 850), (550, 2050), (20, 155), .18, .026)
_STREAM = _Profile((420, 1540), (1250, 3650), (45, 690), .49, .032)
_VAPOR = _Profile((1950, 7350), (3550, 10900), (65, 940), .33, .048)
_SPRAY = _Profile((1150, 4350), (2100, 7250), (160, 1400), .27, .038)
_BRUSH = _Profile((625, 2150), (2400, 5100), (85, 720), .25, .023)
_CLOTH = _Profile((115, 625), (770, 1420), (60, 490), .10, .027)
_EDGE = _Profile((450, 2120), (2550, 6150), (60, 790), .45, .028)
_RACK = _Profile((260, 1350), (1910, 2490), (45, 510), .32, .026)
_HINGE = _Profile((105, 470), (680, 915), (60, 370), .28, .013)
_FIBER = _Profile((190, 1490), (2010, 6020), (40, 560), .36, .022)
_GRAIN = _Profile((790, 2680), (3080, 8500), (60, 1300), .56, .035)
_AIR = _Profile((65, 445), (0, 0), (0, 0), 0., .006)
_GENERAL = _Profile((150, 3150), (0, 0), (0, 0), 0., .08)

# Some channels append a measured body's name. An unrecognised active channel
# gets a conservative passband. Empty inputs never create a voice.
_PROFILES = (
    (_WATER, ("en_wet_stir", "en_ops_wet_motion", "en_appliance_sloshing_")),
    (_STREAM, ("en_ops_pour", "en_ops_measure", "en_ops_outlet", "en_fresh_drain",
               "en_fresh_drip", "en_appliance_decant", "en_appliance_screen_runoff",
               "en_appliance_glass_", "en_appliance_spill_tray", "en_appliance_shelf_runoff")),
    (_VAPOR, ("en_surface_vapor", "en_appliance_vapor_", "en_appliance_vent")),
    (_SPRAY, ("en_fresh_spray_", "en_appliance_recirculation")),
    (_BRUSH, ("en_oven_brush", "en_ops_brush", "en_ops_scrub_")),
    (_CLOTH, ("en_ops_cloth", "en_ops_worktop", "en_ops_blade_rub", "en_ops_rest_rub",
              "en_appliance_terry", "en_fresh_wipe")),
    (_EDGE, ("en_oven_fork", "en_oven_knife", "en_oven_lame", "en_oven_dock",
             "en_fresh_rind", "en_appliance_scrape_")),
    (_RACK, ("en_oven_slide", "en_ops_rest", "en_appliance_grid_", "en_appliance_enamel_")),
    (_HINGE, ("en_oven_hinge", "en_fresh_bearing", "en_fresh_lid")),
    (_FIBER, ("en_appliance_crease_", "en_appliance_carton_", "en_appliance_crate_")),
    (_GRAIN, ("en_fresh_grain", "en_fresh_salt")),
    (_AIR, ("en_oven_vent", "en_oven_tray_air", "en_appliance_hot_air")),
)


def _profile(name):
    for profile, prefixes in _PROFILES:
        if name.startswith(prefixes):
            return profile
    return _GENERAL


@lru_cache(maxsize=32)
def _filter(band):
    """Unit expected noise power for this passband, independent of the block."""
    from scipy.signal import butter, sosfreqz
    sos = butter(2, band, btype="bandpass", fs=RATE, output="sos")
    _, response = sosfreqz(sos, worN=4096)
    sos[0, :3] /= np.sqrt(np.mean(np.abs(response)**2))
    return sos


class _Voice:
    def __init__(self, name):
        self.profile = _profile(name)
        seed = zlib.crc32(name.encode("utf-8"))
        # Keep the original continuous draw stream separate from grain timing.
        self.noise = np.random.default_rng(seed)
        self.events = np.random.default_rng([seed, 7937])
        self.state = {}

    def _band(self, band, samples):
        from scipy.signal import sosfilt
        sos = _filter(band)
        if band not in self.state:
            self.state[band] = np.zeros((len(sos), 2))
        output, self.state[band] = sosfilt(sos, samples, zi=self.state[band])
        return output

    def render(self, gain, n):
        """Continuous causal response with sparse, zero-mean pressure variations."""
        profile = self.profile
        bed = self._band(profile.body, self.noise.normal(size=n))
        if not profile.share:
            return bed
        lo, hi = profile.density
        # Gain already encodes measured flow, vapor flux or mechanical work.
        # Use it only for event density. The native mixer applies it once.
        probability = (lo + (hi-lo)*min(1., gain/profile.reference)) / RATE
        u = self.events.random(n)
        grains = ((u < probability*.5).astype(float) -
                  (u > 1.-probability*.5).astype(float)) / math.sqrt(probability)
        texture = self._band(profile.detail, grains)
        return math.sqrt(1.-profile.share)*bed + math.sqrt(profile.share)*texture


class _Streams:
    """Route each actual native mixer draw. Keep native RNG calls intact."""

    def __init__(self, native, order, added, voices):
        self.native = native
        self.order = iter(order)
        self.added = added
        self.voices = voices

    def normal(self, *args, **kwargs):
        key = next(self.order, None)
        if key is None:
            raise RuntimeError("extra native continuous audio draw")
        if key not in self.added:
            return self.native.normal(*args, **kwargs)
        if args or kwargs != {"size": BLOCK}:
            raise RuntimeError("native material audio draw changed")
        return self.voices[key].render(self.added[key][1], BLOCK)


class TickMicrophone:
    """One 50 ms native microphone block per measured material update."""

    def __init__(self, microphone):
        if microphone.samples != 0:
            raise ValueError("audio hook must precede the first physical step")
        self.original = microphone
        self.pending = None
        self.previous = 0.
        self.extra = set()
        self.streams = {}

    def __getattr__(self, name):
        return getattr(self.original, name)

    def advance(self, dt, ear, yaw, hits, continuous):
        if self.pending is not None:
            raise RuntimeError("microphone block already pending")
        if not math.isfinite(dt) or abs(dt-.05) > 1.e-6:
            raise RuntimeError("expected one 20 Hz material interval per audio block")
        self.pending = (dt, np.array(ear, copy=True), float(yaw), dict(hits), dict(continuous))

    def capture(self, *args, **kwargs):
        if self.pending is not None:
            raise RuntimeError("microphone readback before material update")
        return self.original.capture(*args, **kwargs)

    def commit(self, row, added):
        if self.pending is None:
            raise RuntimeError("missing native microphone block")
        dt, ear, yaw, hits, base = self.pending
        if not math.isfinite(row["t"]) or abs(row["t"]-self.previous-dt) > 1.e-6:
            raise RuntimeError("audio clock divergence")
        if any(key in base for key in added):
            raise ValueError("cannot replace native sound source")
        material = {}
        for name, (xyz, gain) in added.items():
            if not isinstance(name, str) or not name.startswith("en_"):
                raise ValueError("added audio sources must have en_ prefix")
            pos = np.asarray(xyz, dtype=float)
            if pos.shape != (3,) or not np.isfinite(pos).all() or not 0. < gain <= .08:
                raise ValueError("invalid material audio signal")
            material[name] = (pos, float(gain))
        mic = self.original
        for name in material:
            if name not in self.streams:
                self.streams[name] = _Voice(name)
        # Preserve the existing retirement policy. Neither filter history nor
        # a past delay buffer may reappear when an intermittent source returns.
        for name in self.extra - material.keys():
            mic.sources.pop(name, None)
            self.streams[name].state.clear()
        if material:
            continuous = {**base, **material}
            order = [k for k, (_, g) in continuous.items() if g > 0. or k in mic.sources]
            native = mic.rng
            hooks = _Streams(native, order, material, self.streams)
            mic.rng = hooks
            try:
                mic.advance(dt, ear, yaw, hits, continuous)
                if next(hooks.order, None) is not None:
                    raise RuntimeError("native audio draw order changed")
            finally:
                mic.rng = native
        else:
            mic.advance(dt, ear, yaw, hits, base)
        self.extra = set(material)
        self.previous = row["t"]
        self.pending = None
        if mic.samples != round(row["t"]*RATE):
            raise RuntimeError("physical clock and audio index disagree")
