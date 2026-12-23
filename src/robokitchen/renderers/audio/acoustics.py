"""Causal pan microphone, shared by the policy interface and film renderer.

The state-to-source gains are uncalibrated. The simulator supplies mass and
energy rates. Waveforms are procedural, with no recording or recipe clock.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.signal import butter, freqz, lfilter

RATE = 48000


def _band(lo, hi):
    # Normalise each noise colour once, not per utterance or per recipe.
    b, a = butter(1, [lo, hi], btype="bandpass", fs=RATE)
    _, h = freqz(b, a, worN=4096)
    return b / np.sqrt(np.mean(abs(h) ** 2)), a


_FILTERS = [
    _band(60, 340),
    _band(155, 1050),
    _band(2100, 10200),
    _band(810, 3850),
    _band(3200, 13200),
    butter(2, 1050, fs=RATE),
]


@dataclass(frozen=True)
class Emission:
    fire: float
    bubble: float
    fry: float
    steam: float
    spray: float
    stream: float
    lid: float
    land: int
    lift: int
    lid_change: int
    push: bool
    vent: float
    crackle: float
    season: float


class Transducer:
    """Read one completed solver tick. SI power, grams, cm² and degrees Celsius."""

    def __init__(self):
        self.previous = {}

    def read(self, r, dt):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("invalid timestep")
        p = self.previous

        def rate(key):
            return max(0.0, (r.get(key, 0.0) - p.get(key, 0.0)) / dt)

        # The rounds experiment records the cumulative mass evaporated. In the
        # lidded experiment it is split across headspace, runoff and exhaust.
        def total(x):
            return (
                x.get("vapor_g", 0.0) + x.get("vent_g", 0.0) + x.get("condensed_g", 0.0)
            )

        flux = max(0.0, (total(r) - total(p)) / dt)
        juice = rate("released_g")
        lid = int(r.get("lid", 0))
        change = lid - int(p.get("lid", 0))
        contact = int(r.get("contact", r.get("searing", 0)))
        dc = contact - int(p.get("contact", p.get("searing", 0)))
        watts = rate("pan_food_J" if "pan_food_J" in r else "food_J")
        wet = max(0.0, r.get("pan_water_g", 0.0))
        oil = max(0.0, r.get("pan_oil_g", r["oil_g"]) + r.get("coat_g", 0.0))
        area = max(0.0, r.get("contact_cm2", r.get("area_cm2", 0.0)))
        hot = max(0.0, min(1.0, (r["pan_C"] - 82.0) / 53.0))
        water = sqrt(wet / (wet + 0.3))
        fat = oil / (oil + 0.85)
        load = sqrt(area / (area + 18.0))
        drive = hot * sqrt(watts / (watts + 300.0)) * load if contact else 0.0
        vapor = sqrt(flux / (flux + 0.14))
        bubbles = hot * water * min(1.0, vapor + 2.0 * juice)
        fry = drive * (0.12 + 0.88 * vapor) * (0.46 + 0.94 * fat) * (1.0 - 0.79 * water)
        water_in = rate("added_g")
        oil_in = r["pour_g"] / dt if "pour_g" in r else rate("oil_g")
        spray = r.get("spray_g", 0.0) / dt
        release = p.get("vapor_g", 0.0) if change < 0 else 0.0
        push = r.get("press_N", 0.0) > 0.05 >= p.get("press_N", 0.0)
        season = rate("salt_g") + rate("pepper_g")
        self.previous = dict(r)
        return Emission(
            sqrt(max(0.0, r["burner_W"]) / 1900.0),
            bubbles,
            fry,
            hot * vapor * (0.24 * load + 0.9 * water),
            min(1.0, spray / 1.1),
            min(1.0, sqrt((water_in + 0.55 * oil_in) / 18.0)),
            lid,
            max(0, dc),
            max(0, -dc),
            change,
            push,
            min(1.0, sqrt(release / 0.3)),
            fry * (0.3 + fat) + bubbles * 0.34,
            min(1.0, sqrt(season / 0.3)),
        )


class Microphone:
    """One fixed stereo listening position. Output is float32 [samples, 2]."""

    def __init__(self, seed=0):
        shots, air = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(shots)
        self.background = np.random.default_rng(air)
        self.turbulence = np.zeros(1)
        self.source = Transducer()
        self.filters = [np.zeros((len(a) - 1, 2)) for _, a in _FILTERS]
        self.gain = np.zeros(7)
        self.pending = np.zeros((RATE // 2, 2))
        self.echo = np.zeros((1741, 2))
        self.pcm = np.empty((0, 2), dtype=np.float32)

    def _colour(self, k, signal):
        x, self.filters[k] = lfilter(*_FILTERS[k], signal, axis=0, zi=self.filters[k])
        return x

    def _add(self, signal, i=0, pan=None):
        if pan is None:
            pan = self.rng.uniform(-0.45, 0.45)
        n = min(len(signal), len(self.pending) - i)
        self.pending[i : i + n] += signal[:n, None] * [sqrt(1.0 - pan), sqrt(1.0 + pan)]

    def _strike(self, lid, level):
        # A few decaying inharmonic modes excited by an impact. Small random
        # changes in contact point vary their relative strengths.
        rng = self.rng
        t = np.arange(int(RATE * (0.35 if lid else 0.105))) / RATE
        modes = (
            [(343, 0.085), (1047, 0.062), (1895, 0.049), (3533, 0.04), (5421, 0.031)]
            if lid
            else [(219, 0.022), (727, 0.021), (2294, 0.019), (4610, 0.012)]
        )
        sound = np.zeros_like(t)
        for j, (f, tau) in enumerate(modes):
            sound += (
                rng.uniform(0.46, 1.0)
                * np.exp(-t / tau)
                * np.sin((2 * np.pi * f * rng.uniform(0.984, 1.016)) * t)
                / (1 + 0.27 * j)
            )
        sound += 0.6 * rng.standard_normal(len(t)) * np.exp(-t / 0.003)
        self._add(level * sound, pan=rng.uniform(-0.12, 0.12))

    def _events(self, s, n):
        rng = self.rng
        # Short, independently panned droplet bursts with a pitched onset.
        # Intensity and rate vary independently to avoid a looped hiss.
        mu = (
            (106 * s.crackle + 34 * s.bubble + 18 * s.stream + 92 * s.season) * n / RATE
        )
        for _ in range(rng.poisson(mu)):
            i = rng.integers(n)
            low = (
                rng.random() * (mu + 1.0e-15)
                < (34 * s.bubble + 18 * s.stream) * n / RATE
            )
            tau = rng.uniform(0.003, 0.011) if low else np.exp(rng.uniform(-7.45, -5.2))
            f = rng.uniform(250, 890) if low else rng.uniform(1800, 8100)
            t = np.arange(int(6 * RATE * tau)) / RATE
            v = rng.standard_normal(len(t))
            pulse = np.sin(2 * np.pi * f * t * (1.0 + 0.05 * t / tau))
            if not low:
                v = np.diff(v, prepend=0.0) * 0.67
            env = np.exp(-t / tau) * (1.0 - np.exp(-t / 0.000075))
            gain = (0.032 + 0.116 * rng.random() ** 3) * (1.0 - 0.84 * s.lid)
            self._add(gain * env * (0.66 * v + pulse * (0.82 if low else 0.45)), i)
        if s.lid_change:
            self._strike(True, 0.113 if s.lid_change > 0 else 0.071)
            if s.vent:
                t = np.arange(int(RATE * 0.36)) / RATE
                hiss = np.diff(rng.standard_normal(len(t) + 1))
                self._add(
                    0.043
                    * s.vent
                    * hiss
                    * np.exp(-t / 0.078)
                    * (1.0 - np.exp(-t / 0.003))
                )
        if s.lift or s.land or s.push:
            t = np.arange(int(RATE * 0.135)) / RATE
            noise = rng.standard_normal(len(t))
            if s.land:
                # A soft landing and short extra hiss as a fresh face wets.
                pulse = np.sin(2 * np.pi * (184 - 380 * t) * t) * np.exp(-t / 0.013)
                hiss = noise * np.exp(-t / 0.055) * (1.0 - np.exp(-t / 0.003))
                self._add(0.093 * pulse + (0.012 + 0.071 * s.fry) * hiss)
            if s.lift:
                scrape = lfilter([0.18, 0.0, -0.18], [1.0, -1.45, 0.67], noise)
                self._add(0.026 * scrape * np.exp(-(((t - 0.032) / 0.025) ** 2)))
            self._strike(False, rng.uniform(0.012, 0.034) if not s.push else 0.018)

    def render(self, s, n):
        """Only source controls are retimed for edited films. Hz are unchanged."""
        if not 1 <= n <= RATE // 5:
            raise ValueError("expected 1 to 9600 audio frames")
        self._events(s, n)
        # Control smoothing, including a low-pass crossfade when covered.
        target = np.array(
            [
                0.010 * s.fire,
                0.031 * s.bubble,
                0.049 * s.fry,
                0.032 * s.steam,
                0.021 * s.spray,
                0.024 * s.stream,
                s.lid,
            ]
        )
        fade = np.exp(-np.arange(1, n + 1)[:, None] / (RATE * 0.018))
        level = target + (self.gain - target) * fade
        self.gain = level[-1].copy()
        # Keep the diffuse bed phase aligned across paired trials, even if one
        # control generates extra impacts. Low-rate turbulence varies the hiss.
        noise = self.background.standard_normal((n, 7))
        pole = np.exp(-1.0 / (0.037 * RATE))
        gust, self.turbulence = lfilter(
            [sqrt(1.0 - pole * pole)], [1.0, -pole], noise[:, 6], zi=self.turbulence
        )
        ripple = 1.0 + 0.28 * np.tanh(gust[:, None])
        pair = 0.66 * noise[:, 0:1] + 0.75 * noise[:, 1:3]
        other = 0.77 * noise[:, 3:4] + 0.64 * noise[:, 4:6]
        fire = self._colour(0, other) * level[:, 0:1]
        boil = self._colour(1, pair) * (level[:, 1:2] + level[:, 5:6])
        fry = self._colour(2, pair) * level[:, 2:3]
        steam = self._colour(3, other) * (level[:, 3:4] + 0.57 * level[:, 5:6])
        spray = self._colour(4, other) * level[:, 4:5]
        pot = boil + ripple * (fry + steam) + spray
        lid = level[:, 6:7]
        # Impacts excite the exterior of the cookware. The flame is outside.
        sound = (
            fire
            + (1 - 0.9 * lid) * pot
            + 0.52 * lid * self._colour(5, pot)
            + self.pending[:n]
        )
        # Short, quiet early reflections. No scene acoustic ray tracing.
        buf = np.vstack((self.echo, sound))
        out = (
            sound
            + 0.14 * buf[1090 : 1090 + n, ::-1]
            + 0.086 * buf[663 : 663 + n]
            + 0.048 * buf[:n, ::-1]
        )
        self.echo = buf[-len(self.echo) :].copy()
        self.pending[:-n] = self.pending[n:]
        self.pending[-n:] = 0.0
        self.pcm = (0.89 * np.tanh(1.65 * out)).astype("f")
        return self.pcm

    def step(self, row, dt):
        return self.render(self.source.read(row, dt), round(RATE * dt))

    def observation(self):
        return {"audio": self.pcm.copy(), "audio_hz": RATE}


def raw16(pcm):
    return np.rint(32767 * np.clip(pcm, -1.0, 1.0)).astype("<i2").tobytes()
