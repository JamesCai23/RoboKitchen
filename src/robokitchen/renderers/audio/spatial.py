"""Material excitations and moving stereo receivers, SI units, no scene names."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfreqz

RATE = 48000

# Approximate modal frequencies (Hz), 1/e decay (s), contact noise band and gain.
MODES = {
    "wood": ((126, 244, 423, 680), 0.035, (105, 2240), 1.0),
    "glass": ((623, 1482, 2135, 3180), 0.112, (490, 8450), 0.81),
    "steel": ((179, 421, 781, 1538, 3504), 0.089, (200, 7700), 0.92),
    "rack": ((380, 762, 915, 1710, 2427), 0.058, (510, 9800), 0.71),
    "seal": ((76, 128, 239), 0.045, (45, 700), 1.18),
    "cloth": ((96, 158, 211), 0.019, (96, 610), 0.53),
    "plastic": ((264, 580, 967), 0.032, (200, 4800), 0.81),
}


def band(rng, n, lo, hi):
    sos = butter(2, [lo, hi], btype="bandpass", fs=RATE, output="sos")
    _, s = sosfreqz(sos, worN=4096)
    return sosfilt(sos, rng.normal(size=n)) / np.sqrt(np.mean(abs(s) ** 2))


def impact(rng, pair, impulse_Ns, normal_m_s):
    """Either body can excite the other. Positive normal speed is closing."""
    if impulse_Ns < 0 or not np.isfinite(impulse_Ns + normal_m_s):
        raise ValueError("Invalid contact")
    t = np.arange(int(0.55 * RATE)) / RATE
    out = np.zeros_like(t)
    work = 0.5 * impulse_Ns * max(0.0, normal_m_s)
    if not work:
        return out
    for material in pair:
        hz, tau, noise, gain = MODES[material]
        strike = band(rng, len(t), *noise) * np.exp(-t / (tau * 0.19)) * 0.48
        for j, f in enumerate(hz):
            tone = np.sin(2 * np.pi * f * rng.uniform(0.985, 1.015) * t)
            strike += tone * np.exp(-t * (1 + 0.26 * j) / tau) / (1 + 0.75 * j)
        out += gain * strike
    return out * (1 - np.exp(-t / 0.0006)) * 0.49 * np.sqrt(work / (work + 0.34))


def arrests(points, hz, mass_kg, threshold=0.035):
    """Estimate impulses at abrupt loss/reversal of velocity, not applied loads."""
    v = np.diff(points, axis=0) * hz
    dv = v[:-1] - v[1:]
    delta = np.linalg.norm(dv, axis=1)
    incoming = np.sum(v[:-1] * dv, axis=1) / np.maximum(delta, 1e-10)
    # Reject steady curvature, starting from rest and ongoing free fall.
    shock = np.where((incoming > threshold) & (delta > 0.18 * incoming), delta, 0.0)
    ids = (
        find_peaks(
            np.r_[0.0, shock, 0.0], height=threshold, distance=max(1, round(hz * 0.045))
        )[0]
        - 1
    )
    return [((i + 1) / hz, float(mass_kg * delta[i]), float(incoming[i])) for i in ids]


def cloth_activity(points, triangles, hz):
    """Intrinsic fold and stretch rates for a fixed-topology triangular cloth."""
    f = np.asarray(triangles)
    half = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    edges, idx = np.unique(half, axis=0, return_inverse=True)
    nbr = np.argsort(idx.ravel())
    adjacent = np.flatnonzero(np.diff(idx.ravel()[nbr]) == 0)
    left, right = nbr[adjacent] // 3, nbr[adjacent + 1] // 3
    prev = None
    drive = [0.0]
    for p in points:
        p = np.asarray(p, dtype=float)
        x, y, z = p[f].transpose(1, 0, 2)
        unit = np.cross(y - x, z - x)
        unit /= np.maximum(1e-12, np.linalg.norm(unit, axis=1, keepdims=True))
        bend = np.linalg.norm(unit[left] - unit[right], axis=1)
        length = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
        if prev is not None:
            fold = np.mean(abs(bend - prev[0])) if len(bend) else 0.0
            strain = np.mean(abs(length - prev[1]) / np.maximum(prev[1], 1e-7))
            drive.append(hz * (fold + 3 * strain))
        prev = bend, length
    return np.array(drive)


def envelope(values, n):
    return np.interp(np.arange(n), np.arange(len(values)) * n / len(values), values)


def mechanism(rng, p, load, hz, style):
    # Nonuniform friction from rail motion and hinge motion. No velocity -> silence.
    speed = np.linalg.norm(np.gradient(p, axis=0), axis=1) * hz
    n = round(len(p) * RATE / hz)
    speed = envelope(np.maximum(speed - 0.001, 0), n)
    level = np.tanh(2.1 * speed) * (0.48 + 0.52 * np.tanh(abs(envelope(load, n)) / 4.0))
    u = band(rng, n, 48, 440)
    grit = band(rng, n, 930, 4700)
    if style == "rail":
        tooth = np.cos(np.cumsum(speed) * 2 * np.pi / (0.008 * RATE))
        return level * (0.046 * u + 0.013 * grit) * (0.87 + 0.22 * tooth)
    phase = 2 * np.pi * np.cumsum(102 + 77 * speed) / RATE
    flutter = band(rng, n, 5, 23)
    return level * (
        0.018 * u
        + 0.003 * grit
        + 0.012 * np.sin(phase + 0.13 * flutter)
        + 0.006 * np.sin(2.07 * phase)
    )


def rustle(rng, activity, hz):
    n = round(len(activity) * RATE / hz)
    envelope_rms = envelope(np.tanh(np.maximum(activity - 0.003, 0) * 3.2), n)
    flutter = np.clip(0.76 + 0.34 * band(rng, n, 6, 54), 0, 1.8)
    base = 0.028 * band(rng, n, 150, 1170) + 0.014 * band(rng, n, 1550, 8050)
    # Short fibre releases occur more often when the cloth is folding.
    crackle = np.zeros(n)
    for i in np.flatnonzero(rng.random(n) < envelope_rms * 85 / RATE):
        burst = band(rng, 480, 1600, 8910) * np.exp(-np.arange(480) / 92)
        crackle[i : i + 480] += burst[: min(n - i, 480)] * rng.uniform(0.018, 0.083)
    return envelope_rms * (flutter * base + crackle)


@dataclass
class Sound:
    name: str
    pcm: np.ndarray
    xyz: np.ndarray  # one point or positions uniformly sampled over the clip


def path(x, n):
    x = np.atleast_2d(x)
    if x.shape[1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("Invalid XYZ")
    return np.stack(
        [np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(p)), p) for p in x.T],
        axis=-1,
    )


def response(src, listener, yaw):
    """Distance attenuation, shadow at the far ear and fractional travel time."""
    delta = src - listener
    d = np.linalg.norm(delta, axis=-1)
    right = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)], axis=-1)
    side = np.sum(delta * right, axis=-1) / np.maximum(d, 0.001)
    pan = np.clip(0.86 * side, -0.86, 0.86)
    gain = (
        np.stack([np.sqrt(1 - pan), np.sqrt(1 + pan)], axis=-1)
        / np.hypot(0.43, d)[..., None]
    )
    time = (
        np.stack(
            [
                np.linalg.norm(delta + right * 0.0875, axis=-1),
                np.linalg.norm(delta - right * 0.0875, axis=-1),
            ],
            axis=-1,
        )
        / 343
    )
    shadow = np.stack([np.maximum(0.0, side), np.maximum(0.0, -side)], axis=-1)
    return gain, time, shadow


def render(sound, listener, yaw, planes=()):
    """Mono world source -> 48 kHz stereo, with optional first image reflections.

    Positions and heading in radians are uniform trajectories over this sound.
    Planes are (axis index, coordinate in m, reflection amplitude).
    """
    a = sound.pcm
    n = len(a)
    m = max(2, round(n / 240))
    origin = path(sound.xyz, m)
    head = path(listener, m)
    theta = np.unwrap(np.atleast_1d(yaw))
    direction = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(theta)), theta)
    low = sosfilt(butter(2, 2300, fs=RATE, output="sos"), a)
    pcm = np.zeros((n, 2), dtype="f")
    index = np.arange(n, dtype=float)
    knots = np.linspace(0, n - 1, m)
    for axis, wall, level in [(None, 0, 1), *planes]:
        src = origin.copy()
        if axis is not None:
            src[:, axis] = 2 * wall - src[:, axis]
        gain, delay, shadow = response(src, head, direction)
        for ear in range(2):
            samples = index - np.interp(index, knots, delay[:, ear]) * RATE
            lp = np.interp(samples, index, low, left=0, right=0)
            if axis is None:
                dry = np.interp(samples, index, a, left=0, right=0)
                lp = dry + (lp - dry) * (0.66 * np.interp(index, knots, shadow[:, ear]))
            pcm[:, ear] += level * np.interp(index, knots, gain[:, ear]) * lp
    return pcm


class Emitter:
    """Continuous mono blocks with per-ear delay and high-frequency shadow.

    Create one per independent source. Feed silence until its final delay tail
    has played out. Delay memory covers a 10 m room.
    """

    def __init__(self):
        self.prev = None
        self.history = np.zeros((1536, 2))
        self.z = np.zeros((1, 2))
        self.sos = butter(2, 2300, fs=RATE, output="sos")

    def step(self, mono, source, ear, yaw):
        state = np.array(response(np.asarray(source), np.asarray(ear), yaw))
        if not np.all(np.isfinite(state)) or state[1].max() * RATE >= len(self.history):
            raise ValueError("Outside delay buffer")
        if self.prev is None:
            self.prev = state
        fade = np.linspace(0, 1, len(mono) + 1)[1:, None]
        g, delay, shade = self.prev[:, None, :] + (state - self.prev)[:, None, :] * fade
        self.prev = state
        low, self.z = sosfilt(self.sos, mono, zi=self.z)
        data = np.vstack((self.history, np.column_stack((mono, low))))
        self.history[:] = data[-len(self.history) :]
        index = len(self.history) + np.arange(len(mono))[:, None] - delay * RATE
        j = index.astype(int)
        # Causal propagation even when exactly coincident with one ear.
        samples = (
            data[j]
            + (data[np.minimum(j + 1, len(data) - 1)] - data[j])
            * (index - j)[..., None]
        )
        return g * (
            samples[:, :, 0] + 0.66 * shade * (samples[:, :, 1] - samples[:, :, 0])
        )


class Hood:
    def __init__(self, seed=91):
        self.rng = np.random.default_rng(seed)
        self.phase = 0.0
        self.rpm = 0.0
        self.z = np.zeros((2, 2))
        self.sos = butter(2, [54, 460], btype="bandpass", fs=RATE, output="sos")

    def step(self, n, flow):
        target = flow / 432
        motor = target + (self.rpm - target) * np.exp(
            -np.arange(1, n + 1) / (RATE * 0.22)
        )
        self.rpm = motor[-1]
        phase = self.phase + np.cumsum(motor) * (2 * np.pi * 119 / RATE)
        self.phase = phase[-1] % (2 * np.pi)
        noise = self.rng.normal(size=n)
        wind, self.z = sosfilt(self.sos, noise, zi=self.z)
        return motor * (0.062 * wind + 0.0014 * noise + 0.006 * np.sin(phase))


@dataclass(frozen=True)
class Contact:
    """A contact onset, after accumulating manifold impulses for one body pair."""

    materials: tuple[str, str]
    xyz: tuple[float, float, float]
    impulse_Ns: float
    closing_m_s: float
    offset_s: float = 0.0


class Contacts:
    """Block input for a host physics loop providing impacts in world coordinates."""

    def __init__(self, seed=0, limit=24):
        if limit < 1:
            raise ValueError("No voices")
        self.seed, self.limit = seed, limit
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.voices = []

    def step(self, events, n, ear, yaw):
        if not 0 < n <= RATE:
            raise ValueError("Block length")
        incoming = []
        for e in events:
            if (
                not 0 <= e.offset_s < n / RATE
                or len(e.materials) != 2
                or any(k not in MODES for k in e.materials)
            ):
                raise ValueError("Invalid event offset or material")
            if (
                e.impulse_Ns < 0
                or not np.isfinite([*e.xyz, e.impulse_Ns, e.closing_m_s]).all()
            ):
                raise ValueError("Invalid impact")
            if e.impulse_Ns > 0 and e.closing_m_s > 0:
                incoming.append(e)
        for e in sorted(
            incoming, key=lambda c: c.impulse_Ns * c.closing_m_s, reverse=True
        )[: self.limit]:
            signal = impact(self.rng, e.materials, e.impulse_Ns, e.closing_m_s)
            self.voices.append(
                (Emitter(), e.xyz, np.pad(signal, (int(e.offset_s * RATE), 1536)))
            )
        out = np.zeros((n, 2))
        keep = []
        for voice, pos, wave in self.voices[-self.limit :]:
            dry = wave[:n] if len(wave) >= n else np.pad(wave, (0, n - len(wave)))
            out += voice.step(dry, pos, ear, yaw)
            if len(wave) > n:
                keep.append((voice, pos, wave[n:]))
        self.voices = keep
        return out
