"""Bounded, causal egocentric stereo. No semantic event labels in public observations."""

import wave
from collections import deque
from pathlib import Path

import numpy as np

from .spatial import RATE, Contact, Contacts, Emitter


def material(key):
    for prefix, kind in (
        ("robot", "steel"),
        ("knife", "steel"),
        ("board", "wood"),
        ("bottle", "glass"),
        ("fridge", "seal"),
        ("freezer", "seal"),
        ("table", "wood"),
        ("skillet", "steel"),
        ("wok", "steel"),
        ("spatula", "steel"),
        ("tote", "cloth"),
    ):
        if key.startswith(prefix):
            return kind
    return "plastic"


class Microphone:
    def __init__(self, seed=17):
        self.rng = np.random.default_rng(seed)
        self.contacts = Contacts(seed, limit=8)
        self.sources = {}
        self.pcm = deque(maxlen=80)
        self.previous = set()
        self.last = 0
        self.samples = 0

    def advance(self, dt, ear, yaw, hits, continuous):
        n = round(dt * RATE)
        events = []
        for pair, (impulse, point) in hits.items():
            # Closing speed is an estimate from the total manifold impulse.
            # Gate sustained contacts so static supports do not ring continuously.
            if pair not in self.previous and impulse > 0.002:
                events.append(
                    Contact(
                        tuple(map(material, pair)),
                        tuple(point),
                        impulse,
                        min(1.5, impulse / 0.25),
                    )
                )
        self.previous = set(hits)
        pcm = self.contacts.step(events, n, ear, yaw)
        for key, (position, gain) in continuous.items():
            if gain <= 0 and key not in self.sources:
                continue
            if key not in self.sources:
                self.sources[key] = Emitter()
            noise = self.rng.normal(size=n)
            if key == "tap":
                noise = np.convolve(noise, [0.2, 0.6, 0.2], "same")
            pcm += self.sources[key].step(
                noise * min(0.08, max(0, gain)), position, ear, yaw
            )
        self.samples += n
        self.pcm.append(np.rint(np.tanh(pcm) * 32767).astype("<i2"))

    def capture(self, root, prefix, t):
        end = self.samples
        start = max(0, end - 4 * RATE, self.last)
        filename = None
        if end > start:
            filename = prefix + ".wav"
            audio = np.concatenate(self.pcm)[-(end - start) :]
            with wave.open(str(Path(root) / filename), "wb") as f:
                f.setnchannels(2)
                f.setsampwidth(2)
                f.setframerate(RATE)
                f.writeframes(audio.tobytes())
        gap = max(0, start - self.last) / RATE
        self.last = end
        return {
            "available": bool(filename),
            "path": filename,
            "encoding": "pcm_s16le",
            "sample_rate_hz": RATE,
            "channels": 2,
            "start_s": t - (end - start) / RATE,
            "end_s": t,
            "gap_s": gap,
        }
