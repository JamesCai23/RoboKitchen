"""10M contact acoustics. Only the solver substeps feed Sound.tick."""
import math
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation
from .spec import MASS, PATH, ROOT, SEED, rack_shape

# Acoustic deadband in m/s for both closing and slip. Supported solver
# jitter moves less than 0.1 mm per 1/60 s step at the contact patch.
MOTION_FLOOR = .005


@lru_cache(maxsize=512)
def _body(path):
    # The translating pressure face and the load-bearing shoe are separate.
    for key, root in PATH.items():
        if path == root or path.startswith(root + '/'):
            return key
    if path.startswith(ROOT + '/Jamb'):
        return 'jamb'
    if rack_shape(path):
        return 'rack'
    return 'stone' if path.startswith('/World/Quartz/') else 'room'


def _motion(previous, poses, dt):
    keys = tuple(poses)
    before, after = (np.array([x[k] for k in keys]) for x in (previous, poses))
    omega = (Rotation.from_quat(after[:, 3:]) *
             Rotation.from_quat(before[:, 3:]).inv()).as_rotvec() / dt
    return dict(zip(keys, zip(after[:, :3], (after[:, :3] - before[:, :3]) / dt, omega)))


def _velocity(motion, body, point):
    if body not in motion:
        return 0.
    center, linear, spin = motion[body]
    x, y, z = point - center
    a, b, c = spin
    return linear + (b*z-c*y, c*x-a*z, a*y-b*x)


class Sound:
    def __init__(self, observe=None):
        self.observe = observe
        self.pose = self.loaded = None
        self.motion = {}
        self.rng = np.random.default_rng(SEED)
        t=np.arange(12000)/48000
        self.modes={k:sum(am*np.sin(2*np.pi*f*t*r)*np.exp(-t/tau*(1+.45*i)) for i,(am,r) in enumerate(((.53,1),(.26,2.41),(.14,3.8),(.07,6.13)))) for k,f,tau in [('hot',451,.061),('cold',714,.085),('door',173,.072),('dull',97,.015)]}
        self.tail=np.zeros((15000,2))

    def _contacts(self, row):
        poses, dt = row['pose'], row['dt_s']
        motion = _motion(self.pose or poses, poses, dt)
        pairs = {}
        for a, b, pt, n, impulse, _ in row['contact']:
            a, b = _body(a), _body(b)
            normal = np.asarray(n)
            j = abs(normal @ impulse)
            if j <= 0 or a == b:
                continue
            # PhysX normal points toward collider 0. Use incoming velocity
            # even when the solver already stopped or rebounded this step.
            v = _velocity(motion, a, pt) - _velocity(motion, b, pt)
            prev = self.motion or motion
            u = _velocity(prev, a, pt) - _velocity(prev, b, pt)
            vn = v @ normal
            vt = v - vn * normal
            key = tuple(sorted((a, b)))
            sums = pairs.setdefault(key, np.zeros(4))
            sums += j * np.array([1., pt[0], max(0., -u @ normal, -vn), math.sqrt(vt @ vt)])
        self.pose, self.motion = poses, motion
        return pairs

    def tick(self, rows):
        block = 2400 // len(rows)
        hinge, flow, friction = np.zeros((3, 2400, 2))
        for index, row in enumerate(rows):
            pos = index * block
            span = slice(pos, pos + block)
            noise = self.rng.standard_normal((block, 1))
            stereo = noise * [.75, .66]
            hinge[span] = stereo * min(.024, abs(row['omega_door']) * .009)
            flow[span] = stereo * min(.014, row['aperture_flow_m3_s'] * .09)
            pairs = self._contacts(row)
            for pair, sums in pairs.items():
                pulse = sums[0]
                x, closing, slip = sums[1:] / pulse
                pan = np.sqrt(np.clip([(2.55-x)/1.96, (x-.59)/1.96], .045, .955))
                # Initialize from existing supports. Changes in support load
                # (including a different substep dt) never start another mode.
                onset = self.loaded is not None and pair not in self.loaded
                strike = onset and closing > MOTION_FLOOR and pulse > .005
                if strike:
                    k = next((k for k in ('hot', 'cold', 'door') if k in pair), 'dull')
                    if 'wet' in pair or 'dry' in pair:
                        k = 'dull'
                    y = self.modes[k]
                    self.tail[pos:pos+len(y)] += np.tanh(1.8*(pulse-.004))*.52*y[:,None]*pan
                # Scale sliding by normal load,
                # referenced to a pad resting under its own weight.
                load = min(1., pulse / (row['dt_s'] * MASS['wet'] * 9.81))
                rub = min(.034, .11 * max(0., slip-MOTION_FLOOR)) * math.sqrt(load)
                if rub:
                    friction[span] += noise * rub * pan
                if self.observe is not None:
                    self.observe(row, pair, pulse, x, closing, slip, onset, strike, rub)
            self.loaded = set(pairs)
        self.layers = dict(impact=self.tail[:2400].copy(), hinge=hinge, flow=flow, friction=friction)
        audio = np.rint(np.tanh(sum(self.layers.values()))*32767).astype('<i2')
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0.
        return audio.tobytes(),int(np.max(np.abs(audio)))
