"""07C1. A three-layer batter model driven by measured rigid-body samples.

No Kit or trajectory commands here. Coefficients are model assumptions. The
attached rigid collision proxy remains constant while the batter wets the pan.
"""
from dataclasses import dataclass, field
from math import atan2, exp, hypot, isfinite, pi

N = 12
M = 0.524 / N  # kg, 100g flour + 110g egg + 300g milk + 14g oil
R, H = 0.061, 0.004  # m, fixed collision proxy
A = pi * R * R
PAN_R = 0.09
ROOM = 21.0
CP, LATENT = 3200.0, 2.26e6  # J/(kg K), J/kg
# Layer indices 0 and 1 are skin A (initially bottom) and B. 2 is core.
INITIAL = (0.2 * M, 0.2 * M, 0.6 * M)
MOBILE = (0.046 * M, 0.046 * M, 0.27 * M)  # accessible water, kg
TARGET_SIDE_S = 60.0
MIN_SIDE_S = 45.0
MIN_SWIRL = 4.6  # rad of sustained, directed movement, < 1 complete circuit
SET = 0.84


def on_pan(p, pan):
    """A support id alone doesn't distinguish the pan bottom from the rim."""
    x, y, z = p['xyz']
    return (p['support'] == 'pan' and abs(p['nz']) >= 0.91
            and -0.001 < z - pan[2] <= 0.007
            and hypot(x - pan[0], y - pan[1]) < PAN_R - R + 0.003)


def face(p):
    return 0 if p['nz'] >= 0 else 1


def _zero3():
    return [0.0, 0.0, 0.0]


@dataclass
class Film:
    temp: list = field(default_factory=lambda: [ROOM] * 3)
    losses: list = field(default_factory=_zero3)
    fixed: list = field(default_factory=_zero3)
    brown: list = field(default_factory=lambda: [0.0, 0.0])
    side_s: list = field(default_factory=lambda: [0.0, 0.0])
    wet: float = 0.34  # initial footprint fraction
    arc: float = 0.0
    swirl: float = 0.0
    shear_J: float = 0.0
    pan_J: float = 0.0
    air_J: float = 0.0
    plate_J: float = 0.0
    stack_J: float = 0.0

    @property
    def set_frac(self):
        return 0.2 * (self.fixed[0] + self.fixed[1]) + 0.6 * self.fixed[2]

    @property
    def mass(self):
        return M - sum(self.losses)

    @property
    def height(self):
        # Effective layer thickness, shrinkage from evaporation. Never used to
        # infer contact in lieu of the rigid-body contact measurements.
        return H * (self.mass / M) / self.wet

    def spread(self, dt, p, prev, pan, prev_pan):
        """Gravity leveling + spreading from in-plane work before gelation."""
        x, y = p['xyz'][0] - pan[0], p['xyz'][1] - pan[1]
        u, v = prev['xyz'][0] - prev_pan[0], prev['xyz'][1] - prev_pan[1]
        fx, fy, _ = p['force_N']
        # Magnitude includes externally driven braking. Only measured relative
        # displacement contributes. A stationary command does no work.
        work = abs(fx * (x-u) + fy * (y-v))
        self.shear_J += work
        mobility = (1.0 - self.set_frac) ** 2
        exponent = mobility * (0.13 * dt + min(3.0 * dt, 130 * work))
        self.wet += (1.0 - self.wet) * (1.0 - exp(-exponent))
        if min(hypot(x, y), hypot(u, v)) > 0.003 and self.set_frac < 0.50:
            angle = atan2(u*y-v*x, u*x+v*y)
            # Discount contact jitter, radial strokes, and crossing the origin.
            if abs(angle) <= 14.0 * dt and hypot(fx, fy) > 0.001:
                self.arc += angle
                self.swirl = max(self.swirl, abs(self.arc))

    def integrate(self, q, dt):
        """Explicit conduction and bounded phase change with latent cooling."""
        # Conduction between skin and bulk, using a shorter thermal path as
        # the pool flattens. Dry crust adds resistance to heat transfer.
        for i in (0, 1):
            k = 0.49 - 0.20 * self.losses[i] / MOBILE[i]
            energy = k * A * self.wet * (self.temp[i] - self.temp[2]) * dt / (0.4 * self.height)
            q[i] -= energy
            q[2] += energy
        for i in (0, 1, 2):
            capacity = (INITIAL[i] - self.losses[i]) * CP
            new = self.temp[i] + q[i] / capacity
            if new > 100.0:
                dm = min(MOBILE[i] - self.losses[i], (new-100.0) * capacity / LATENT)
                self.losses[i] += dm
                # Water leaves at 100 C and carries sensible and latent heat.
                excess = (new-100.0) * capacity - dm * LATENT
                new = 100.0 + excess / ((INITIAL[i] - self.losses[i]) * CP)
            self.temp[i] = new
            rate = 0.19 * min(1.0, max(0.0, (new - 58.0) / 20.0)) ** 2
            self.fixed[i] += (1.0 - self.fixed[i]) * (1.0 - exp(-rate*dt))
            if i < 2:
                rate = 0.016 * (max(0.0, new-110.0)/25.0) ** 1.65
                self.brown[i] += (1.0 - self.brown[i]) * (1.0 - exp(-rate*dt))

    def energy_error_J(self):
        stored = sum(CP * (INITIAL[i]-self.losses[i]) * (self.temp[i]-ROOM)
                     for i in range(3))
        vapour = sum(self.losses) * (LATENT + CP * (100.0 - ROOM))
        return self.pan_J + self.air_J + self.plate_J + self.stack_J - stored - vapour

    def done(self, i):
        # Per-side 60 s is the reference. Successful thermal state is required
        # even if contact lasted the full nominal minute.
        return (self.side_s[i] >= MIN_SIDE_S and self.fixed[i] >= SET
                and 0.07 <= self.brown[i] <= 0.90)

    def snapshot(self):
        first = self.set_frac >= SET and self.done(0)
        return dict(radius_m=R*self.wet**0.5, thickness_m=self.height,
                    set_frac=self.set_frac, surface_C=self.temp[:2], core_C=self.temp[2],
                    brown=self.brown.copy(), side_s=self.side_s.copy(),
                    ready_to_turn=first and self.side_s[1] == 0.0,
                    ready_to_plate=first and self.done(1), mass_g=self.mass*1000,
                    evap_g=sum(self.losses)*1000, swirl_rad=self.swirl,
                    shear_J=self.shear_J, pan_J=self.pan_J)


def sample(row):
    """The optional final two records are lemon and sugar, outside the batter."""
    if len(row["pieces"]) == N+2 and "garnish" in row:
        return dict(row, pieces=row["pieces"][:N])
    return row


def _validate(row):
    if len(row['pieces']) != N:
        raise ValueError('07C1 requires all twelve measured identities at every sample')
    if not all(isfinite(x) for x in (row['t'], row['pan_C'], *row['pan_xyz'], *row['plate_xyz'])):
        raise ValueError('non-finite clock, support or pan temperature')
    if not -10 <= row['pan_C'] <= 500:
        raise ValueError('pan temperature outside model range')
    for p in row['pieces']:
        s = p['support']
        if s not in (None, 'pan', 'plate', 'prep') and not (type(s) is int and 0 <= s < N+2):
            raise ValueError('invalid support')
        if not all(isfinite(x) for x in (*p['xyz'], *p['force_N'], p['nz'])) or abs(p['nz']) > 1.001:
            raise ValueError('invalid pose, force, or normal')


class Model:
    """Use once per independent run. Call step at 10 Hz or faster."""

    def __init__(self):
        self.pieces = [Film() for _ in range(N)]
        self.previous = None

    def advance(self, row):
        """Increment without serializing state, e.g. for an offline replay."""
        row = sample(row)
        _validate(row)
        old = self.previous
        self.previous = row
        if old is None:
            return 0.0
        dt = row['t'] - old['t']
        if not 0 < dt <= 0.100001:
            raise ValueError('07C1 requires monotonic physical samples at >= 10Hz')
        heat = 0.0
        q = [_zero3() for _ in range(N)]
        ps, past = row['pieces'], old['pieces']
        covered = {p['support'] for p in ps if type(p['support']) is int}
        for i, (f, p, prev) in enumerate(zip(self.pieces, ps, past)):
            lower = face(p)
            upper = 1 - lower
            s = p['support']
            contact = (on_pan(p, row['pan_xyz']) and on_pan(prev, old['pan_xyz'])
                       and lower == face(prev))
            if contact:
                f.spread(dt, p, prev, row['pan_xyz'], old['pan_xyz'])
                pan_C = (row['pan_C'] + old['pan_C']) / 2
                dq = 400.0 * A * f.wet * (pan_C - f.temp[lower]) * dt
                f.pan_J += dq
                heat += dq
                q[i][lower] += dq
                f.side_s[lower] += dt
            elif s == 'plate':
                dq = 25.0 * A * f.wet * (ROOM - f.temp[lower]) * dt
                f.plate_J += dq
                q[i][lower] += dq
            elif type(s) is int and s < N and s != i and ps[s]['xyz'][2] < p['xyz'][2]:
                other = self.pieces[s]
                top = 1 - face(ps[s])
                dq = 65.0 * A * min(f.wet, other.wet) * (other.temp[top] - f.temp[lower]) * dt
                q[i][lower] += dq
                q[s][top] -= dq
                f.stack_J += dq
                other.stack_J -= dq
            for j in (lower, upper):
                if (j == lower and (contact or s is not None)) or (j == upper and i in covered):
                    continue
                dq = 18.0 * A * f.wet * (ROOM - f.temp[j]) * dt
                f.air_J += dq
                q[i][j] += dq
        for f, packets in zip(self.pieces, q):
            if f.pan_J or f.stack_J or any(packets):
                f.integrate(packets, dt)
        return heat

    def step(self, row):
        heat = self.advance(row)
        return dict(heat_J=heat, pieces=[f.snapshot() for f in self.pieces])
