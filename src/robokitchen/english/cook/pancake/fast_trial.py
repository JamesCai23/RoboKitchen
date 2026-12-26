"""Opt-in 07C1 measurement batching, with no change to stepping or rendering.

Select FastTrial in place of Trial only for 07C1 B. The measurement starts
after all substeps and finishes before the material response. Native reads
during physics, actuation, sensor readback and all other phases are untouched.
"""
import json
import time
from types import MethodType
import numpy as np
from scipy.spatial.transform import Rotation
from ..runtime import Trial

LINKS = ('robot_base', *(f'robot_{side}_{link}' for side in ('fl', 'fr')
         for link in ('base_link', *(f'link{i}' for i in range(1, 9)))), 'robot_lift')


class Snapshot:
    """One raw transform per observed actor, in order of first use."""
    def __init__(self, env, names, verify=False):
        self.env = env
        self.clock = env.t
        self.native = env.read
        query = env.eng.get_rigidbody_transformation
        self.indices = dict.fromkeys(names)
        positions = []
        rotations = []
        for i, key in enumerate(self.indices):
            sample = query('/World/' + key)
            if not sample.get('ret_val'):
                raise RuntimeError('missing 07C1 physical measurement for ' + key)
            p, q = sample['position'], sample['rotation']
            positions.append((p[0], p[1], p[2]))
            rotations.append((q[0], q[1], q[2], q[3]))
            self.indices[key] = i
        self.xyz = np.asarray(positions, float)
        self.rotation = Rotation.from_quat(rotations).as_matrix()
        if verify:
            for name, i in self.indices.items():
                p, r = self.native(name)
                if not (np.array_equal(self.xyz[i], p) and np.array_equal(self.rotation[i], r)):
                    raise RuntimeError('native pose parity mismatch for ' + name)
        self.requests = 0
        self.fallback = 0

    def read(self, key):
        if self.env.t != self.clock:
            raise RuntimeError('measurement window overlapped a physical step')
        i = self.indices.get(key)
        if i is None:
            self.fallback += 1
            return self.native(key)
        self.requests += 1
        return self.xyz[i], self.rotation[i]


def names(t):
    return (*(r['body'] for r in t.room), t.plan.plate, t.pan,
            *(p.name for p in t.plan.parts), 'ENMix', *LINKS, *t.plan.tools)


def _restore(instance, attr, value):
    if value is None:
        delattr(instance, attr)
    else:
        setattr(instance, attr, value)


class FastTrial(Trial):
    """Keep Trial.tick intact. Batch only its read-only measurement section."""

    def __init__(self, *args, **kwargs):
        self._active_snapshot = None
        self._verified = None
        self.read_stats = dict(verified_layouts=0, windows=0, unique_reads=0,
                               requested_reads=0, fallback_reads=0)
        self._prior_live = None
        self._profile = dict(control=0., until_room=0., room_update=0.)
        self._phase = None
        self._intervals = {}
        super().__init__(*args, **kwargs)
        self._record = dict(self._profile, **getattr(self, 'timing', {}))
        self._point = (0, 0)

    def control(self):
        stamp = time.monotonic()
        super().control()
        self._command_end = time.monotonic()
        self._profile['control'] += self._command_end - stamp

    def _observe_devices(self):
        # One Python RoomDevices.update call follows *all* native substeps.
        # Time that boundary without wrapping simulate, fetch or any contact.
        live = getattr(self.k, 'live', None)
        if not isinstance(getattr(live, 'update', None), MethodType):
            return
        original = live.update
        def timed(read, dt, publish=False):
            stamp = time.monotonic()
            self._profile['until_room'] += stamp - self._command_end
            try:
                return original(read, dt, publish=publish)
            finally:
                self._profile['room_update'] += time.monotonic() - stamp
        self._prior_live = (live, vars(live).get('update'))
        live.update = timed

    def _end_devices(self):
        if self._prior_live:
            live, prior = self._prior_live
            _restore(live, 'update', prior)
            self._prior_live = None

    def _log_phase(self):
        if self._phase is None or not hasattr(self, 'timing'):
            return
        diff = self._intervals.setdefault(self._phase, {})
        now = dict(self._profile, **self.timing)
        for k, val in now.items():
            diff[k] = diff.get(k, 0.) + val - self._record[k]
        self._record = now
        tick, frames = self._point
        diff['ticks'] = diff.get('ticks', 0) + self.tick_count - tick
        diff['frames'] = diff.get('frames', 0) + len(self.frames) - frames
        self._point = self.tick_count, len(self.frames)

    def checkpoint(self):
        super().checkpoint()
        if self.key != '07C1' or not hasattr(self.plan, 'process'):
            return
        self._log_phase()
        info = dict(tick=self.tick_count, tag=self.frames[-1]['tag'],
                    readings=self.read_stats, phases=self._intervals)
        print('CREPE_TIMING', json.dumps(info, separators=(',', ':'), allow_nan=False), flush=True)
        self._intervals.clear()

    def _close_snapshot(self):
        snapshot = self._active_snapshot
        if snapshot is None:
            return
        _restore(self.k, 'read', self._prior_read)
        _restore(self.plan, 'respond', self._prior_respond)
        self._active_snapshot = None
        stats = self.read_stats
        stats['windows'] += 1
        stats['unique_reads'] += len(snapshot.indices)
        stats['requested_reads'] += snapshot.requests
        stats['fallback_reads'] += snapshot.fallback

    def sample_room(self):
        self._end_devices()
        if self._measuring:
            env, plan = self.k, self.plan
            if self._active_snapshot is not None:
                raise RuntimeError('nested measurement')
            keys = names(self)
            changed = keys != self._verified
            snapshot = Snapshot(env, keys, verify=changed)
            if changed:
                self._verified = keys
                self.read_stats['verified_layouts'] += 1
            self._prior_read = vars(env).get('read')
            self._prior_respond = vars(plan).get('respond')
            respond = plan.respond

            def respond_at_boundary(t, row):
                self._close_snapshot()
                return respond(t, row)

            self._active_snapshot = snapshot
            env.read = snapshot.read
            plan.respond = respond_at_boundary
        return super().sample_room()

    _measuring = False

    def tick(self, phase, grip=None, initial=False):
        self._measuring = bool(self.key == '07C1' and self.k.independent
                                and hasattr(self.plan, 'process')
                                and isinstance(self.k.read, MethodType))
        try:
            if self._measuring:
                if phase != self._phase:
                    self._log_phase()
                    self._phase = phase
                if not initial:
                    self._observe_devices()
            return super().tick(phase, grip, initial)
        finally:
            self._end_devices()
            self._measuring = False
            self._close_snapshot()
