"""Local measurement of the live pose and rendered depth on the CPU."""
import ctypes as ct
from pathlib import Path
import os
import subprocess
import numpy as np


def _load():
    root = Path(__file__).resolve().parent
    binary = root / '_geometry_kernels.so'
    if not binary.exists():
        # One per guarded RAM snapshot, compiled before scene assembly.
        env = dict(os.environ, TMPDIR=str(root))
        subprocess.run(['c++', '-std=c++17', '-O3', '-ffp-contract=off', '-fPIC',
                        '-shared', str(root/'geometry.cpp'), '-o', str(binary)],
                       check=True, env=env)
    lib = ct.CDLL(str(binary))
    def arr(t):
        return np.ctypeslib.ndpointer(t, flags=('C_CONTIGUOUS', 'ALIGNED'))
    I, D, J, A = ct.c_int, ct.c_double, arr(np.int32), arr(np.float64)
    lib.inside.argtypes = [I, J, J, A, A, A, I, D, D, D, J]
    lib.inside.restype = None
    lib.registration.argtypes = [I, I, arr(np.uint32), arr(np.float32), A, A,
                                 A, A, A, J, J, J, A, A]
    lib.registration.restype = I
    return lib


_native = _load()


def poses(p):
    n = len(p.index)
    if p.pose.shape != (n, 7) or p.R.shape != (n, 3, 3):
        raise ValueError('Invalid body layouts')
    return np.ascontiguousarray(p.pose), np.ascontiguousarray(p.R)


class Hulls:
    def __init__(self, p):
        from . import station as st
        self.keys = tuple(p.core)
        items = [st.ENVELOPES[k] for k in self.keys]
        self.indices = np.array([p.index[k] for k in self.keys], dtype='i4')
        self.offsets = np.cumsum([0, *map(len, items)], dtype='i4')
        self.points = np.ascontiguousarray(np.concatenate(items), dtype='f8')
        if self.points.shape != (self.offsets[-1], 3):
            raise ValueError('Invalid envelope shape')
        self.buf = np.empty(len(items), dtype='i4')

    def measure(self, p, base, w, h, z):
        _native.inside(len(self.keys), self.indices, self.offsets, self.points,
                       *poses(p), p.index[base], w, h, z, self.buf)
        for k, item in zip(self.keys, self.buf.tolist()):
            p.inside_cache[k, base] = p.contained_geometry(k, base) if item < 0 else bool(item)


class Registration:
    def __init__(self, cam, p, labels):
        from . import scene as sc, station as st
        self.labels = labels
        self.names = {}
        self.bodies = {}
        self.size = max(2048, max(labels, default=0) + 1)
        self.desc = np.zeros((self.size, 8), dtype='f8')
        self.counts = np.empty(self.size, dtype='i4')
        self.cursor = np.empty_like(self.counts)
        self.order = np.empty(162*288, dtype='i4')
        self.errors = np.empty(162*288, dtype='f8')
        self.mm = np.empty(self.size, dtype='f8')
        for idx, path in labels.items():
            bits = path.split('/')
            if path == cam.shelf_path:
                key, surf = 'ColdShelf', 'Panel_1152'
            elif len(bits) == 4 and bits[1] == 'World':
                key, surf = bits[2:]
            else:
                continue
            if key != 'ColdShelf' and surf not in ('Batch','Ink','Original','Membrane','Moulding',
                        'Muscle','SectionLeft','SectionRight','WeighingPan','Surface','Top'):
                continue
            self.names[idx] = key+'/'+surf
            body = p.index.get(key, -1)
            if body >= 0:
                self.bodies[idx] = key
                if surf == 'Batch':
                    s = [1]
                elif surf in ('Ink', 'Original'):
                    s = [2, .00085 if surf == 'Ink' else .0022]
                elif surf == 'Membrane':
                    s = [2, .0019 if key.startswith('Cover') else .0029]
                elif surf == 'Moulding':
                    w, h = ((.172,.112) if key.startswith('Pack') else
                            (.112+.011*(key[-1]=='B'),.084+.006*(key[-1]=='B')))
                    s = [3, .38*w, .38*h]
                elif surf == 'Muscle':
                    cloud = st.ENVELOPES[key]
                    s = [4, *cloud.min(0), *cloud.max(0)]
                elif surf in ('SectionLeft','SectionRight'):
                    cfg = st.CONFIG[key[4]]
                    j = int(key[5:])
                    partition = j-(surf=='SectionLeft')
                    if not 0 <= partition < len(cfg['planes']):
                        continue
                    s = [5, cfg['centers'][j,0], cfg['planes'][partition]]
                else:
                    continue
            elif key == 'ColdShelf':
                s = [6, cam.shelf_z, *cam.shelf_low, *cam.shelf_high]
            elif key == 'Mat' and surf == 'Surface':
                s = [7, st.MAT_TOP]
            elif key == 'PrepCart' and surf == 'Top':
                s = [7, sc.TOP]
            elif key.startswith('Pan') and surf == 'WeighingPan':
                s = [7, sc.PANS['AB'.index(key[-1])][2]+.003]
            else:
                continue
            self.desc[idx, :len(s)+1] = [body, *s]

    def measure(self, cam, p, z, ids):
        if not (ids.shape == z.shape == (162,288) and cam.world_rays.shape == (162,288,3)
                and cam.eye.shape == (3,)):
            raise ValueError('Invalid optical buffer layout')
        shelf = _native.registration(ids.size, self.size, ids, z, cam.world_rays, cam.eye,
                                     self.desc, *poses(p), self.counts, self.cursor,
                                     self.order, self.errors, self.mm)
        if shelf < 0:
            return None
        cam.shelf_samples = shelf
        ix = np.flatnonzero(self.counts)
        cam.visible_counts = dict(zip(ix.tolist(), self.counts[ix].tolist()))
        visible = {self.bodies[i] for i, n in cam.visible_counts.items()
                   if n >= 9 and i in self.bodies}
        residual = [(self.names[i], float(self.mm[i])) for i in np.flatnonzero(self.mm >= 0)]
        return residual, visible
