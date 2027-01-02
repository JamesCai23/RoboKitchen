"""Reduce live PhysX contact patches, retaining one copy of each body pair."""
import numpy as np
from .reduction import kernels
from .art import PATH, O, UsdPhysics


def contact_paths(stage, paths):
    actors = list(paths.values())
    static = [str(c.GetPath()) for p in stage.GetPrimAtPath(PATH).GetChildren()
              if not p.HasAPI(UsdPhysics.RigidBodyAPI)
              for c in p.GetChildren() if c.HasAPI(UsdPhysics.CollisionAPI)]
    return actors, [[b for b in actors if b != a] + static for a in actors]


class Patches:
    capacity = 8192

    def __init__(self, stage, paths, sv):
        actors, filters = contact_paths(stage, paths)
        view = sv.create_rigid_contact_view(actors, filters, self.capacity)
        sensors = list(view.sensor_paths)
        if sorted(sensors) != sorted(actors) or view.sensor_count != len(actors):
            raise ValueError('Incomplete contact sensors')
        rows = list(view.filter_paths)
        width = len(filters[0])
        if view.filter_count != width:
            raise ValueError('Incomplete contact filters')
        rows = np.asarray(rows, dtype=object).reshape(len(sensors), width)
        self.lib=kernels()
        self.view = view
        self.keys = []
        self.keep = []
        self.pair = []
        for a, row in zip(sensors, rows):
            if sorted(row) != sorted(filters[actors.index(a)]):
                raise ValueError('Contact filter paths differ from scene')
            for b in row:
                # A dynamic pair appears in both directions. All hulls of
                # one static support contribute to the same reaction.
                k, l = (v[len(PATH)+1:].split('/')[0] for v in (a,b))
                pair = '|'.join(sorted((k,l)))
                if pair not in self.keys:
                    self.keys.append(pair)
                self.pair.append(self.keys.index(pair))
                self.keep.append(b not in actors or a < b)
        self.pair = np.asarray(self.pair)
        self.keep = np.asarray(self.keep)
        self.width = width
        self.web = self.keys.index('seed_web|waste')
        self.sums = np.zeros((len(self.keys), 6))
        self.onset = np.full(len(self.keys),12)

    def sample(self, sub):
        # dt=1 returns impulses in Ns. Re-read on every substep, before the
        # buffers can be replaced by the next simulate/fetch_results.
        # The installed tensor API raises a plain Exception for a failed
        # backend read. Normalize only those calls, before any accumulation.
        try:
            force, point, normal, gap, counts, starts = self.view.get_contact_data(1.)
            net = self.view.get_net_contact_forces(1.)
        except Exception as exc:
            raise RuntimeError(f'Native contact tensor read failed: {exc}') from exc
        if self.lib is not None:
            args=(force,point,normal,gap,counts,starts,net,self.pair,self.keep,O,self.sums,self.onset)
            cap=force.size
            if (counts.size==starts.size==18*self.width and net.size==54
                    and cap==gap.size and point.size==normal.size==3*cap
                    and all(a.flags.c_contiguous for a in args)
                    and all(a.dtype==np.float32 for a in (force,point,normal,gap,net))
                    and counts.dtype==starts.dtype and counts.dtype in (np.int32,np.uint32)
                    and O.dtype==np.float64 and self.pair.dtype==self.onset.dtype==np.intp):
                value=self.lib.patch(*(q.ctypes.data for q in args),self.width,min(cap,self.capacity),self.web,sub)
                if value<0:raise ValueError('Invalid native contact range or unmatched impulse')
                return value
        counts = counts.ravel()
        cells = np.flatnonzero(counts)
        lengths = counts[cells].astype(np.intp)
        first = starts.ravel()[cells].astype(np.intp)
        total = lengths.sum()
        if total >= self.capacity or np.any(first + lengths > self.capacity):
            raise ValueError('Contact buffer capacity')
        cell = np.repeat(cells, lengths)
        idx = np.arange(total) + np.repeat(first + lengths - lengths.cumsum(), lengths)
        impulse = normal[idx].astype(float) * force.reshape(-1,1)[idx]
        # Net also includes contacts with non-filtered kitchen geometry. If
        # the detailed view omits a load use native reports on this same step.
        check = np.zeros_like(net, dtype=float)
        np.add.at(check, cell // self.width, impulse)
        if not np.allclose(net, check, rtol=2.e-5, atol=2.e-8):
            raise ValueError('Filtered impulses disagree with net PhysX load')
        mask = self.keep[cell]
        pair = self.pair[cell[mask]]
        idx = idx[mask]
        f = impulse[mask]
        length = np.sqrt(np.einsum('ij,ij->i', f, f))
        vertical = np.abs(f[:,2])
        np.minimum.at(self.onset, pair[length>0], sub)
        np.add.at(self.sums[:,0], pair, length)
        np.add.at(self.sums[:,1], pair, vertical)
        np.minimum.at(self.sums[:,2], pair, gap.ravel()[idx])
        np.add.at(self.sums[:,3:], pair, length[:,None]*(point[idx]-O))
        return float(vertical[pair == self.web].sum())

    def flush(self, contacts, onset):
        for i in np.flatnonzero((self.sums[:,0] != 0) | (self.sums[:,2] != 0)):
            key = self.keys[i]
            v = self.sums[i].copy()
            if self.onset[i]<12:
                onset[key]=min(onset.get(key,12),int(self.onset[i]))
            if key in contacts:
                old = contacts[key]
                sep = min(old[2],v[2])
                v += old
                v[2] = sep
            contacts[key] = v.tolist()
        self.sums.fill(0.)
        self.onset.fill(12)
