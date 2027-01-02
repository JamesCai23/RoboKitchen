"""Batched form of the 101 fixture and two-sided elastic bridge equations."""
import numpy as np
from .reduction import kernels
from .art import NAMES, TOOLS, THETA, Z, direction, Rot


def cross(a, b):
    return np.stack((a[:,1]*b[:,2]-a[:,2]*b[:,1],
                     a[:,2]*b[:,0]-a[:,0]*b[:,2],
                     a[:,0]*b[:,1]-a[:,1]*b[:,0]), axis=1)


def limit(v, cap):
    v *= np.minimum(1., cap / np.maximum(1.e-20, np.linalg.norm(v,axis=1,keepdims=True)))
    return v


class Wrenches:
    """Each column is an individual load source, including both sides of
    every active seam. Only the log reduction waits until the tick boundary."""
    def __init__(self,h):
        boundary = .05*np.array([direction(t) for t in THETA[1:-1]])
        self.centres = cm = np.array([h.cm[k] for k in NAMES])
        self.arms = np.stack((boundary-cm[:-1],boundary-cm[1:]),axis=1).reshape(-1,3)
        keys = list(h.data)
        self.idx = {k:i for i,k in enumerate(keys)}
        self.mass = np.array([h.mass[k] for k in keys])[:,None]
        self.inertia = np.array([h.J[k] for k in keys])
        self.log = np.empty((12, len(keys)+22, 9))
        self.lib=kernels()
        self.work = np.empty(self.log.shape[:2])
        self.valid = np.zeros(self.work.shape,dtype=bool)

    def begin(self,h):
        keys = list(h.hold)
        self.n = len(keys)
        self.held = np.array([self.idx[k] for k in keys], dtype=np.intp)
        self.dest = h.order[self.held]
        self.p = np.array([h.hold[k][0] for k in keys])
        self.Q = np.array([h.hold[k][1] for k in keys])
        self.m = self.mass[self.held]
        self.J = self.inertia[self.held]
        self.ff = np.minimum(19., self.m*79.)
        self.fm = np.minimum(.87, self.J.max(1, keepdims=True)*2350.)
        self.freq = np.array([61. if k in TOOLS else (110. if k in h.braced else 73.) for k in keys])[:,None]
        self.tags = [k+(' grasp' if k in h.active else ' dock') for k in keys]
        self.tags += [k+' cohesion' for j in range(11) for k in NAMES[j:j+2]]
        self.valid.fill(False)
        if h.ramp is not None:
            self.ramp_index = keys.index('knife')

    def record(self,h,columns,bodies,F,M):
        pos,_,v,w = h.state
        slot = (h.sub,columns)
        self.log[h.sub,columns,:3] = pos[bodies]
        self.log[h.sub,columns,3:6] = F
        self.log[h.sub,columns,6:] = M
        self.work[slot] = (np.einsum('ij,ij->i',F,v[bodies])+np.einsum('ij,ij->i',M,w[bodies])) * h.dt
        self.valid[slot] = True

    def fixture(self,h):
        if not self.n:return
        if h.ramp is not None:
            start,end,aim = h.ramp
            goal = start+(end-start)*((h.sub+1)/12.)
            h.hold['knife'] = (goal,aim)
            self.p[self.ramp_index] = goal
            self.Q[self.ramp_index] = aim
        x,A,v,w = (a[self.held] for a in h.state)
        AT = A.transpose(0,2,1)
        r = Rot.from_matrix(self.Q@AT,assume_valid=True).as_rotvec()
        freq = self.freq
        F = limit(self.m*(freq*freq*(self.p-x)-1.71*freq*v+9.81*Z),self.ff)
        alpha = freq*freq*r-1.71*freq*w
        M = limit(np.einsum('ijk,ik->ij',A,self.J*np.einsum('ijk,ik->ij',AT,alpha)),self.fm)
        h.force[self.dest] += F
        h.tau[self.dest] += M
        self.record(h,slice(self.n),self.held,F,M)

    def bridges(self,h):
        # Engine.state is in body.json order even if the tensor is permuted.
        x,A,v,w = h.state
        if self.lib is not None:
            args=(x,A,v,w,self.arms,h.f.damage,h.f.links,h.order,h.force,h.tau,
                  self.log[h.sub,self.n:],self.work[h.sub,self.n:],self.valid[h.sub,self.n:])
            if (x.shape==(18,3) and A.shape==(18,3,3) and v.shape==w.shape==x.shape
                    and h.order.dtype==np.intp and all(q.flags.c_contiguous for q in args)
                    and all(q.dtype==np.float64 for q in args[:7]+args[8:-1])):
                self.lib.seam(*(q.ctypes.data for q in args),h.dt)
                return
        j = np.flatnonzero(h.f.damage < .999999)
        if not len(j):return
        sides = (2*j[:,None]+[0,1]).ravel()
        ids = (j[:,None]+[0,1]).ravel()
        arms = (A[ids]@self.arms[sides,:,None]).reshape(-1,3)
        spin = cross(w[ids],arms)
        gap = x[j+1]+arms[1::2]-x[j]-arms[::2]
        rel = v[j+1]+spin[1::2]-v[j]-spin[::2]
        f = limit((1.-h.f.damage[j,None])*(390.*gap+1.84*rel),2.63)
        h.f.links[j] = np.maximum(h.f.links[j],np.linalg.norm(f,axis=1))
        F = np.stack((f,-f),axis=1).reshape(-1,3)
        M = cross(arms,F)
        # A wedge may have two neighbours. Repeated-index += would lose one.
        np.add.at(h.force,h.order[ids],F)
        np.add.at(h.tau,h.order[ids],M)
        self.record(h,self.n+sides,ids,F,M)

    def finish(self,h):
        sub,col = self.valid.nonzero()
        rows = self.log[sub,col]
        nf = np.linalg.norm(rows[:,3:6],axis=1)
        nm = np.linalg.norm(rows[:,6:],axis=1)
        work = self.work[sub,col]
        groups = {}
        for c,tag in enumerate(self.tags):
            groups.setdefault(tag,[]).append(c)
        for tag,cols in groups.items():
            choose = col==cols[0]
            if len(cols)>1:choose |= col==cols[1]
            hits = np.flatnonzero(choose)
            if not hits.size:continue
            # Same latest-at-peak convention as Engine.load, including ties.
            i = hits[::-1][np.argmax(nf[hits[::-1]])]
            peak = [int(sub[i]),*rows[i].reshape(3,3)]
            h.loads[tag] = [nf[i],nm[hits].max(),nf[hits].sum()*h.dt,
                            work[hits].sum(),int(hits.size),peak]
