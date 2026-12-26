"""Bounded substep forces. No pose or velocity writes after stage insertion."""
import math
from collections import namedtuple
import numpy as np

Hold=namedtuple('Hold','name kg half_m cap_N payload_kg rot pads',defaults=(0.,None,None))


class Group:
    def __init__(self,k,holds):
        from ..services.loads import Grip,lateral_pads
        self.k=k
        self.name=','.join(h.name for h in holds)
        self.handles={}
        for h in holds:
            pads=lateral_pads(*h.half_m) if h.pads is None else np.asarray(h.pads)
            g=Grip(k,h.name,h.kg,pads,h.cap_N,kp=830.,kd=52.)
            g.payload_kg=h.payload_kg
            g.virtual_payload=False
            self.handles[h.name]=g
        self.turn={h.name:np.eye(3) if h.rot is None else h.rot for h in holds}

    def __call__(self):
        for g in self.handles.values(): g()

    def report(self):
        return {'items':[g.report() for g in self.handles.values()]}

    def route(self,t,phase,goals,seconds):
        n=math.ceil(seconds*20)
        for name,g in self.handles.items():
            g.route(goals[name],n/2,self.turn[name])
        t.tick(phase,n)


def transfer(t,holds,targets,z,phase,via=(),durations=(.55,.8,.65),settle=.2):
    """Synchronized free 3D motion with constant-height intermediate waypoints."""
    t.grip=g=Group(t.k,holds)
    src={h.name:np.array(t.k.read(h.name)[0]) for h in holds}
    def loft(where): return {key:[*v[:2],z] for key,v in where.items()}
    g.route(t,phase+'_raise',loft(src),durations[0])
    for i,(p,dt) in enumerate(via):
        g.route(t,phase+'_via'+str(i),loft(p),dt)
    g.route(t,phase+'_cross',loft(targets),durations[1])
    g.route(t,phase+'_lower',targets,durations[2])
    t.tick(phase+'_lower',3)
    t.grip=None
    t.tick(phase+'_settle',max(1,math.ceil(settle*20)))


def impulse(row,a,b):
    c=row['contacts_Ns']
    return float(c.get(a+'/'+b,c.get(b+'/'+a,0.)))


def loads(row):
    ld=row.get('load') or {}
    return ld.get('items', [ld] if 'body' in ld else [])


def positions(row,names):
    return {n:np.asarray(row['xyz_m'][n],float) for n in names}


def common(rows,names):
    if len(rows)<40:
        return {'sustained':False}
    try:
        dt=np.diff([row['time_s'] for row in rows])
        poses=np.asarray([[row['xyz_m'][name] for name in names] for row in rows])
        rotations=np.asarray([[row['rot'][name] for name in names] for row in rows])
        forced=[f for row in rows for f in loads(row)]
        return dict(timestamps=np.allclose(dt,.05,rtol=0,atol=1.e-4),
                    continuous=np.isfinite(poses).all() and np.linalg.norm(np.diff(poses,axis=0),axis=-1).max()<.1,
                    rotations=np.isfinite(rotations).all() and np.allclose(np.linalg.det(rotations),1.,atol=.001),
                    orthogonal=np.allclose(rotations@rotations.swapaxes(-2,-1),np.eye(3),atol=.001),
                    bounded=bool(forced) and all(0<=f['peak_N']<=f['cap_N']+.0001 for f in forced),
                    measured_forces=any(f['peak_N']>.02 for f in forced) and all(
                       math.isfinite(f['work_J']) and len(f['net_N'])==3 and
                       0<=math.hypot(*f['net_N'])<=f['mean_N']+.0001 and
                       0<=f['mean_N']<=f['peak_N']+.0001 for f in forced),
                    finite_impulses=all(0<=value<math.inf for r in rows for value in r['contacts_Ns'].values()),
                    released=all(not loads(r) for r in rows[-16:]),
                    resting=np.max(np.linalg.norm(poses[-16:]-poses[-1],axis=-1))<.004,
                    contact_stream=all(bool(r['contacts_Ns']) for r in rows[-16:]))
    except (TypeError,ValueError,KeyError,IndexError):
        return {'integrity':False}
