"""Private guided actions in SI units. No simulator dependencies at import."""
from __future__ import annotations

import math
import numpy as np


def impulse(r,n,m=None):
    return sum(float(v) for name,v in r["contacts_Ns"].items()
               if n in name.split("/") and (m is None or m in name.split("/")))


def dist(r,n,p):
    return math.dist(r['xyz_m'][n],p)


def up(r,n):
    return r['rot'][n][2][2]


def stable(rows,n,p,radius=.013,tol=.0025,axis=.985):
    return (all(dist(r,n,p)<radius and up(r,n)>axis for r in rows) and
            max((math.dist(r['xyz_m'][n],rows[-1]['xyz_m'][n]) for r in rows),default=1)<tol)


def stopped(r):
    return not r.get('load') and not r['controls']


def held(r,n):
    return (r.get('load') or {}).get('body')==n


def touched(rows,n,m=None,minimum=.003):
    return sum(impulse(r,n,m) for r in rows)>minimum


def consecutive(rows,ok,count):
    k=0
    for r in rows:
        k=k+1 if ok(r) else 0
        if k>=count:
            return True
    return False


def first(rows,ok):
    return next((i for i,r in enumerate(rows) if ok(r)),len(rows))


def history(rows,names):
    """All judges require a continuous, unsustained end state, and contact data."""
    return dict(
        clock_20Hz=abs(rows[0]['time_s'])<1.e-4 and all(
            abs(r['time_s']-.05*i)<1.e-4 and abs(r['sim_s']-rows[0]['sim_s']-.05*i)<1.e-4
            for i,r in enumerate(rows)),
        final_release=all(stopped(r) for r in rows[-20:]),
        # Reject discontinuous changes between measured frames, including the last.
        continuity=all(
            math.dist(a['xyz_m'][n],b['xyz_m'][n])<.11 and
            abs(sum(x*x for v in b['rot'][n] for x in v)-3)<.01
            for a,b in zip(rows,rows[1:]) for n in names),
        actual_contacts=any(any(float(v)>0. for v in r["contacts_Ns"].values()) for r in rows),
        bounded_forces=any(r.get('load') for r in rows) and all(
            0<=r['load']['peak_N']<=r['load']['cap_N']+1e-6<=70.00001
            for r in rows if r.get('load')))


def wake(prim):
    # Keep contact forces observable through the full release window.
    try:
        from pxr import PhysxSchema
    except ImportError: # CPU USD geometry check
        return
    from ..services import bodies
    bodies.report(prim)


def body(stage,name,xyz,kg=None):
    from ..services import bodies
    p=bodies.body(stage,name,xyz,kg)
    if kg is not None:
        wake(p)
    return p


def mass(stage,name):
    return float(stage.GetPrimAtPath('/World/'+name).GetAttribute('physics:mass').Get())


def grasp(t,name,pads,limit=None):
    from ..services.loads import lateral_pads
    kg=mass(t.k.stage,name)
    t.grasp(name,kg,lateral_pads(*pads),limit or max(6.,23.*kg))


def travel(t,phase,xyz,R=None,sec=None,speed=.46):
    sec=sec or max(.38,math.dist(t.grip.p,xyz)*1.5/speed)
    t.move(phase,np.array(xyz),sec,R)


def let_go(t,phase,n=8):
    t.tick(phase,5)
    t.grip=None
    t.tick(phase,n)


def carry(t,n,p,pads,phase,clearance=.085,R=None,limit=None,speed=.46):
    """Lift and descend vertically, holding orientation unless explicitly requested."""
    grasp(t,n,pads,limit)
    q=t.grip.p
    z=max(q[2],p[2])+clearance
    travel(t,phase,(*q[:2],z),speed=speed)
    travel(t,phase,(*p[:2],z),R,speed=speed)
    travel(t,phase,p,speed=speed)
    let_go(t,phase)


def drive(t,name,fraction,phase,n=32):
    t.command(name,float(fraction))
    t.tick(phase,n)


def measured(t,device):
    """Raw joint travel without the native 4.5% dead zone."""
    from scipy.spatial.transform import Rotation
    _,(x,r),linear,target=t.dev.joints[device]
    y,q=t.k.read(device)
    u = np.linalg.norm(y-x) if linear else math.degrees(Rotation.from_matrix(q@r.T).magnitude())
    return float(u/abs(target))


def levels(t,row,names):
    row['fraction']={n:float(t.dev.state[n]) for n in names}
    row['raw']={n:measured(t,n) for n in names}


def pose(stage,name,xyz):
    """Reset-only placement in the anonymous session before physics attachment."""
    from pxr import Gf
    attr=stage.GetPrimAtPath('/World/'+name).GetAttribute('xformOp:translate')
    attr.Set(Gf.Vec3d(*xyz))


def piece(n,source,g,size):
    """Whole physical assembly on its recorded body, dimensions in local metres."""
    return dict(id=n,source=source,mass_g=float(g),dimensions_m=list(size))


def zone(pos,size):
    return dict(center_m=list(pos),inside_m=list(size))


def policy(kind,source,g,dims):
    return dict(kind=kind,source=source,mass_g=float(g),dims_m=list(dims))


def tilt(r,n):
    return math.degrees(math.acos(min(1.,max(-1.,up(r,n)))))


def clearance(r,n,p):
    return abs(r['xyz_m'][n][2]-p[2])*1e3


def gap(fraction,span_deg,width):
    return abs(math.sin(math.radians(fraction*span_deg)))*width*1000.


def fixed(stage,*paths):
    """Positions of static collision children and fixed equipment in world space."""
    from pxr import Usd,UsdGeom
    at=Usd.TimeCode.Default()
    out={}
    for path in paths:
        p=stage.GetPrimAtPath('/World/'+path)
        assert p and p.GetName() not in out,path
        out[p.GetName()]=list(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(at).ExtractTranslation())
    return out


def shifted(r,raw,local):
    """Keep the measured body transform. Declare any nonzero geometric offset."""
    r.setdefault('alias_offset_m',{})[raw]=list(local)
    return (np.asarray(r['xyz_m'][raw])+np.asarray(r['rot'][raw])@local).tolist()


def local_frames(rows):
    """Reject changing, missing or rotated-incorrectly attached reference points.

    Only observed body transforms and fixed local dimensions determine the
    position. Contact aliases to distinct receivers keep their own positions.
    This check does not mutate rows or replace the independent policy worker.
    """
    first=rows[0]
    aliases=first.get('aliases',{})
    offsets=first.get('alias_offset_m',{})
    roles=first.get('contact_aliases',{})
    if len(set(aliases.values()))!=len(aliases) or set(offsets)-set(aliases):
        return False
    for row in rows:
        if (row.get('aliases',{})!=aliases or row.get('alias_offset_m',{})!=offsets or
                row.get('contact_aliases',{})!=roles):
            return False
        xyz=row['xyz_m']
        zones=row['policy_zones']
        for n,label in aliases.items():
            if n not in xyz or label not in xyz:
                return False
            if n not in offsets:
                if label not in zones and not math.dist(xyz[n],xyz[label])<=.001:
                    return False
                continue
            q=row['rot'][n]
            v=offsets[n]
            if len(v)!=3 or not math.hypot(*v)<=.81:
                return False
            point=[origin+sum(a*b for a,b in zip(axis,v,strict=True))
                   for origin,axis in zip(xyz[n],q,strict=True)]
            if not math.dist(point,xyz[label])<=.001:
                return False
    return True
