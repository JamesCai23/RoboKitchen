"""A pressed maize sheet split at two real, breakable X-axis flexures.

Each of the six outlines and its two clipped ends is authored once. Visible
section geometry itself is cooked by PhysX. Seam aperture is measured from both
ends of the actual cut chords, independently of its spring settings.
"""
from __future__ import annotations
from functools import lru_cache
import math
import numpy as np
from .shape import body,mesh
from .griddle import contact,REVISION

EDGE=.030
RADIUS=.04275
HALF=math.sqrt(RADIUS**2-EDGE**2)


def names(n):
    return [n+'Toe',n+'Heel']


def area(q):
    return .5*np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1))


def clip(q,y,sign):
    cut=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        inside=sign*(a[1]-y)>=0
        if inside:
            cut.append(a)
        if inside!=(sign*(b[1]-y)>=0):
            cut.append(a+(b-a)*((y-a[1])/(b[1]-a[1])))
    return np.asarray(cut)


@lru_cache(maxsize=6)
def geometry(n):
    from scipy.spatial import ConvexHull
    i=int(n[-1])
    rng=np.random.default_rng(6097+39*i)
    a=np.arange(100)*math.tau/100.
    r=1.+sum(s*np.cos(k*a+rng.uniform(0.,math.tau))
             for k,s in [(2,.046),(3,.038),(4,.015),(5,.012),(9,.008),(15,.005)])
    q=RADIUS*np.column_stack((r*np.cos(a),r*np.sin(a)))
    outline=q[ConvexHull(q).vertices]
    # Recenter the rolled sheet to avoid unintended off-axis release.
    outline-=.5*(outline.max(axis=0)+outline.min(axis=0))
    outline[:,0]*=[1.01,.985,1.018,1.014,.993,.994][i]
    outline[:,1]*=[.976,.992,1.015,.985,1.018,.993][i]
    main=clip(clip(outline,-EDGE,1.),EDGE,-1.)
    shoulder=[clip(outline,-EDGE,-1.),clip(outline,EDGE,1.)]
    chords=[]
    for q,y in zip(shoulder,(-EDGE,EDGE)):
        ends=q[np.abs(q[:,1]-y)<1e-9]
        assert len(ends)==2
        chords.append(np.column_stack([ends,np.zeros(2)]))
    parts=[main,*shoulder]
    fractions=np.asarray([area(p) for p in parts])/area(outline)
    assert abs(fractions.sum()-1)<1e-10 and min(fractions)>.04
    extent=[*np.ptp(outline,axis=0),.00586]
    return parts,chords,fractions,extent


def toast(pts,i):
    """Spatially consistent griddle marks, puff clusters and toasted specks."""
    rng=np.random.default_rng(892+93*i)
    x,y,z=(np.asarray(pts)/RADIUS).T
    angle=2.39*i
    u=x*math.cos(angle)-y*math.sin(angle)
    v=x*math.sin(angle)+y*math.cos(angle)
    brown=np.zeros_like(x)
    for j in range(56):
        cx,cy=rng.uniform(-.95,.95,2)
        rx=rng.uniform(.035,.156)
        ry=rx*rng.uniform(.64,1.35)
        a=(x-cx)/rx
        b=(y-cy)/ry
        d=(a+.099*np.sin(93*y))**2+(b+.118*np.sin(61*x))**2
        brown+=rng.uniform(.18,1.15)*np.exp(-d)
    heat=[.91,1.17,.864,1.24,1.104,.94][i]
    edge=np.clip((np.hypot(x,y)-.83)*4.,0.,1.)
    grain=.059*np.sin(163*u+83*v)*np.sin(101*v)+.051*np.cos(112*v-56*u)
    mottling=.09*np.sin(7*u+23*v)*np.cos(18*u)+.075*np.cos(9*u-4*v)
    spot=heat*brown+.2*edge+grain+mottling+.29*(z<.024)
    pitch=np.clip(spot+.28*(heat-1.),-.21,1.68)
    sand=np.array([.802,.482,.142])*[1.,1.+.036*math.sin(i),1.+.128*math.cos(i)]
    colors=sand[None,:]*np.exp(-pitch[:,None]*np.array([1.125,1.80,2.535]))
    return np.clip(colors,.008,.935).tolist()


def section(stage,node,outline,i):
    q=outline
    # Resample the long cut chords as well as the short sections of crust.
    samples=[]
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        m=max(1,int(math.ceil(np.linalg.norm(b-a)/.0018)))
        samples.extend(a+(b-a)*f/m for f in range(m))
    rim=np.asarray(samples)
    centroid=rim.mean(axis=0)
    count=len(rim)
    coords=[]
    faces=[]
    # The under-face is planar and the top is a shallow convex dome.
    for j,r in enumerate(np.linspace(.028,1.,24)):
        xy=centroid+(rim-centroid)*r
        xx,yy=(xy/RADIUS).T
        h=.00311-.00037*(xx*xx+yy*yy)
        coords.extend(np.column_stack((xy,h)))
        if j:
            for k in range(count):
                a=(j-1)*count+k
                b=(j-1)*count+(k+1)%count
                faces.append((a,a+count,b+count,b))
    faces.append(tuple(range(count)))
    for k in range(count):
        a=23*count+k
        b=23*count+(k+1)%count
        faces.append((a,a+count,b+count,b))
    coords.extend(np.column_stack([rim,np.full(count,-.00275)]))
    faces.append(tuple(reversed(range(24*count,25*count))))
    return contact(mesh(stage,node,'BlisteredMaize',np.array(coords).tolist(),faces,toast(coords,i)))


def sections(stage,node,p,n):
    from pxr import Gf,UsdPhysics as U
    parts,chords,weights,_=geometry(n)
    U.MassAPI.Apply(node).CreateMassAttr(.023*weights[0])
    for i,outline in enumerate(parts):
        if i:
            side=names(n)[i-1]
            segment=body(stage,side,p,.023*weights[i])
            anchor=Gf.Vec3f(*map(float,chords[i-1].mean(axis=0)))
            j=U.RevoluteJoint.Define(stage,segment.GetPath().AppendChild('DoughSeam'))
            j.CreateBody0Rel().SetTargets([node.GetPath()])
            j.CreateBody1Rel().SetTargets([segment.GetPath()])
            j.CreateAxisAttr('X')
            j.CreateLocalPos0Attr(anchor)
            j.CreateLocalPos1Attr(anchor)
            j.CreateLowerLimitAttr(-22.)
            j.CreateUpperLimitAttr(22.)
            j.CreateBreakForceAttr(2.8)
            j.CreateBreakTorqueAttr(.034)
            drive=U.DriveAPI.Apply(j.GetPrim(),'angular')
            drive.CreateTargetPositionAttr(0.)
            drive.CreateTargetVelocityAttr(0.)
            drive.CreateStiffnessAttr(.00027)
            drive.CreateDampingAttr(.0000025)
            drive.CreateMaxForceAttr(.018)
        else:
            segment=node
        section(stage,segment,outline,int(n[-1]))


def observe(r,n):
    p=r['xyz_m']
    R=r['rot']
    values={}
    if r.get('griddle_revision')==REVISION:
        chords=geometry(n)[1]
    else:
        # Legacy d traces used circular cuts at known constant lengths.
        chords=[np.array([[-HALF,dy,0.],[HALF,dy,0.]]) for dy in (-EDGE,EDGE)]
    for name,chord in zip(names(n),chords):
        u=p[n]+chord@np.array(R[n]).T
        v=p[name]+chord@np.array(R[name]).T
        gap=np.linalg.norm(u-v,axis=1)
        angle=math.degrees(math.acos(np.clip(np.dot(np.array(R[n])[:,2],np.array(R[name])[:,2]),-1.,1.)))
        length=1000.*math.dist(*chord)
        values[name]=dict(aperture_mm=1000.*max(gap),angle_deg=angle,chord_mm=length,
                          open_length_mm=length if max(gap)>.002 or angle>25 else 0.)
    return values
