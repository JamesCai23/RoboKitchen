"""01P. Each cut has its own convex hull and continuous outer-rind coordinates."""
import math
import numpy as np
from . import visual as v


def neighbour(parts,p):
    """Join adjacent cuts at their interfaces. Avoid a long lever to the first heel."""
    lot=[q for q in parts if q.lot==p.lot]
    if p.form=='baton':
        i,j,*_=p.shape
        if i==j==0:return None
        parent=(i-1,j) if i else (i,j-1)
        return next(q for q in lot if q.form=='baton' and q.shape[:2]==parent)
    if p.name.startswith('BatonEnd'):
        return next(q for q in lot if q.form=='baton' and q.shape[:2]==(0,1))
    i=lot.index(p)
    return lot[i-1] if i else None


def seam_gap_mm(parts,row):
    """Largest separation of anchor points of bonded neighbours before release."""
    max_gap=0.
    xyz,R=row['xyz_m'],row['rot']
    released=row['metrics']['released']
    for p in parts:
        blade='Knife'+str(int(p.lot[-1])-1)
        if blade in released:continue
        q=neighbour(parts,p)
        if q is None:continue
        half=np.subtract(p.p,q.p)*.5
        a=xyz[p.name]-np.array(R[p.name])@half
        b=xyz[q.name]+np.array(R[q.name])@half
        max_gap=max(max_gap,math.dist(a,b))
    return max_gap*1000.


def skin(theta,x):
    q=.64+.34*math.sin(7*theta+.44*math.sin(31*x))**4
    q+=.14*math.cos(19*theta+.03*math.sin(x*71.))+.053*math.cos(150*x+theta*33)
    return (.026*q,.151*q,.017*q)


def baton(stage,obj,p):
    """Two half-rows and four columns tessellate the flattened courgette cross-section."""
    from pxr import UsdPhysics as P
    row,col,nr,nc=p.shape
    x,y,z=p.size
    sign=1 if row else -1
    origin=(col-(nc-1)*.5)*y
    def level(q):
        f=(q+origin)/(.5*y*nc)
        return (.5-.849*abs(f)**3.97)*z
    # Start at the central cut face and follow the outer arc backwards.
    ring=[(-.5*y,-.5*z),(.5*y,-.5*z)]
    ring+=[(q,level(q)) for q in np.linspace(.5*y,-.5*y,18)]
    if sign<0:ring=ring[::-1]
    n=len(ring)
    inner=(.711,.779,.397)
    m=v.Surface()
    for j,t in enumerate(np.linspace(-x*.5,x*.5,22)):
        for i,(q,h) in enumerate(ring):
            m.pts.append((t,q,sign*h))
            rind=abs(level(q)-h)<.0001
            theta=math.atan2(sign*(h+.5*z),q+origin)
            m.colours.append(skin(theta,t) if rind else inner)
            if j:
                a=j*n+i
                b=j*n+(i+1)%n
                m.faces.append((a-n,b-n,b,a))
    m.faces.extend([tuple(reversed(range(n))),tuple(range(21*n,22*n))])
    m.emit(stage,obj,'Rind').CreateDoubleSidedAttr(True)
    # A watertight convex cooking proxy, with 0.15 mm joint clearance.
    hull=v.Surface()
    for j,t in enumerate((-.5*x+.00022,.5*x-.00022)):
        for i,(q,h) in enumerate(ring):
            hull.pts.append((t,q*.975,sign*(h*.975-.000032)))
            hull.colours.append(inner)
            if j:
                a=j*n+i
                b=j*n+(i+1)%n
                hull.faces.append((a-n,b-n,b,a))
    hull.faces.extend([tuple(reversed(range(n))),tuple(range(n,2*n))])
    shape=hull.emit(stage,obj,'BatonHull')
    shape.MakeInvisible()
    P.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')


def stem(m,x,rt,rz):
    shade=(.086,.142,.021)
    m.lump((-.51*x,0.,0.),(.0032,rt*.51,rz*.51),shade,19,8,exponent=.65)
    m.lump((-.82*x,.0004,0.),(.0057,rt*.26,rz*.29),(.123,.161,.034),16,7,exponent=.59)
    for j in range(8):
        a=math.tau*j/8
        m.lump((-.56*x,rt*.286*math.cos(a),rz*.286*math.sin(a)),(.0048,.00147,.00102),
               (.152,.188,.037),10,6)
    m.lump((-1.287*x,.0003,0.),(.00077,rt*.204,rz*.238),(.338,.296,.104),13,6)
