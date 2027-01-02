"""Opposed 4 mm tips, in metres. Measurements use the current rotation of the cut hull."""
import numpy as np
from scipy.ndimage import maximum_filter

from .grip import R,PRELOAD,OPEN,MAX_GAP,choose,opening,pressure,candidates,bounds
from . import ceramic
from .candidates import sweep,profiles
from .material import PLATE, PAN
STROKE = .0007   # max jaw adjustment per 1/240 second

def limit(v,cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1.e-12))

def drive(delta,velocity,loaded):
    # The braking distance must fit before each bend, including when loaded.
    speed=min(1.65 if loaded else 1.9,np.sqrt(2*12*np.linalg.norm(delta)))
    return limit(85*(limit(47*delta,speed)-velocity),16. if loaded else 22.)

def release(w):
    w.gap=min(MAX_GAP,w.gap+2*(PRELOAD+getattr(w,'opening',OPEN)))

def traction(w,j,p,v,fp,fv,rot,acc):
    """Limited jaw travel follows changes of the two contact witnesses.
    Break the grasp before applying traction if either tip loses pressure.
    """
    err=p-fp-w.offset
    w.grip_error=max(w.grip_error,float(np.linalg.norm(err)))
    old=np.array([w.mid,w.gap])
    # The jaw moves against the same two hull witnesses in this substep.
    span=bounds(w,j,p,fp,rot)
    valid=opening(w,j,p,fp,rot,True,span)
    w.mid,w.gap=old+np.clip([w.mid,w.gap]-old,-STROKE,STROKE)
    normal=pressure(w,j,p,fp,rot,span)
    if w.grip_error>.006 or not valid or normal.min()<=0:
        w.break_reason='slip' if w.grip_error>.006 else 'open contact'
        w.grip=None
        return None
    w.squeeze+=normal/12
    base=w.massfood[j]*(acc+[0.,0.,9.81])-w.material_force[j]
    cap=min(3.6,.98*normal.min())
    load=limit(base+w.massfood[j]*(4800*err+110*(v-fv[:3])),cap)
    twist=limit(-w.massfood[j]*.00035*50*fv[3:],.002*cap)
    return base,load,twist

# Tool geometry is sensed at every decision. Only the coordinate grids
# and the intrinsic ceramic heightfield are invariant.
_RX,_RY=np.mgrid[-15:16,-15:16].reshape(2,-1)
_XY=.003*np.stack([_RX,_RY],axis=1)
_GRID=np.arange(-90,91)*.003
_CERAMIC=ceramic.height(_GRID[:,None],_GRID[None,:])

def profile(w,i):
    """Sample the true upper and lower surfaces on a 3 mm horizontal grid."""
    eq=w.scene.hulls[i].equations
    normals=eq[:,:3]@w.rot[i].T
    vertices=w.hull[i]@w.rot[i].T
    x,y,xy=_RX,_RY,_XY
    # Silhouette including facets parallel to vertical rays.
    from scipy.spatial import ConvexHull
    sides=ConvexHull(vertices[:,:2]).equations
    keep=(xy@sides[:,:2].T+sides[:,2]).max(1)<0
    xy=xy[keep]
    dz=normals[:,2]
    low,high=profiles(xy@normals[:,:2].T,eq[:,3],dz)
    return x[keep],y[keep],low,high

def drop(w,i,base,offset,radius=None,box=None):
    """Select a clear vertical descent using the current stack, not a nominal layer."""
    base=np.asarray(base)
    height=np.full((181,181),base[2])
    serving=np.linalg.norm(base-PLATE)<.001
    if serving:
        height+=_CERAMIC
    for j,p in enumerate(w.pose):
        d=p[:3]-base
        if j==i or not (-.005<d[2]<.17) or np.linalg.norm(d[:2])>.258:continue
        x,y,_,upper=profile(w,j)
        u,v=np.rint(d[:2]/.003).astype(int)+90
        np.maximum.at(height,((u+x).clip(0,180),(v+y).clip(0,180)),p[2]+upper)
    height=maximum_filter(height,size=5 if box is not None else 3)
    x,y,lower,_=profile(w,i)
    spread=w.gap/2+PRELOAD+w.opening
    # Sweep both shafts up after loosening. Keep clear of elevated neighbours.
    tips=(w.mid+np.array([-1,1])*(spread+R))[:,None]*w.axis[:2]+w.offset[:2]
    if radius is not None:
        a,b=np.mgrid[-45:46:2,-45:46:2].reshape(2,-1)
        # Project both the hull and tips onto the interior of the vessel.
        vertices=(w.hull[i]@w.rot[i].T)[:,:2]
        from scipy.spatial import ConvexHull
        outline=vertices[ConvexHull(vertices).vertices]

        outline=np.vstack((outline,tips))
        # The syrup vessel has a 102 mm clear bore. Retain 1 mm of tracking
        # reserve for the radius-inclusive envelope of the opening tips.
        if np.linalg.norm(base-PAN)<.001:radius=min(radius,.1035)
        within=((.003*a[:,None]+outline[:,0])**2+(.003*b[:,None]+outline[:,1])**2).max(1)<(radius-.0025)**2
        a,b=a[within],b[within]
    else:
        a,b=np.mgrid[-66:67:2,-42:43:2].reshape(2,-1)
        verts=w.hull[i]@w.rot[i].T
        within=((np.maximum(abs(.003*a+verts[:,0].min()),abs(.003*a+verts[:,0].max()))<box[0]-.009)&
                (np.maximum(abs(.003*b+verts[:,1].min()),abs(.003*b+verts[:,1].max()))<box[1]-.009))
        a,b=a[within],b[within]
    if not len(a):raise RuntimeError(f'no clear descent in vessel for {i}')
    z,peak=sweep(a,b,x,y,height,lower)
    z=np.maximum(z,base[2]+w.pose[i,2]-w.low[i])
    xy=np.column_stack([a,b])*.003
    # Nearest height samples plus dilation cover radius, open stroke and cell error.
    shaft=np.vstack([(w.mid+np.array([-1,1])[:,None]*d)*w.axis[:2]+w.offset[:2]
                     for d in (w.gap/2,spread)])
    u,v=np.rint(shaft.T/.003).astype(int)
    top=maximum_filter(height,size=5)[90+a[:,None]+u,90+b[:,None]+v].max(1)
    z=np.maximum(z,top+R+.0008-w.offset[2])
    if serving:
        # A projected grid can omit a thin corner. Use the entire hull for
        # the rim bound including the first vertical intersection.
        v=w.hull[i]@w.rot[i].T
        # The rim constraint can only raise a candidate. Evaluate the
        # current best first, then all candidates whose lower bound can
        # beat or tie that feasible cost. Preserve original argmin order.
        travel=.16*np.linalg.norm(xy-offset,axis=1)
        radial=.08*np.linalg.norm(xy,axis=1)
        lower=z+travel+radial
        first=lower.argmin()
        def seat(idx):
            floor=ceramic.height(xy[idx,0,None]+v[:,0],xy[idx,1,None]+v[:,1])
            z[idx]=np.maximum(z[idx],base[2]+(floor-v[:,2]).max(1))
        seat(slice(first,first+1))
        feasible=z[first]+travel[first]+radial[first]
        remaining=np.flatnonzero(lower<=feasible)
        for l in range(0,len(remaining),128):seat(remaining[l:l+128])
    score=z+.23*np.linalg.norm(xy-offset,axis=1)
    if box is not None:
        score+=.12*(peak>base[2]+.0001)
    if radius is not None and radius<=.077:
        # Minimise overlap and leave the centre free until the last pieces.
        score=z+.055*np.linalg.norm(xy-offset,axis=1)+.025*(peak>base[2]+.0001)
    if serving:
        # Prefer the flat well. Any overlap with another bite or the rising
        # rim raises the descent limit, including under a projecting corner.
        score=z+travel+radial
    ix=score.argmin()
    return np.r_[base[:2]+xy[ix],z[ix]+(.002 if serving else .006)]
