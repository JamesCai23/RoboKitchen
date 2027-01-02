"""Vertical 4 mm sticks grip the silhouette from the tip upwards.
Distances are in metres. The cut hull is in the rigid body's local frame.
"""
import numpy as np
from scipy.spatial import ConvexHull
from .material import PAN, PLATE
from . import ceramic

R=.002
PRELOAD=.0008
MAX_GAP=.088
OPEN=.0024

def upper(w,i,rotation,z):
    """Convex projection clipped at the bottom of each upright shaft."""
    verts=w.scene.parts[i]['hull']@rotation.T
    h=w.scene.hulls[i]
    keep=verts[:,2]>=z
    points=verts[h.vertices[keep[h.vertices]],:2]
    if not len(points):return None
    if not keep[h.vertices].all():
        e=w.paper_edges[i]
        a,b=e[keep[e[:,0]]!=keep[e[:,1]]].T
        va,vb=verts[a],verts[b]
        t=(z-va[:,2])/(vb[:,2]-va[:,2])
        points=np.vstack((points,va[:,:2]+(vb-va)[:,:2]*t[:,None]))
    if len(points)<3 or np.ptp(points,0).min()<1.e-8:return None
    from scipy.spatial import QhullError
    try:poly=ConvexHull(points)
    except QhullError:return None
    return poly.equations,points[poly.vertices]

def section(polygon,ax,d):
    # The exact radius offset consists of translated edges and circular
    # vertex arcs. Intersect both families with the finger travel line.
    _,v=polygon
    e=np.roll(v,-1,axis=0)-v
    a=v+R*np.stack([e[:,1],-e[:,0]],axis=1)/np.maximum(np.linalg.norm(e,axis=1)[:,None],1.e-14)
    perp=np.stack([-ax[:,1],ax[:,0]],axis=1)
    def project(x,u):
        return u@x.T-(d*u).sum(1)[:,None]
    denom=perp@e.T
    t=-project(a,perp)/np.where(abs(denom)>1.e-12,denom,1.)
    edge=project(a,ax)+t*(ax@e.T)
    used=(t>=0)&(t<=1)&(abs(denom)>1.e-12)
    h=R*R-project(v,perp)**2
    r=np.sqrt(np.maximum(0.,h))
    pos=project(v,ax)
    lo=np.minimum(np.where(used,edge,np.inf).min(1),np.where(h>=0,pos-r,np.inf).min(1))
    hi=np.maximum(np.where(used,edge,-np.inf).max(1),np.where(h>=0,pos+r,-np.inf).max(1))
    return np.stack([lo,hi],axis=1)

def bounds(w,j,p,fp,rot):
    delta=p-fp
    span=w.feedback.bounds(w,j,rot,delta,R)
    if span is not None:return span
    eq=upper(w,j,rot,delta[2])
    if eq is None:return 0.,0.
    return section(eq,w.axis[None,:2],delta[None,:2])[0]

def candidates(w,j,attempt=0):
    center=w.pose[j,:3]
    best=None
    # Plan a centered pickup first. In crowds search higher along the
    # flank and shift the line of closure within the interior.
    for frac,spread,opening in [(0.,[0.],OPEN),(.26,[0.,-.003,.003],.0018),
                                (.48,[0.,-.005,.005,-.0025,.0025],.00145),
                                (.66,[0.,-.006,.006,-.003,.003],.00135)]:
        dz=frac*(w.high[j]-center[2])
        eq=upper(w,j,w.rot[j],dz)
        if eq is None:continue
        theta=np.tile(np.arange(40)*np.pi/40+attempt*np.pi/80,len(spread))
        axes=np.column_stack((np.cos(theta),np.sin(theta)))
        offset=np.repeat(spread,40)[:,None]*np.column_stack((-np.sin(theta),np.cos(theta)))
        limits=section(eq,axes,offset)
        eq=eq[0]
        ok=((offset@eq[:,:2].T+eq[:,2]).max(1)<-.002)
        width=limits[:,1]-limits[:,0]
        ok&=(width>.009)&(width+2*opening<=MAX_GAP)
        if not np.any(ok):continue
        axes,offset,limits,width=axes[ok],offset[ok],limits[ok],width[ok]
        # Both opening and closing sweep, including preload.
        sweep=(limits[:,None,:]+np.linspace(-PRELOAD,opening,5)[None,:,None]*[-1,1])
        tips=center[:2]+offset[:,None,:]+sweep.reshape(len(width),-1,1)*axes[:,None,:]
        z=center[2]+dz
        clearance=np.full(len(width),.018)
        for loc,rad,rim in [(w.at('strainer'),.1035,.058),(w.at('skimmer'),.0765,.075),
                            (PAN,.102,.047)]:
            if loc[2]-.005<z<loc[2]+rim+.004 and np.linalg.norm(center[:2]-loc[:2])<rad+.004:
                clearance=np.minimum(clearance,rad-R-np.linalg.norm(tips-loc[:2],axis=2).max(1))
        if np.linalg.norm(center[:2]-PLATE[:2])<.14:
            x,y=(tips-PLATE[:2]).transpose(2,0,1)
            clearance=np.minimum(clearance,z-R-PLATE[2]-ceramic.height(x,y).max(1))
        for other,p in enumerate(w.pose):
            if j==other or w.high[other]<z-R-.0004 or np.linalg.norm(p[:2]-center[:2])>.109:continue
            eq2=upper(w,other,w.rot[other],z-p[2]-R-.0004)
            if eq2 is None:continue
            eq2=eq2[0]
            dist=((tips-p[:2])@eq2[:,:2].T+eq2[:,2]).max(2).min(1)-R
            clearance=np.minimum(clearance,dist)
        score=clearance-.025*width-.12*np.linalg.norm(offset,axis=1)-.05*dz
        k=int(np.argmax(score))
        if best is None or clearance[k]>best[0]:
            best=(float(clearance[k]),np.r_[axes[k],0.],np.r_[offset[k],dz],
                  float(width[k]+2*opening),float(np.mean(limits[k])),opening)
        if best[0]>.0016:break
    return best

def choose(w,j,attempt):
    candidate=candidates(w,j,attempt)
    if candidate is None or candidate[0]<.00035:
        w.break_reason='no clear approach'
        return False
    w.approach_margin,w.axis,w.pick_offset,w.entry_gap,w.mid,w.opening=candidate
    w.gap=w.entry_gap
    return True

def opening(w,j,p,fp,rot,close,span=None):
    lo,hi=bounds(w,j,p,fp,rot) if span is None else span
    if not (.008<hi-lo<=MAX_GAP-2*w.opening and lo<0<hi):return False
    w.mid=(lo+hi)/2
    w.gap=hi-lo+2*(-PRELOAD if close else w.opening)
    return True

def pressure(w,j,p,fp,rot,span=None):
    lo,hi=bounds(w,j,p,fp,rot) if span is None else span
    if not (lo<0<hi and .008<hi-lo<MAX_GAP):return np.zeros(2)
    return np.clip(4750*np.array([w.mid-w.gap/2-lo,hi-w.mid-w.gap/2]),0.,4.5)

def measured(w,i):
    """Signed clearance of the open or loaded shafts at their live centers."""
    p=w.at('sticks')
    shafts=p[:2]+(w.mid+np.array([-1,1])[:,None]*w.gap/2)*w.axis[:2]
    margin=np.full(2,.1)
    x,y=(shafts-PLATE[:2]).T
    if np.hypot(x,y).max()<.15:
        margin=np.minimum(margin,p[2]-R-PLATE[2]-ceramic.height(x,y))
    for loc,rad,rim in [(w.at('strainer'),.1035,.058),(w.at('skimmer'),.0765,.075),(PAN,.102,.047)]:
        if loc[2]-.005<p[2]<loc[2]+rim+.004 and np.linalg.norm(p[:2]-loc[:2])<rad+.004:
            margin=np.minimum(margin,rad-R-np.linalg.norm(shafts-loc[:2],axis=1))
    for j,other in enumerate(w.pose):
        if j==i or w.high[j]<p[2]-R or np.linalg.norm(other[:2]-p[:2])>.115:continue
        upper_hull=upper(w,j,w.rot[j],p[2]-R-other[2])
        if upper_hull is not None:
            eq=upper_hull[0]
            margin=np.minimum(margin,((shafts-other[:2])@eq[:,:2].T+eq[:,2]).max(1)-R)
    return margin
