"""Pork support and contact constraints. All profiles in metres."""
import numpy as np
from .strands import PLATES
from scipy.spatial import cKDTree

# In-plane support radius of the bevelled cut, with allowance for surface relief.
def radius(s):
    return .00778*(1-.16*s.loss)
def height(s):
    return .00535*(1-.16*s.loss)
def gap(s):
    q=s.pork
    d=np.linalg.norm(q[:,None,:2]-q[None,:,:2],axis=2)
    r=radius(s)
    z=height(s)
    g=np.maximum(d-r[:,None]-r,abs(q[:,None,2]-q[None,:,2])-z[:,None]-z)
    g[np.diag_indices(80)]=1
    return float(g.min())

def spread(s,mask,center,limit,steps,garlic=False,spoon=False):
    # Project contacting cut faces, including loose lardons under the cloves.
    # Tangential slip is damped by the oil film in the pan and starch on plates.
    idx=np.flatnonzero(mask)
    if not len(idx):return
    r=radius(s)[idx]
    pts=s.pork[idx,:2].copy()
    v=s.pv[idx,:2].copy()
    tools=[(*q[:2],.022) for q in s.gar] if garlic else []
    if spoon:tools.append((*s.tool[:2],.033))
    s.p.f.spread(len(idx),pts,v,r,center,limit,steps,len(tools),np.asarray(tools,float))
    s.pork[idx,:2]=pts
    s.pv[idx,:2]=v

def sample_rods(x):
    # The same quarter-span cubic samples for meat, shreds and pepper.
    from .strands import solver
    if not hasattr(sample_rods,'kernel'):sample_rods.kernel=solver()[0].hermite
    samples=np.empty((len(x)*97,3))
    sample_rods.kernel(len(x),x,samples)
    return samples

def porcelain(p,xy):
    r=np.linalg.norm(xy-p[:2],axis=1)
    return p[2]+np.interp(r,[0,.048,.057,.070,.079,.093,.112,.128],[0,0,.001,.006,.013,.023,.027,.028])

def support(s,k,idx):
    plate=PLATES[k]
    pts=sample_rods(s.p.x[s.p.loc==k+1])
    q=s.pork[idx]
    xy=q[:,:2]
    h=height(s)[idx]
    top=porcelain(plate,xy)
    cos=np.cos(s.angle[idx])
    sin=np.sin(s.angle[idx])
    f=.0055*(1-.16*s.loss[idx])
    chips=s.shreds[:,672+32*k:704+32*k]
    garnish=np.ascontiguousarray(chips.reshape(-1,3)) if s.garnish[k]>0 else np.empty((0,3))
    heights=porcelain(plate,garnish[:,:2])
    s.p.f.support(len(pts),pts,len(q),q,cos,sin,f,top,len(garnish),garnish,heights)
    dt=np.where(s.just_off[idx],0.,.05)
    z=q[:,2]+dt*(s.pv[idx,2]-.5*9.81*dt)
    s.pv[idx,2]-=9.81*dt
    floor=top+h
    s.pork[idx,2]=np.maximum(floor,z)
    hit=idx[z<=floor]
    s.pv[hit]=0.
    s.support_gap[k]=np.max(s.pork[idx,2]-floor)
    s.meat_supported[k]=np.count_nonzero(z<=floor)
    if s.garnish[k]>0:
        xy=garnish[:,:2]
        r=np.linalg.norm(xy[:,None]-q[None,:,:2],axis=2)
        heights=np.maximum(heights,np.where(r<.0055,s.pork[idx,2]+h,0).max(1))
        chips[:,:,2]=(heights+.00055).reshape(2,32)
