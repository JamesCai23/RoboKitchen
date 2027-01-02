"""Portioned 03C4 seasoning. One chip identity in storage, pinch and flight."""
from functools import lru_cache
import numpy as np
from .grains import shards,shard_faces
from .anatomy import Mesh

def cross2(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]

def above_face(points,triangles):
    # Elevation of every point above triangles that contain its XY projection.
    a,b,c=triangles.transpose(1,0,2)
    u,v=b-a,c-a
    d=points[:,None,:]-a
    area=cross2(u,v)
    valid=abs(area)>1.e-16
    area=np.where(valid,area,1.)
    x=cross2(d,v)/area
    y=cross2(u,d)/area
    ok=valid&(x>=0.)&(y>=0.)&(x+y<=1.)
    return ok,d[:,:,2]-x*u[:,2]-y*v[:,2]

def drop(p,existing,faces,edges):
    # Latest contact of a vertical sweep. For two closed polyhedra
    # extrema occur at projected vertex-face or edge-edge intersections.
    q=existing[:,faces,:].reshape(-1,3,3)
    ok,h=above_face(p,q)
    z1=-h[ok].min(initial=np.inf)
    ok,h=above_face(existing.reshape(-1,3),p[faces])
    z2=h[ok].max(initial=-np.inf)
    a,b=p[edges].transpose(1,0,2)
    c,d=existing[:,edges,:].reshape(-1,2,3).transpose(1,0,2)
    u=(b-a)[:,None,:]
    v=d-c
    offset=c-a[:,None,:]
    det=cross2(u,v)
    ok=abs(det)>1.e-16
    det=np.where(ok,det,1.)
    t=cross2(offset,v)/det
    s=cross2(offset,u)/det
    ok&=(t>=0.)&(t<=1.)&(s>=0.)&(s<=1.)
    z3=(offset[:,:,2]+s*v[:,2]-t*u[:,:,2])[ok].max(initial=-np.inf)
    return max(z1,z2,z3)

@lru_cache(maxsize=2)
def lots(lot):
    if lot not in ('salt','black_pepper'):raise ValueError(lot)
    salt=lot=='salt'
    rng=np.random.default_rng(651 if salt else 722)
    dose=.00025 if salt else .000075
    n=148 if salt else 92
    weight=np.clip(rng.lognormal(-.22,.49 if salt else .69,(4,n)),.16,2.42)
    mass=(dose*weight/weight.sum(1)[:,None]).ravel()
    xyz,face,base,trans,rough=shards(mass,np.full(len(mass),salt))
    edges=np.unique(np.sort(np.column_stack([face.ravel(),np.roll(face,1,axis=1).ravel()]),axis=1),axis=0)
    radius=np.linalg.norm(xyz[:,:,:2],axis=2).max(1)
    centres=np.zeros((4*n,2))
    for j,chip in enumerate(xyz):
        # Short random packing search around the source dish. Prefer
        # broad support at the current pile surface. No lattice sites.
        radius_limit=(.0112 if salt else .00885)-radius[j]
        r=radius_limit*np.sqrt(rng.random(12))
        a=2.*np.pi*rng.random(len(r))
        targets=np.column_stack([r*np.cos(a)+(-.0107 if salt else .0101),r*np.sin(a)])
        if j:
            d2=np.sum((targets[:,None]-centres[:j])**2,axis=2)
            top=xyz[:j,:,2].max(1)
            near=d2<(.78*(radius[j]+radius[:j]))**2
            peak=np.where(near,top,.004).max(1)
            score=peak+.00046*rng.random(len(peak))+.00065*(r/radius_limit)**2
            winner=np.argmin(score)
            close=d2[winner]<(radius[j]+radius[:j])**2
        else:winner=0
        centres[j]=targets[winner]
        chip[:,:2]+=centres[j]
        z=.004
        if j and close.any():z=max(z,drop(chip,xyz[:j][close],face,edges))
        chip[:,2]+=z
    pieces=[]
    for start in range(0,4*n,n):
        w=slice(start,start+n)
        pieces.append((mass[w],xyz[w],face,base[w],trans[w],rough[w]))
    return tuple(pieces)

def batch(lot,kg):
    dose=.00025 if lot=='salt' else .000075
    count=round(kg/dose)
    if not 0<=count<=4 or abs(kg-dose*count)>1.e-10:raise ArithmeticError('03C4 pinch allocation')
    return count

def supply(lot,kg):
    count=batch(lot,kg)
    layers=lots(lot)[:count]
    xyz=np.concatenate([p[1]for p in layers])
    face=layers[0][2]
    colors=np.concatenate([p[3]+p[4][:,:,None]*np.array([.617,.520,.373])for p in layers])
    rough=np.concatenate([p[5]for p in layers])
    return Mesh(xyz.reshape(-1,3),shard_faces(len(xyz),face),np.clip(colors.reshape(-1,3),.001,1.),rough.ravel())
