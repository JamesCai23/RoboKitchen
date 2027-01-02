"""Per-exposure cubic fields on a one-millimetre wet surface lattice."""
import ctypes as ct
from functools import lru_cache
import numpy as np
from grid import N,DX,lib,smooth_mass
from plan import PLATES,SX,SY,bowl_height,dish_z
from surface_math import spline

P,I=ct.c_void_p,ct.c_int
lib.wet.argtypes=[I,I,I,I,ct.c_bool]+[P]*10
lib.wet.restype=I
lib.raster_batch.argtypes=[P,P,P,I,I]
lib.raster_batch.restype=None
lib.drape.argtypes=[P,P,P,P,P,P,I,I]
lib.drape.restype=None
assert N==65 and DX==.005

@lru_cache(1)
def lattice():
    # Material-space wavelengths and static tool profiles only.
    x,y=np.meshgrid((np.linspace(0,N-1,321)-N//2)*DX,(np.linspace(0,N-1,321)-N//2)*DX,indexing='ij')
    texture=.48*np.sin(588*x+2*np.cos(284*y))+.34*np.sin(921*y+2*np.sin(403*x))+.18*np.sin(1760*x-1003*y)
    ridges=np.sin(341*y+213*x+1.7*np.sin(492*x-170*y))
    shade=.13*np.sin(222*y+np.cos(124*x))
    blisters=np.maximum(0,.47*np.sin(678*x+3*np.sin(223*y))+.53*np.cos(874*y+1.7*np.sin(503*x+225*y)))**4
    return np.stack([x,y,texture,ridges,shade,blisters],-1)

@lru_cache(128)
def profile(j,i0,i1,j0,j1):
    # Generate coordinates with the same local endpoints as the interpolant.
    # At a strict lip boundary a global linspace can round to the other side.
    x=(np.linspace(i0,i1,5*(i1-i0)+1)[:,None]-N//2)*DX
    y=(np.linspace(j0,j1,5*(j1-j0)+1)[None,:]-N//2)*DX
    if j==5:
        return np.where((x/SX)**2+(y/SY)**2<1,bowl_height(x,y),-1.)
    d=np.hypot(x,y)
    return np.where(d<(.119 if j else .134),dish_z(d) if j else .001,-1.)

def film_block(sauce,j,origin,rot,pos,mass,temp,state,fraction,base):
    width=2.8 if sauce else 1.9
    bed=smooth_mass(pos,mass,width) if not sauce else base
    covered=bed>.00023
    if not covered.any():return
    i,u=np.flatnonzero(covered.any(1))[[0,-1]]
    j0,v=np.flatnonzero(covered.any(0))[[0,-1]]
    lo=max(0,int(i)-1);left=max(0,int(j0)-1)
    a=spline(N,lo,min(N-1,int(u)+1));b=spline(N,left,min(N-1,int(v)+1))
    fields=np.stack((bed,smooth_mass(pos,mass*temp,width),smooth_mass(pos,mass,.92),
        smooth_mass(pos,mass*fraction,width) if sauce else base,smooth_mass(pos,mass*state,width)))
    fine=np.ascontiguousarray((a@fields)@b.T)
    _,nx,ny=fine.shape
    size=nx*ny
    xyz=np.empty((size,3),np.float32);rgb=np.empty_like(xyz)
    temps=np.empty(size);faces=np.empty((size,4),np.int32)
    atlas=lattice()
    floor=profile(1 if j==2 else j,lo,lo+(nx-1)//5,left,left+(ny-1)//5)
    origin=np.ascontiguousarray(origin,np.float64);rot=np.ascontiguousarray(rot,np.float64)
    count=I()
    n=lib.wet(nx,ny,5*lo,5*left,sauce,atlas.ctypes.data,floor.ctypes.data,fine.ctypes.data,
        origin.ctypes.data,rot.ctypes.data,xyz.ctypes.data,rgb.ctypes.data,
        temps.ctypes.data,faces.ctypes.data,ct.byref(count))
    if n:return xyz[:n],faces[:count.value],rgb[:n],temps[:n]

def raster_inputs(scene):
    buffers=[];rows=[]
    for _,ids,m,*_ in scene.food_render:
        support=np.ascontiguousarray(scene.f.support[ids],np.int64)
        buffers.extend((support,m.positions))
        rows.append((m.positions.ctypes.data,len(ids),len(m.positions)//len(ids),support.ctypes.data))
    for m in scene.blobs.values():
        if len(m.positions):
            buffers.append(m.positions)
            rows.append((m.positions.ctypes.data,1,len(m.positions),0))
    return np.asarray(rows,np.uintp),buffers

def leaf_support(inputs,j,center,vertices,fold,offset,z0):
    center=np.ascontiguousarray(center,np.float64)
    height=np.full((337,337),.006 if j else .001)
    rows,buffers=inputs
    lib.raster_batch(height.ctypes.data,center.ctypes.data,rows.ctypes.data,len(rows),j)
    q=np.ascontiguousarray(vertices,np.float64)
    lib.drape(height.ctypes.data,center.ctypes.data,q.ctypes.data,fold.ctypes.data,
              offset.ctypes.data,z0.ctypes.data,len(q),q.shape[1]*q.shape[2])
    return q
