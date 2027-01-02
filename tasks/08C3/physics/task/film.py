"""Per-material emulsion. Only the optical projection runs in worker threads."""
import ctypes as ct
from collections import defaultdict
from pathlib import Path
import numpy as np
from .geometry import noise,combine
from .solver import KIND,HI,LO,DENS

lib=ct.CDLL(str(Path(__file__).with_name('patina.so')))
def array(dtype):
    # The caller owns the arrays for the entire native call. Avoid constructing
    # a second ndarray ctypes wrapper and a cast object for every region.
    class Buffer:
        @staticmethod
        def from_param(a):
            if a.dtype.type!=dtype or not a.flags.c_contiguous or not a.dtype.isnative:
                raise TypeError(('invalid layer array',dtype,a.dtype,a.strides))
            return ct.c_void_p(a.ctypes.data)
    return Buffer
D,F,I=array(np.float64),array(np.float32),array(np.int32)
lib.layer.argtypes=[ct.c_int]*4+[D,I,D,D,F,D,ct.c_double,ct.c_double,F,I,D,F,D]
lib.layer.restype=ct.c_int
lib.blend.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,D,F]
lib.blend.restype=None
seat=lib.seat
seat.argtypes=[ct.c_int,D,ct.c_double,ct.c_double,ct.c_double]
seat.restype=ct.c_int

def substrate(scene,i):
    # Immutable surface coordinates only. No deposit, temperature, pigment
    # or camera sample is determined when the food mesh is constructed.
    k=scene.k
    key=('wet_geometry',i,k.b[i,LO],k.b[i,HI])
    if key not in scene.cache:
        p,faces,_=combine(k.geo[k.names[i]].values())
        if k.b[i,KIND]==3:p[:,2]*=(k.b[i,LO]+k.b[i,HI])/np.ptp(p[:,2])
        a,b,c,d=p[faces].transpose(1,0,2)
        norm=.5*np.cross(c-a,d-b)
        areas=np.linalg.norm(norm,axis=1)
        area=np.bincount(faces.ravel(),weights=np.repeat(areas*.25,4),minlength=len(p))
        normals=np.zeros_like(p)
        for v in faces.T:np.add.at(normals,v,norm)
        normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-10)
        texture=noise(p,.004,181+i);fine=noise(p,.0019,10+i)
        grain=np.column_stack((.135*texture,.067*fine,np.clip(1+.14*texture+.065*fine,.63,1.26)))
        scene.cache[key]=(np.ascontiguousarray(p),np.ascontiguousarray(faces,dtype='i'),
                          area,normals,grain,area.sum())
    return key

def profile(scene,i,side,sources,key):
    k=scene.k
    original,faces,area,normals,grain,total_area=scene.cache[key]
    bins=defaultdict(lambda:np.zeros(4))
    for mass,local in sources:
        j=int(local[2]<0)
        mobile=max(0.,1-k.bound[i,j]/max(1.e-14,k.coat_mass[i,0,j]))
        v=mass*mobile/DENS['dressing']
        pack=bins[tuple(np.rint(local/.004))]
        pack[:3]+=local*v;pack[3]+=v
    vol=sum(v[3] for v in bins.values())
    if vol<1.e-12:return
    if side<0:normals=-normals
    points=np.empty(original.shape,'f');active=np.empty_like(faces)
    alpha=np.empty(len(points));opacity=np.empty(len(points),'f');stats=np.empty(4)
    count=lib.layer(len(points),len(faces),len(bins),int(k.b[i,KIND]==3),
                    original,faces,area,normals,grain,np.asarray(list(bins.values())),
                    vol,total_area,points,active,alpha,opacity,stats)
    if count<0:return
    mesh,peak,covered,integral=stats
    k.film_metrics[k.names[i]+'_'+str(side)]=dict(volume_ml=float(vol*1e6),
        mesh_ml=float(mesh*1e6),peak_mm=float(peak*1000),covered_cm2=float(covered*1e4),
        opacity_area_mean=float(integral/total_area),mean_mm=float(1000*vol/covered))
    return points,active[:count],alpha,opacity

def coating(scene,i,side,sources):
    k=scene.k
    name=k.names[i]
    key=substrate(scene,i)
    source=tuple((m,tuple(local)) for m,local in sources)
    shape=(key,source,tuple(k.bound[i]),tuple(k.coat_mass[i,0]))
    slot=('shell',i,side)
    if slot not in scene.cache or scene.cache[slot][0]!=shape:
        scene.cache[slot]=shape,profile(scene,i,side,sources,key)
    shell=scene.cache[slot][1]
    if shell is None:return
    p,active,alpha,opacity=shell
    # Reuse only if every contributing region AND optical depth are unchanged.
    base=[scene.colours(name,reg,v,c) for reg,(v,f,c) in k.geo[name].items()]
    slot=('blend',i,side)
    old=scene.cache.get(slot)
    if old is not None and alpha is old[0] and all(a is b for a,b in zip(base,old[1])):
        return old[2]
    color=np.empty_like(p)
    # Material regions are already in the same order as the combined surface.
    # Blend the original doubles directly, without concatenating the base RGB.
    if any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in base):
        raise ValueError('invalid coating base')
    sizes=(ct.c_int*len(base))(*(len(a) for a in base))
    data=(ct.c_void_p*len(base))(*(a.ctypes.data for a in base))
    lib.blend(len(base),sizes,data,alpha,color)
    patch=p,active,color,opacity
    scene.cache[slot]=alpha,base,patch
    return patch
