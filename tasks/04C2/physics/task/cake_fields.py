"""Fixed material coordinates for a cake and its complementary cut faces."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from .surfaces import domain,grid,skin_contact,crumb_relief,available_water

@lru_cache(48)
def basis(index,part,flipped):
    x,y,u,b,c,d=domain(index,part,flipped)
    pore=np.clip((-d-.47)*2.9,0.,1.)
    height=1.105-.33*u**4-.17*u**20+.046*b+.03*d
    bend=np.maximum(y,0.)**2+.5*x*x
    radial=np.clip((u-.73)*4.2,0.,1.)
    fields=[];faces=[];offset=0
    def add(columns,reverse=False):
        nonlocal offset
        cells=np.stack(np.broadcast_arrays(*columns),axis=-1).astype('f4')
        triangles=grid(*cells.shape[:2]).reshape(-1,3)
        faces.append((triangles[:,::-1] if reverse else triangles)+offset)
        fields.append(cells.reshape(-1,13))
        offset+=len(fields[-1])
    gain=1.+.058*b+.05*c+.06*d
    for face in (0,1):
        contact=skin_contact(x,y,b,c,d,pore,index,face)
        add((x,y,0.,0.,height,pore,bend,face,radial,gain,contact,.288+.065*c,face),bool(face))
    def seam(ix,cut):
        q=np.linspace(0,1,15)[:,None]
        w,t=x[ix],y[ix]
        bulge,shade,rough=crumb_relief(w,t,q,index,cut)
        add((w,t,bulge if cut else bulge*w,0. if cut else bulge*t,
             height[ix],pore[ix],bend[ix],q,radial[ix],shade,0.,rough,2))
    for j in (0,-1):seam((slice(None),j),False)
    if part:seam((-1 if part==1 else 0,slice(None)),True)
    return np.concatenate(fields),np.concatenate(faces)

@lru_cache(24)
def crust_chart(index,face):
    """Projected material triangles and barycentric basis of a resting crust."""
    from scipy.spatial import cKDTree
    fields,_=basis(index,0,face)
    x,y,u,_,_,_=domain(index,0,face)
    points=np.column_stack((x.ravel(),y.ravel()))
    tri=grid(*x.shape).reshape(-1,3)
    a,b,c=points[tri].transpose(1,0,2)
    v,w=b-a,c-a
    det=v[:,0]*w[:,1]-v[:,1]*w[:,0]
    ok=abs(det)>1.e-12
    indices=tri[ok]
    # The liner and bite share this unwarped material chord.
    phi=np.linspace(np.pi/2,-np.pi/2,len(x)) if face else np.linspace(-np.pi/2,np.pi/2,len(x))
    chord=np.broadcast_to((np.sin(phi)*(-1 if face else 1))[:,None],x.shape)
    skin=fields[(1-face)*x.size:(2-face)*x.size]
    values=np.column_stack((fields[:x.size][:,[4,5,6,8]],chord.ravel(),skin[:,9:11]))
    return cKDTree(points[indices].mean(axis=1)),a[ok],v[ok],w[ok],det[ok],indices,values

def crust_coordinates(r,xy):
    tree,a,v,w,det,indices,values=crust_chart(r.id,r.face)
    query=(xy-r.p[:2])/r.radius
    if r.face:query[:,0]*=-1.
    _,k=tree.query(query,k=20)
    d=query[:,None,:]-a[k]
    b=(d[:,:,0]*w[k,1]-d[:,:,1]*w[k,0])/det[k]
    c=(v[k,0]*d[:,:,1]-v[k,1]*d[:,:,0])/det[k]
    weights=np.stack((1.-b-c,b,c),axis=-1)
    lo=weights.min(axis=2)
    rows=np.arange(len(xy))
    pick=lo.argmax(axis=1)
    weights=weights[rows,pick]
    fields=np.einsum('ij,ijk->ik',weights,values[indices[k[rows,pick]]])
    return lo[rows,pick]>=-1.e-6,fields

class NativeCake:
    def __init__(self,library):
        self.library=ct.CDLL(str(library))
        self.eval=self.library.cake_vertices
        self.eval.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.eval.restype=None
    def surface(self,round_,part):
        from .surfaces import Surface
        r=round_
        fields,faces=basis(r.id,part,r.face)
        state=np.asarray([r.radius,r.thickness,r.bend,r.face,*r.temp.ravel(),*r.set.ravel(),*r.brown.ravel(),min(1.,r.oil/max(1.e-10,.035*r.m)),available_water(r)],dtype='f4')
        vertices=np.empty((len(fields),10),'f4')
        self.eval(fields.ctypes.data,len(fields),state.ctypes.data,vertices.ctypes.data)
        return Surface(vertices,faces)
