"""Hydrostatic puddle on the reseated pan with displacement by the bowl."""
import numpy as np
from vessel import OUTER_XYZ,OUTER_DA,OUTER

def outside_faces():
    # Same outer rings, wrap and quad diagonal as vessel.quadrature.
    # Reproject their current pose, not a planar retriangulation of points
    # that changes connectivity as the utensil rotates over the liquid.
    a=np.arange(OUTER[...,0].size,dtype=np.int32).reshape(OUTER.shape[:2])
    b=np.roll(a,-1,axis=1)
    faces=np.concatenate([np.stack([a[:-1],a[1:],b[1:]],axis=-1),
                          np.stack([a[:-1],b[1:],b[:-1]],axis=-1)])
    return np.ascontiguousarray(faces.reshape(-1,3))

OUTSIDE_FACES=outside_faces()
from blot import FACTOR
from stations import RHO

def size(mass):
    # Receding contact line of the seeded, whisked emulsion.
    r=.046*(max(1.e-12,mass)/.048)**(1./3)
    return r,mass/(RHO['sauce']*np.pi*r*r*FACTOR)

class Surface:
    def __init__(self,mass,rel,basis,pr):
        self.radius,self.depth=size(mass)
        self.slope=-pr[2,:2]/max(pr[2,2],.5)
        self.displaced=0.
        self.rel=rel;self.basis=basis
        # Integrate the water column excluded below the open rim. The
        # meniscus advances radially. The vertical head stays hydrostatic.
        if rel[2]>.049 or np.linalg.norm(rel[:2])>self.radius+.055:return
        xyz=OUTER_XYZ@basis.T+rel
        area=OUTER_DA@basis[2]
        r=np.linalg.norm(xyz[:,:2],axis=1)
        head=self.depth+xyz[:,:2]@self.slope
        z=xyz[:,2]
        init=self.radius
        for _ in range(8):
            excluded=np.maximum(0,head*np.clip((1-r/self.radius)/.08,0,1)-np.maximum(z,0))
            self.displaced=max(0.,area@excluded)
            self.radius=np.sqrt(init**2+self.displaced/(np.pi*FACTOR*max(self.depth,1.e-9)))

    def height(self,xy):
        taper=np.clip((1.-np.linalg.norm(xy,axis=-1)/self.radius)/.08,0,1)
        return np.maximum(0.,self.depth+xy@self.slope)*taper

    def vertices(self,disk,liquid_xy):
        # Exclude the bowl from the upper film. Rasterize the actual spoon
        # underside into pan-local coordinates only when partly submerged.
        xy=disk*self.radius
        z=self.height(xy)
        if self.displaced>1.e-11:
            q=OUTER.reshape(-1,3)@self.basis.T+self.rel
            faces=OUTSIDE_FACES
            floor=np.ones(len(xy))
            from project import lib,pointers
            lib.bowl_floor(len(xy),len(faces),self.radius,*pointers(xy,q,faces,floor))
            z=np.minimum(z,np.maximum(0,floor-.00002))
        return np.ascontiguousarray(np.c_[xy+liquid_xy,.007+z],dtype=np.float32)

    def draw(self,p,prepared=None):
        from geometry import arr
        points=self.vertices(p.disk,p.liquid_xy) if prepared is None else prepared.result()
        if p.wet_points is None or not np.array_equal(points,p.wet_points):
            data=arr(points)
            p.wet_mesh.GetPointsAttr().Set(data)
            if p.wet_points is None:
                p.wet_mesh.MakeVisible()
                p.film.MakeInvisible()
            p.wet_points=np.asarray(data)

def build_pool(p):
    from geometry import mesh
    theta=np.arange(180)*np.pi/90.
    rr=np.r_[np.linspace(.00001,.92,57),np.linspace(.93,1,8)]
    p.disk=(rr[:,None,None]*np.c_[np.cos(theta),np.sin(theta)]).reshape(-1,2)
    q=np.arange(len(p.disk)).reshape(len(rr),-1)
    n=np.roll(q,-1,axis=1)
    faces=np.stack([q[:-1],q[1:],n[1:],n[:-1]],axis=-1)
    p.wet_mesh=mesh(p.k.stage,'/World/Saute/SauceFilm',np.c_[p.disk*.001,np.zeros(len(p.disk))],
                    faces.reshape(-1,4),p.k.m['sauce'])
    p.wet_mesh.MakeInvisible()
    p.wet_points=None
