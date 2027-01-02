"""Dry material transport through free flight. World coordinates in metres."""
import numpy as np
from scipy.spatial import cKDTree
from .physics import Contact
from .anatomy import Mesh
from .grains import shard_faces

class Sprinkle:
    def __init__(self,host,p):
        self.lot=lot=p['lot']
        self.i=p['idx']
        self.f=host.kitchen.fish[self.i]
        self.rng=host.kitchen.rng
        from .granary import batch
        self.layer=batch(lot,host.kitchen.available[lot])
        self.mass,raw,self.face,self.base,self.trans,self.rough=host.store[lot][self.layer]
        if abs(float(self.mass.sum())-p['kg'])>1.e-11:raise ArithmeticError('pinch mass')
        # Keep the exact support geometry when the external pinch begins.
        # Subsequent release adds ballistic velocity and rotation only.
        W=host.R('seasoning_bowl')
        absolute=raw@W.T+host.get('seasoning_bowl')
        centre=absolute.mean(1)
        p['p']=np.average(centre,axis=0,weights=self.mass)
        self.shape=absolute-centre[:,None,:]
        self.live=np.ones(len(self.mass),bool)
        self.radius=-self.shape[:,:,2].min(1)
        self.offset=centre-p['p']
        self.pos=self.offset+p['p']
        self.vel=None
        self.free=False
        self.age=0.
    def release(self,p):
        self.free=True
        self.pos=self.offset+p['p']
        self.vel=np.broadcast_to(p['v'],self.pos.shape).copy()
        # Fan the pinch down the long axis using the measured cut rotation.
        fan=self.rng.normal(0,[.075,.119,.030],self.pos.shape)
        fan[:,1]+=self.rng.uniform(-.405,.405,len(fan))
        self.vel+=fan@p['axes'].T
        # Build a search on the current deformed cut. Measured body motion is applied on
        # every substep. Local topology is unchanged over the short airborne interval.
        self.indices,self.tri=self.f.impact_surface()
        self.tree=cKDTree(self.tri[:,:,:2].mean(1))
        self.top=self.tri[:,:,2].max()
    def impact(self,host,q,xyz,depth):
        if not len(q):return
        _,l=self.tree.query(xyz[:,:2],k=32)
        a,b,c=self.tri[l].transpose(2,0,1,3)
        ab=b-a
        ac=c-a
        ap=xyz[:,None,:2]-a[:,:,:2]
        def cross(u,v):return u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
        det=cross(ab,ac)
        u=cross(ap,ac)/np.where(abs(det)>1.e-15,det,1.)
        v=cross(ab,ap)/np.where(abs(det)>1.e-15,det,1.)
        ok=(u>=0)&(v>=0)&(u+v<=1)&(abs(det)>1.e-15)
        z=a[:,:,2]+u*ab[:,:,2]+v*ac[:,:,2]
        hit=ok&(depth[:,None]<=z)
        nearest=np.where(hit,z,-np.inf).argmax(1)
        for row in np.nonzero(hit.any(1))[0]:
            j=q[row]
            k=row,nearest[row]
            indices=self.indices[l[k]]
            bary=np.array([1.-u[k]-v[k],u[k],v[k]])
            location=bary@self.tri[l[k]]
            close=indices[bary.argmax()]
            weight=np.zeros_like(self.f.area)
            weight[self.f.idx[0][close],self.f.idx[1][close]]=1.
            self.f.add(self.lot,self.mass[j],weight)
            self.f.grains.append((self.lot,self.mass[j],indices,bary))
            self.land(host,j,self.f.key,host.world(self.f.key,location))
    def land(self,host,j,key,point):
        self.live[j]=False
        m=self.mass[j]
        v=np.linalg.norm(self.vel[j])
        host.collect(Contact((self.lot,key),tuple(point),m*v/.0005,0.,0.,m*v,m*v*v*.5,moved_kg=m))
    def step(self,host,dt):
        self.age+=dt
        q=np.flatnonzero(self.live)
        self.pos[q]+=self.vel[q]*dt
        self.pos[q,2]-=.5*9.81*dt*dt
        self.vel[q,2]-=9.81*dt
        local=(self.pos[q]-host.get(self.f.key))@host.R(self.f.key)
        near=local[:,2]-self.radius[q]<=self.top
        ids=q[near]
        self.impact(host,ids,local[near],local[near,2]-self.radius[ids])
        q=np.flatnonzero(self.live)
        dish=(self.pos[q]-host.get('dish'))@host.R('dish')
        on_plate=(abs(dish[:,0])<.132)&(abs(dish[:,1])<.097)
        tray=(dish[:,2]-self.radius[q]<=.006)&on_plate
        bench=(self.pos[q,2]-self.radius[q]<=.910)&~on_plate
        for k in np.flatnonzero(tray|bench):
            j=q[k]
            host.kitchen.residue[self.lot]+=self.mass[j]
            self.land(host,j,'dish' if tray[k] else 'prep',self.pos[j])
        return bool(self.live.any())
    def mesh(self,p):
        # A mass-scaled irregular crystal for each airborne particle. No hidden body poses.
        q=np.flatnonzero(self.live)
        center=self.pos[q] if self.free else p['p']+self.offset[q]
        local=self.shape[q].copy()
        if self.free:
            # A finite angular impulse at release spins shards about gravity.
            # The impulse is proportional to each measured transverse velocity.
            angle=self.age*np.clip(self.vel[q,0]*116.-self.vel[q,1]*45.,-40.,40.)
            x,y=local[:,:,0].copy(),local[:,:,1].copy()
            cs,sn=np.cos(angle[:,None]),np.sin(angle[:,None])
            local[:,:,0]=x*cs-y*sn
            local[:,:,1]=x*sn+y*cs
        xyz=center[:,None,:]+local
        c=np.clip(self.base[q]+self.trans[q,:,None]*np.array([.566,.477,.419]),.001,1.)
        return Mesh(xyz.reshape(-1,3),shard_faces(len(q),self.face),c.reshape(-1,3),self.rough[q].ravel())

def publish(stage,host):
    from pxr import UsdGeom,UsdShade
    from .stage import write_geometry
    path='/Salmon/airborne'
    dst=UsdGeom.Mesh.Get(stage,path)
    if host.parcel is None:
        if dst and dst.GetVisibilityAttr().Get()!='invisible':dst.MakeInvisible()
        return
    if not dst:
        dst=UsdGeom.Mesh.Define(stage,path)
        m=UsdShade.Material.Get(stage,'/Salmon/Looks/Nonmetal')
        UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(m)
    dst.MakeVisible()
    write_geometry(dst,host.parcel['cloud'].mesh(host.parcel),21.)
