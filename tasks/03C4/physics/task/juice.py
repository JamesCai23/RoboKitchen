"""Finite external jaw closure and gravity transport from the pressed wedge."""
import numpy as np
from .physics import Contact
from .anatomy import Mesh
from .objects import loft

def deformation(m,x,released=0.):
    if x<=1.e-8 and released<=1.e-11:return m
    # A thin rind expands axially as the wet internal segments buckle. Once
    # fluid has left, recovery of that volume is impossible. The signed volume
    # is affine in y scale, so the final correction closes the liquid ledger.
    p=m.xyz.copy()
    s=np.maximum(0,1-(p[:,0]/.037)**2)
    target=abs(m.volume)-released/1030.
    if target<=0:raise ValueError('negative lemon volume')
    strain=x/.032
    plastic=released/(1030.*abs(m.volume))
    p[:,1]*=1-s*(strain+.42*plastic)
    p[:,2]*=1+s*(.48*strain-.38*plastic)
    p[:,0]*=1+.064*strain*s
    q=Mesh(p,m.face,m.rgb,m.rough)
    p[:,1]*=target/abs(q.volume)
    return q

class Juice:
    def __init__(self):
        self.drops=[]
        self.max_depth=np.zeros(4)
        self.work=np.zeros(4)
        self.released=np.zeros(4)
        self.contact=None
        self.rng=np.random.default_rng(943)
        self.active=None
        self.last_depth=np.zeros(4)
        self.last_release=np.zeros(4)
        self.pieces=[None]*4
        self.removed=np.zeros(4)
        self.plastic_source=[None]*4
    def step(self,h,dt):
        self.contact=None
        if h.hold is not None:
            i,load=h.hold
            if not 0<=load<=18:raise ValueError('jaw limit')
            x,v=h.plunger[i]
            start=x
            n=int(np.ceil(dt/.0007))
            step=dt/n
            for j in range(n):
                v+=step*(load-910*x-5.1*v)/.016
                x+=v*step
                if x<=0:x=v=0.
                if x>.011:x=.011;v=0.
            h.plunger[i]=[x,v]
            dx=max(0.,x-self.max_depth[i])
            self.max_depth[i]=max(x,self.max_depth[i])
            self.work[i]+=load*(x-start)
            key=f'lemon_{i+1:02}'
            origin=h.world(key,[0,0,.00005])
            lobe=[h.world(key,[0,s*(.019-x/2),.008]).tolist() for s in (-1,1)]
            self.contact=dict(key=key,points_m=lobe,direction=h.R(key)[:,1].tolist(),limit_N=18.,applied_N=load,
                              work_J=self.work[i],closure_m=x,velocity_m_s=v)
            if dx>0 and load>3:
                work=(load-3)*dx
                kg=min(h.kitchen.lemon_water[i],.051*work)
                h.kitchen.lemon_water[i]-=kg
                self.released[i]+=kg
                h.collect(Contact((key,'jaw'),tuple(origin),load,0.,dx,load*dt,work,moved_kg=kg))
                # Fluid inertia and gravity determine the impact time. No target gating.
                self.removed[i]+=kg
                if self.removed[i]>1.e-7:
                    n=max(1,int(np.ceil(self.removed[i]/.000115)))
                    weights=self.rng.uniform(.65,1.25,n)
                    weights*=self.removed[i]/weights.sum()
                    self.removed[i]=0.
                    for mass in weights:
                        p=h.world(key,[self.rng.uniform(-.023,.023),self.rng.uniform(-.003,.003),0.])
                        speed=self.rng.normal([0.,0.,-.107],[.028,.024,.023])
                        self.drops.append((i,mass,p,speed))
        pending=[]
        for i,mass,p,v in self.drops:
            p+=v*dt
            p[2]-=.5*9.81*dt**2
            v[2]-=9.81*dt
            f=h.kitchen.fish[i]
            local=h.local(f.key,p)
            dist=np.linalg.norm(f.top[:,:,:2]-local[:2],axis=2)
            q=np.unravel_index(dist.argmin(),dist.shape)
            surface=f.top[q][2]*(1-.032*f.set[q[0],q[1],-1])
            if dist[q]<.008 and local[2]<=surface and local[2]>0.:
                w=np.exp(-.5*(dist/.006)**2)*(dist<.015)
                f.add('juice',mass,w)
                key=f.key
            elif p[2]<=h.get(f'plate_{i+1:02}')[2]+.007:
                key=f'plate_{i+1:02}'
                h.kitchen.residue['juice']+=mass
            else:
                pending.append((i,mass,p,v))
                continue
            speed=np.linalg.norm(v)
            h.collect(Contact(('juice',key),tuple(p),mass*speed/dt,0.,0.,mass*speed,.5*mass*speed**2,moved_kg=mass))
        self.drops=pending
    def report(self):
        return dict(jaw=self.contact,expressed_kg=self.released.tolist(),max_depth_m=self.max_depth.tolist(),
                    lip_kg=self.removed.tolist(),work_J=self.work.tolist(),
                    drops=[dict(wedge=i,kg=m,p=p.tolist(),v=v.tolist()) for i,m,p,v in self.drops])
    def mesh(self):
        if not self.drops:return None
        from .anatomy import join
        t=np.linspace(-1.57,1.57,7)[:,None]
        a=np.linspace(0,2*np.pi,11)
        basis=np.stack([np.cos(t)*np.cos(a),np.cos(t)*np.sin(a),np.sin(t)*(1+.09*np.cos(t))+0*a],2)
        parts=[]
        for i,mass,p,v in self.drops:
            radius=(3*mass/(4*np.pi*1030))**(1/3)
            e=1+.55*min(np.linalg.norm(v),1)
            parts.append(loft(p+basis*[radius/e**.5,radius/e**.5,radius*e],[.939,.684,.214],.063,True))
        return join(parts)
    def publish(self,stage,h):
        from pxr import UsdGeom,UsdShade
        from .stage import write_geometry,array,normals
        from .objects import lemon
        for i,(x,v) in enumerate(h.plunger):
            if x==self.last_depth[i] and self.released[i]==self.last_release[i]:continue
            key=f'lemon_{i+1:02}'
            # The initial rind is fixed. Every squeeze is recomputed at its
            # measured displacement and current expressed mass, using that
            # same undeformed reference wedge.
            if self.plastic_source[i] is None:
                self.plastic_source[i]=lemon(i,h.start[key][2])
            mesh=deformation(self.plastic_source[i],x,self.released[i])
            self.last_release[i]=self.released[i]
            self.pieces[i]=mesh
            dst=UsdGeom.Mesh.Get(stage,'/Salmon/'+key+'/pulp_peel')
            # Squeeze changes the vertex positions, volume and normals only.
            # Preserve the existing constant thermometry primvar interpolation.
            if len(mesh.xyz)!=len(dst.GetPointsAttr().Get()):raise ArithmeticError('wedge topology')
            dst.GetPointsAttr().Set(array(mesh.xyz))
            dst.GetNormalsAttr().Set(array(normals(mesh)))
            dst.GetExtentAttr().Set(array([mesh.xyz.min(0),mesh.xyz.max(0)]))
            self.last_depth[i]=x
        path='/Salmon/pressed_juice'
        dst=UsdGeom.Mesh.Get(stage,path)
        if not self.drops:
            if dst and dst.GetVisibilityAttr().Get()!='invisible':dst.MakeInvisible()
            return
        if not dst:
            dst=UsdGeom.Mesh.Define(stage,path)
            mat=UsdShade.Material.Get(stage,'/Salmon/Looks/Nonmetal')
            UsdShade.MaterialBindingAPI.Apply(dst.GetPrim()).Bind(mat)
        dst.MakeVisible()
        write_geometry(dst,self.mesh(),21.)
