"""Damped transverse bending modes. The 14 material rods of a tuft share
translation, not transverse strain. SI, in the tuft frame."""
import numpy as np
from lens import names, rotation, ROOT

def ids():
    with np.load(ROOT/'filaments.npz') as src:
        return {int(k[1:]):(src[k]%14).astype('i') for k in src.files if k.startswith('i')}

class Stems:
    def __init__(self):
        self.i=np.array([j for j,n in enumerate(names) if n.startswith('E')])
        self.x=np.zeros((len(names),14,2))
        self.v=np.zeros_like(self.x)
        self.force=np.zeros_like(self.x)
        self.omega=np.array([96. if names[j][1]=='0' else 68. for j in self.i])[:,None]
        self.omega=self.omega*(1+.13*np.sin(2.31*np.arange(14)+self.i[:,None]))
        # Estimate modal compliance from each real cut span and basal
        # radius. Soft stems bend about their own oblique weak axes.
        from lens import MODEL
        tags=ids()
        self.flex=np.ones_like(self.omega)
        self.twist=np.zeros_like(self.omega)
        self.span=np.zeros_like(self.omega)
        with np.load(ROOT/'surface.npz') as mesh:
            for m,(n,kind,gate) in enumerate(MODEL['info']):
                if gate or kind!='pin':continue
                row=list(self.i).index(names.index(n))
                verts=mesh[str(m)][:,:3].astype(float)
                for k in range(14):
                    stem=verts[tags[m]==k]
                    end=stem[abs(stem[:,0])<1e-6,1:]
                    length=np.ptp(stem[:,0])
                    radius=.25*np.ptp(end,axis=0).sum()
                    scale=length/(.054 if n[1]=='0' else .071)
                    self.span[row,k]=length
                    self.flex[row,k]=np.clip(.62*radius/.00117/scale**2,.39,.93)
                    y,z=end.mean(0)
                    self.twist[row,k]=.76*np.sin(265*y-186*z+1.2)
        self.energy=0.
    def advance(self,w,before,dt):
        if 'half' not in w.broken or 'trim' not in w.broken:return
        i=self.i
        # In a freely falling bundle this distributed transverse load is zero.
        # At a grip or support the changing base acceleration bends the free span.
        a=(w.v[i,:3]-before[i,:3])/dt
        a[:,2]+=9.81
        r=np.stack([rotation(*p) for p in w.q[i,3:]])
        f=-np.einsum('bi,bij->bj',a,r)[:,None,1:]
        # Opposing web tractions enter at the torn end, not as a force
        # on the entire bundle. Match stiffer and softer neighbouring stems.
        shear=-(w.tissue.D.T@w.tissue.impulse)/dt if not w.tissue.done or w.label.startswith('enoki') else np.zeros((8,3))
        f[::2,0,:]+=.55*shear[:,1:]/w.inertia_mass[i[::2],None]
        s=w.soft[i,None]
        omega=self.omega*(1-.27*s)*(1.+s*s*(self.flex-1.))
        # Off-diagonal compliance converts measured transverse droop to
        # a lateral bend. It vanishes in free fall, as does tip weight.
        drive=f+s[...,None]**2*self.twist[...,None]*f[...,::-1]
        threshold=.000030+.000093*s[...,None]**2
        k=omega[...,None]**2
        x=self.x[i];v=self.v[i]
        h=dt/12
        for j in range(12):
            # Backward Euler for a damped first bending mode, with strain
            # hardening at large deflections to resist kinking.
            stiffness=k*(1.+np.sum(x*x,axis=2,keepdims=True)/threshold)
            v=(v+h*(drive-stiffness*x))/(1.+1.10*h*omega[...,None]+h*h*stiffness)
            x+=h*v
        self.x[i]=x
        self.v[i]=v
        m=w.inertia_mass[i,None,None]*.24/14
        self.force[i]=m*f
        self.energy=float(np.sum(.5*m*(v*v+k*x*x)))
    def info(self):
        return dict(stems=[names[i] for i in self.i],tip_m=self.x[self.i].tolist(),
                    tip_velocity_m_s=self.v[self.i].tolist(),load_N=self.force[self.i].tolist(),
                    span_m=self.span.tolist(),mode_energy_J=self.energy)
