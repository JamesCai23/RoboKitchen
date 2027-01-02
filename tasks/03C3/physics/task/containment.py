"""Contact envelopes in the local frame of each container, in metres."""
import numpy as np
from garnish import leaf_shape
from plan import CUPS


def parcel_surface(f, name, ix):
    # Shared by the reserve contact solver and the live meshes.
    n=56 if name=='yolk' else 52 if name.startswith('tomato') else 16
    a=np.arange(n)*2*np.pi/n
    z=np.linspace(-1.566,1.566,27 if name=='yolk' else 15 if n>=32 else 9)
    ring=np.cos(z)[:,None]
    p=np.stack(np.broadcast_arrays(ring*np.cos(a),ring*np.sin(a),np.sin(z)[:,None]),-1)
    p=np.broadcast_to(p,(len(ix),*p.shape)).copy()
    phase=f.theta[ix,None,None]
    irreg=1+.105*np.sin(3*a+phase)*np.cos(z[:,None])+.047*np.cos(5*a-2*phase+z[:,None]*2)
    if name=='yolk':irreg=1+.17*(irreg-1)
    p[...,:2]*=irreg[...,None]
    if name.startswith('onion') or name in ('garlic','stalk','chilli'):
        p=np.sign(p)*abs(p)**.62
    if name=='yolk':p[...,2]=(p[...,2]+1)*.5
    return p


def raw_dimensions(f,name,ix):
    if name=='white':scale=[.8,.76,.31]
    elif name.startswith('onion'):scale=[.8,.69,.42]
    elif name in ('stalk','chilli'):scale=[1.14,.48,.42]
    elif name.startswith('juice') or name=='oil':scale=[.96,.92,.32]
    else:scale=[.66,.62,.61]
    return np.cbrt(f.mass[ix,None]/1000)*f.shape[ix]*scale


def cavity(name,z):
    # Radius inside the 72-sided mesh at height z. The polygon inradius
    # and a 0.25 mm contact skin keep even the sides between vertices clear.
    _,_,r,h,_=CUPS[name]
    wall=.95 if name.startswith('Can') else .65+.29*np.clip((z-.006)/(h-.006),0,1)
    return r*wall*np.cos(np.pi/72)-.00025


class CupPacking:
    def __init__(self,f):
        self.radius=np.zeros(len(f.mass))
        self.half=np.zeros(len(f.mass))
        self.groups={name:np.flatnonzero(f.vessel==name) for name in CUPS}
        self.rot={name:np.eye(3) for name in CUPS}
        for name in np.unique(f.kind[f.egg<0]):
            ix=np.flatnonzero(f.kind==name)
            if name=='leaf':
                q=leaf_shape(f.theta[ix])[0]
                q[...,:2]*=f.leaf_radius[ix,None,None,None]*[1.07,1.05]
                q[...,2]*=.0046
            else:
                q=parcel_surface(f,name,ix)*raw_dimensions(f,name,ix)[:,None,None,:]
            self.radius[ix]=np.hypot(q[...,0],q[...,1]).max((1,2))
            self.half[ix]=abs(q[...,2]).max((1,2))
        self.rest=np.zeros(len(f.mass))
        for name,ix in self.groups.items():
            rim=CUPS[name][3]
            floor=(.004 if name.startswith('Can') else .006)+.0003+self.half[ix]
            top=rim-self.half[ix]-.0003
            if np.any(top<floor):raise ValueError(f'Vertical room in {name}')
            level=(.13+.55*(.5+.5*np.sin(ix*13.71)))*rim
            self.rest[ix]=np.clip(level,floor,top)
            q=f.off[ix]
            q[:,2]=np.clip(q[:,2],self.rest[ix],top)
            self.constrain(name,ix,q,f.rel_v[ix])
            f.off[ix]=q

    def constrain(self,name,ix,q,lv):
        bottom=q[:,2]-self.half[ix]
        room=cavity(name,bottom)-self.radius[ix]
        if (room<=0).any():raise ValueError(f'Radial room in {name}')
        d=np.hypot(q[:,0],q[:,1])
        hit=d>room
        n=q[hit,:2]/d[hit,None]
        q[hit,:2]=n*room[hit,None]
        lv[hit,:2]-=n*np.maximum((lv[hit,:2]*n).sum(1,keepdims=True),0)


def shell_ratio(q):
    """Scaled radius of the asymmetric shell about the paired body centre."""
    y=q[...,1]/.029
    return np.sqrt(y*y+((q[...,0]/.021)**2+(q[...,2]/.022)**2)/(1-.12*y)**2)


def confine_egg(q,mid):
    # The fluid kernel is compressed by the inner membrane. Preserve the
    # parcel centre, mass and free-flight velocity. Only the kernel outside
    # the inner surface needs to yield. Allow for calcite and facet chords.
    local=q-mid
    y=local[...,1]/.029
    scale=np.minimum(1.,.963/np.maximum(shell_ratio(local),1.e-9))
    local*=scale[...,None]
    local[...,[0,2]]*=((1-.12*y*scale)/(1-.12*y))[...,None]
    return local+mid
