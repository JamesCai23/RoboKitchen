"""Evaluate independent instanced solids from the current parcel state."""
import ctypes as ct
import numpy as np
from grid import lib
from plan import CUPS
from containment import confine_egg, shell_ratio, raw_dimensions

lib.form.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*8
lib.form.restype=None

def assemble(scene,name,ix,m,p):
    f=scene.f
    if not hasattr(m,'solid'):
        x=np.zeros((len(ix),26))
        x[:,3]=np.cos(f.theta[ix]);x[:,4]=np.sin(f.theta[ix])
        m.solid=x
        m.optics=tuple(None if a is None else np.ascontiguousarray(a,dtype=np.float64) for a in m.texture)
    x=m.solid
    support=f.support[ix]
    soft=f.soft[ix]
    if name=='yolk':
        x[:,:3]=[f.yolk_radii(i) for i in ix]
        x[:,5]=-(f.dent[ix]+.002*f.skin_broken[ix])
    else:
        x[:,:3]=raw_dimensions(f,name,ix)
    x[:,21]=1.
    if name.startswith('tomato'):
        x[:,2]*=1-.53*soft;x[:,:2]*=1+.04*soft[:,None]
        x[:,5]=soft;x[:,21]=1-soft;x[:,22]=soft
    elif name=='white' or name.startswith('juice'):
        supported=((support>=0)&(support<=2))|(support==5)
        if name=='white':
            x[supported,:3]*=[.66,.68,.51]
            x[:,21]=1-f.phase[ix];x[:,22]=f.phase[ix]
        else:
            x[supported,:3]*=[.62,.63,.49]
            x[:,21]=1-.34*soft
    elif name.startswith(('onion','garlic','stalk')):
        if name.startswith('onion'):x[:,:3]*=1-.21*soft[:,None]
        x[:,21]=1-.96*soft;x[:,22]=soft
    x[:,6:9]=f.p[ix]
    if name=='yolk':x[:,8]-=.7*f.thick[ix]
    x[:,12:21]=(1.,0.,0.,0.,1.,0.,0.,0.,1.)
    caught=f.caught[ix]
    if caught.any():x[caught,12:21]=f.last_spoon[1].ravel()
    x[:,23]=f.T[ix];x[:,24:]=0
    bound=f.bound[ix]
    egg=name in ('white','yolk')
    cup=None
    if not egg and bound.any():
        # Each non-leaf lot has exactly one source cup.
        cup=f.vessel[ix[0]]
        if not (f.vessel[ix]==cup).all():raise ValueError(name)
        x[bound,9:12]=f.off[ix[bound]]
        x[bound,12:21]=f.packing.rot[cup].ravel()
        _,_,r,h,_=CUPS[cup]
        x[bound,24:]=r,-h if cup.startswith('Can') else h
    stride=p.shape[1]*p.shape[2]
    # The two optical weights and the thermal state can change without
    # motion, and conversely. Never reuse a geometry-only cache for heat.
    old=getattr(m,'previous',None)
    color_dirty=old is None or not np.array_equal(old[:,21:23],x[:,21:23])
    temp_dirty=old is None or not np.array_equal(old[:,23],x[:,23])
    # Raw egg confinement additionally depends on its moving shell centre.
    confined=egg and bound.any()
    moving=(old is None or confined or m.was_confined or
            not np.array_equal(x[:,:21],old[:,:21]) or not np.array_equal(x[:,24:],old[:,24:]))
    xyz=np.empty(p.shape,np.float32) if moving else None
    rgb=np.empty((len(ix)*stride,3),np.float32) if color_dirty else None
    temp=np.repeat(x[:,23],stride) if temp_dirty else m.temperature
    if moving or color_dirty:
        gaps=np.empty((len(ix),2))
        lib.form(len(ix),stride,*(None if a is None else a.ctypes.data for a in (x,p,*m.optics,xyz,rgb,gaps)))
        if cup is not None and moving:
            m.gaps=dict(min_radial_m=gaps[:,0].min(),min_bottom_m=gaps[:,1].min())
    if cup is not None:scene.clearance[cup+'/'+name]=m.gaps
    if confined:
        # Apply the asymmetric membrane constraint before rounding to USD.
        idx=ix[bound];mid=f.egg_mid[f.egg[ix[0]]]
        q=p[bound]*x[bound,None,None,:3]
        a,b=q[...,0].copy(),q[...,1].copy()
        c,s=x[bound,3,None,None],x[bound,4,None,None]
        q[...,0]=c*a-s*b;q[...,1]=s*a+c*b
        if name=='yolk':q[...,2]+=x[bound,5,None,None]*m.optics[0][bound]
        q+=f.p[idx,None,None,:]
        if name=='yolk':q[...,2]-=f.thick[idx,None,None]*.7
        q=confine_egg(q,mid);xyz[bound]=q
        scene.clearance[name+str(f.egg[ix[0]])]=dict(max_shell_ratio=shell_ratio(q-mid).max())
    m.was_confined=confined
    m.previous=x.copy()
    return xyz if moving else m.positions,rgb,temp
