"""Sample the live rice bed using invariant kernel and colour coefficients."""
import numpy as np
from .cook import radial
from .shapes import many,stack,bed
from .thermometry import library

def rice_samples(view,o,r,th,dry,phase):
    from .fast import unit
    s=view.s
    n=max(2,int(dry*31.8))
    c=min(1.,1.7*s.heat.coating)
    mix=(1-c)*np.array([.887,.782,.572])+c*np.array([.953,.476,.039])
    key=(n,r,phase,c)
    cache=view.static
    if cache.get('kernels',(None,))[0]!=key:
        # Beech-spoon motion changes phase but not the sample identities.
        # Keep the exact draw order of Surface.solids, including both tints.
        if cache.get('rice_lot',(None,))[0]!=n:
            rng=np.random.default_rng(530)
            cache['rice_lot']=(n,rng.normal(0,.0011,(n,2)),1-rng.random(n)**2.4,
                rng.uniform(.695,1.12,(n,1)),rng.uniform(.74,1.24,n),
                rng.uniform(-np.pi,np.pi,n),rng.uniform(.84,1.16,(n,3)))
        _,jitter,depth,shade,green,bearing,radii=cache['rice_lot']
        xy=radial(n,r-.008,phase)
        xy+=jitter
        xy*=np.minimum(1.,.110/np.linalg.norm(xy,axis=1))[:,None]
        x,y=xy.T
        yaw=bearing+phase
        table=np.ascontiguousarray(np.column_stack((xy,1.10-.21*((x*x+y*y)/.119**2),
            .0012*np.sin(x*97+phase)*np.cos(y*147),depth,np.cos(yaw),np.sin(yaw),radii)))
        name='long_grain_rice_rice'
        if name not in view.ids:
            view.ids[name]=len(view.names)
            view.names.append(name)
        # Avoid regenerating this 3.4 MB colour array when stirring only
        # changes positions. Sampling order depends on n, not phase.
        if cache.get('tint',(None,))[0]!=(n,c):
            tint=shade*mix
            tint[:,1]*=green
            cache['tint']=((n,c),np.repeat(np.clip(tint.astype('f'),0,1),30,axis=0),
                           np.full(n*30,view.ids[name],'H'))
        cache['kernels']=(key,table)
    table=cache['kernels'][1]
    _,colors,ids=cache['tint']
    p=np.empty((n*30,3),'f')
    t=np.empty(n*30,'f')
    origin=np.ascontiguousarray(o,'d')
    library().bed_samples(n,unit().ctypes.data,table.ctypes.data,origin.ctypes.data,
                          th,min(1.,s.heat.hyd/565),p.ctypes.data,t.ctypes.data)
    view.buff['grain'].append((p,many(5,6,n),colors,t,ids))
    a=np.linspace(0,2*np.pi,70)
    R=np.linspace(.0002,r-.009,30)[:,None]
    x,y=R*np.cos(a),R*np.sin(a)
    z=bed(s,'rice',x,y)-.0031
    view.add('grain','rice_interior_rice',o+stack(x,y,np.maximum(0,z)),
             mix*(.62+.12*np.sin(x*946)[:,:,None]*np.cos(y*1306)[:,:,None]),.7)
