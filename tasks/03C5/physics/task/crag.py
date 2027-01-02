"""Coordinates of the chips and individual grains in each aggregate.
Only the random material coefficients are persistent, never an exposure."""
import ctypes as ct
import numpy as np
from kernels import c

D=ct.c_void_p
c.coating_state.argtypes=[ct.c_int]*3+[D]*7
c.coating_state.restype=None

class CoatPattern:
    def __init__(self,g,n,ids):
        count=g.integers(6,14,n)+5
        parent=np.repeat(np.arange(n),count)
        m=len(parent)
        a=g.uniform(-np.pi,np.pi,m)
        rho=g.uniform(.12,1.,m)**.65
        dz=1-.74*rho**2+g.uniform(-.36,.14,m)
        d=g.lognormal(np.log(.00235),.63,m).clip(.00075,.00535)
        ratio=g.uniform(.62,1.31,(m,3))
        toast=1.07+g.uniform(-.59,.57,m)+.35*dz
        value=g.uniform(.68,1.22,(m,1))
        direction=np.stack((rho*np.cos(a),rho*np.sin(a),dz),1)
        direction[:,2]-=g.uniform(0.,1.29,m)
        direction/=np.maximum(1.e-9,np.sqrt((direction*direction).sum(-1))[:,None])
        offset=g.uniform(.71,1.02,(m,1))
        scale=g.uniform(.70,1.04,(m,1))
        slot=np.arange(m)-np.cumsum(count)[parent]+5
        self.grist=np.column_stack((parent,direction,offset,d,ratio,scale,slot,toast,value))
        lump=np.repeat(np.arange(m),g.integers(1,5,m))
        l=len(lump)
        angle=g.uniform(-np.pi,np.pi,l)
        up=g.uniform(-.55,1.,l);r=np.sqrt(1-up*up)
        self.fines=np.column_stack((lump,r*np.cos(angle),r*np.sin(angle),up,
                                    g.uniform(.15,.41,(l,3)),g.uniform(.59,1.43,(l,1))))
        index=np.repeat(np.arange(n),18)
        s=len(index)
        ray=g.normal(size=(s,3));ray[:,2]+=.62
        ray/=np.sqrt((ray*ray).sum(-1))[:,None]
        self.rind=np.column_stack((index,ray,g.uniform(.72,1.01,(s,1)),
                                   g.uniform(.00034,.00123,(s,1))*g.uniform(.71,1.27,(s,3)),
                                   g.uniform(.51,1.53,(s,1))))
        self.params=(('grist',ids[parent],10,7,a),('fines',ids[parent[lump]],6,5,angle),
                     ('fines',ids[index],6,5,g.uniform(-np.pi,np.pi,s)))
        assert self.grist.shape==(m,13) and self.fines.shape==(l,8) and self.rind.shape==(s,9)

    def update(self,surface,p,rad,raw,tint,packing,size,broken,gold,cut):
        state=np.column_stack((p,rad,raw,tint,packing*size**.29,broken,gold,cut))
        source=(state,self.grist,self.fines,self.rind)
        assert state.shape==(len(p),16) and all(x.dtype==np.float64 and x.flags.c_contiguous for x in source)
        counts=tuple(map(len,source[1:]))
        packets=[np.empty((3,n,3)) for n in counts]
        c.coating_state(*counts,*(v.ctypes.data for v in (*source,*packets)))
        for (k,t,n,m,yaw),packet in zip(self.params,packets):
            surface.grains(k,*packet,t,n,m,yaw=yaw)
