"""Subcycle the same pre-coating equations against the current PhysX contacts."""
import ctypes as ct
import numpy as np
from .finish import _lib
from .material import OIL,BOWL,PAN

FIELDS=('m area skin core shellwater corewater free starch oil soak wicked blotted wet '
        'migrated core_vapor surface_vapor peak_core flash cook brown fry1 fry2 '
        'crossings prev drip buoyancy').split()
SCALARS=('oilpot Toil oilset Twater bathwater leached towelwater runoff evaporated '
         'oil_level bath_level power_oil steam oil_steam').split()
_advance=_lib.hold_step
_advance.argtypes=[np.ctypeslib.ndpointer('d',shape=shape,flags='C_CONTIGUOUS')
                   for shape in ((32,16),(14,))]+[ct.c_double]*3
_advance.restype=None

class Hold:
    def __init__(self,m,w,base,fold):
        pos=w.pose[:,:3]
        near=lambda p,r:np.linalg.norm(pos[:,:2]-p[:2],axis=1)<r
        self.direct=len(m.m)!=16 or m.coat.any() or (m.syrup>0 and near(PAN,.101).any())
        self.m=m
        if self.direct:
            self.args=pos,w.vel[:,:3],w.low,w.high,.05,base,fold
            return
        self.pos=pos
        self.drag=-m.m[:,None]*np.clip(5.*w.vel[:,:3],-1.8,1.8)
        self.dry=m.wicked==0.
        self.nodes=np.array([getattr(m,f) for f in FIELDS]+[w.low,w.high,
            near(OIL,.082),near(BOWL,.114),.85*np.minimum(1.,base/(m.m*9.81)),7*np.minimum(1.,fold/.14)],'d')
        self.bath=np.array([getattr(m,f) for f in SCALARS],'d')
        # Endpoint predicates see the current arrays after each call. Keep
        # integer entry counters and Boolean masks typed as in Material.step.
        for key,row in zip(FIELDS,self.nodes):
            if key not in ('m','area','crossings','prev'):setattr(m,key,row)
        m.syrup_touch.fill(False)

    def step(self):
        m=self.m
        if self.direct:
            m.step(*self.args)
            return
        _advance(self.nodes,self.bath,.05,OIL[2],BOWL[2])
        (m.oilpot,m.Toil,m.oilset,m.Twater,m.bathwater,m.leached,m.towelwater,m.runoff,m.evaporated,
         m.oil_level,m.bath_level,m.power_oil,m.steam,m.oil_steam)=self.bath
        m.crossings[:]=self.nodes[22]
        m.prev[:]=self.nodes[23]
        m.pan_step(.05)

    def finish(self):
        if self.direct:return
        m=self.m
        new=self.dry&(m.wicked>0.)
        m.print_xy[new]=self.pos[new,:2]
        m.drag=m.wet[:,None]*self.drag
