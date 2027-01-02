import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Vessel:
    key:str
    name:str
    jet:int
    rest:str
    xy:tuple
    pad:tuple
    radius:float
    thickness:float
    floor:float
    height:float
    tare:float
    cp:float
    ml:float
    temp:float
    target:float
    watts:float
    com:tuple
    inertia:tuple
    @property
    def r(self): return self.radius-self.thickness
    @property
    def path(self): return '/World/'+self.name
    @property
    def knob(self): return '/World/Jet'+str(self.jet)
    @property
    def crown(self): return '/World/Crown'+str(self.jet)
    @property
    def mat(self): return '/World/'+self.rest
    @property
    def mass(self): return self.tare+self.ml*.001
    @property
    def area(self): return np.pi*self.r*self.r

V=(Vessel('heavy','Casserole',1,'Rust80',(.640,-1.394),(1.052,-1.322),
          .106,.005,.007,.108,1.123,403.,260.,24.,80.,2250.,(0,.003,.039),(.0065,.0075,.0106)),
   Vessel('light','Saute',0,'Jade52',(.085,-1.392),(-.405,-1.322),
          .122,.0022,.004,.058,.935,458.,160.,42.,52.,2460.,(-.026,.004,.019),(.0047,.011,.0148)))
SUB=3
DT=1/(20*SUB)
BLOCK=2400//SUB
ZPAD=.946
PATHS=[v.path for v in V]+[v.knob for v in V]
SEED=6026
