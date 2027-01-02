"""All dimensions in SI relative to the Waterfall quartz worktop."""
import numpy as np
from scipy.spatial.transform import Rotation
from dataclasses import dataclass
BASE=np.array([-1.31,0.,.927])
HOME=dict(bowl=(0.,.065),plate=(.322,.068),graincup=(-.227,.181),jug=(-.395,.17),
          nutcup=(.12,.316),pestocup=(.29,.32),onionboard=(-.422,-.309),
          pepperboard=(-.182,-.309),cukeboard=(.062,-.309),fetaboard=(.304,-.309),
          lid=(-.283,-.070),knife=(.441,-.355),fork=(-.412,.343),spoon=(-.333,.343),
          nutcupB=(.202,.316))
RIM=dict(bowl=(.071,.132,.084),plate=(.103,.153,.032),graincup=(.038,.059,.060),
         jug=(.038,.038,.103),nutcup=(.020,.031,.035),pestocup=(.023,.037,.043),
         nutcupB=(.020,.031,.035))
MASS=[.425,.49,.082,.148,.046,.064,.18,.18,.18,.18,.25,.135,.047,.062,.046]
NAMES=list(HOME)
def home(n):
    return np.array([*HOME[n],.008 if n in ('fork','spoon') else .0,0.,0.,0.])
def xyz(n,z=0):return BASE+[*HOME[n],z]
def at(n,x=0,y=0,z=0,rx=0,ry=0,rz=0):
    a,b=HOME[n];return np.array([a+x,b+y,z,*np.deg2rad([rx,ry,rz])])
@dataclass
class Motion:
    name:str
    tool:str
    points:list
    lot:str=""
    capture:tuple=()
    @property
    def duration(self):return self.points[-1][0]
    def at(self,t):
        for (a,p),(b,q) in zip(self.points,self.points[1:]):
            if t<=b+1e-9:
                u=min(1,(t-a)/(b-a));return p+(q-p)*(u*u*(3-2*u))
        return self.points[-1][1]

class LateralPour(Motion):
    def __init__(self,motion,side):
        super().__init__(**vars(motion))
        self.side=side
    def at(self,t):
        p=super().at(t).copy()
        if 2.35<=t<=3.94:
            u=np.clip((t-2.88)/1.06,0.,1.)
            p[1]=HOME["plate"][1]+self.side*.155*(1.-2*u*u*(3.-2*u))
        return p
