from math import pi
from pathlib import Path
import numpy as np
REFS=Path.cwd().parent/'references'
TOP=.913
PATH={'a':'/World/Steamer0','b':'/World/Steamer1','ia':'/World/InsertA/SteamInsert0','ib':'/World/InsertB/SteamInsert1','la':'/World/Lid0','lb':'/World/Lid1','jug':'/World/Measure/GlassJug'}
HOME={'a':(-.20,-.90,TOP),'b':(.20,-.90,TOP),'ia':(-.445,-1.115,TOP),'ib':(.445,-1.115,TOP),'la':(.23,-1.19,TOP+.013),'lb':(-.23,-1.19,TOP+.013),'jug':(-.49,-.84,TOP)}
MASS={'a':.91,'b':1.13,'ia':.117,'ib':.117,'la':.21,'lb':.23,'jug':.235}
COM={'a':.053,'b':.052,'ia':.035,'ib':.035,'la':.014,'lb':.014,'jug':.055}
R={'a':.087,'b':.108,'jug':.058}
RIM={'a':.127,'b':.121}
FLOOR={'a':.008,'b':.008,'jug':.006}
INSERT={'a':.078,'b':.099}
H=.025
SUB=2
RACK=np.array([.474,-.846,TOP+.001])
SEAT=.035
LIP={'a':.128,'b':.122}
GRIP={'jug':(-.095,0,.077),'la':(0,0,.060),'lb':(0,0,.060),'ia':(0,-.073,.045),'ib':(0,-.094,.045)}

from functools import lru_cache

def bore_radius(k, angles):
    # A 90-degree reflex face occupies 22.4 mm of the wet side of the pane.
    # Ground facets recede into the glass. The outer, engraved face is smooth.
    s=(np.asarray(angles)+pi/2)*R[k]-.002
    pitch=.0016
    tooth=.0008-abs(np.mod(s,pitch)-.0008)
    return R[k]+np.where((s>0)&(s<14*pitch),tooth,0.)

@lru_cache(None)
def bore_section(k):
    c=-pi/2;half=.69
    teeth=c+(.002+np.arange(29)*.0008)/R[k]
    front=np.unique(np.r_[np.linspace(c-half,c+half,65),teeth])
    back=np.linspace(c+half,c+2*pi-half,151)[1:-1]
    angles=np.r_[front,back]
    directions=np.column_stack((np.cos(angles),np.sin(angles)))
    xy=directions*bore_radius(k,angles)[:,None]
    next_xy=np.roll(xy,-1,axis=0)
    area=.5*np.sum(xy[:,0]*next_xy[:,1]-xy[:,1]*next_xy[:,0])
    return front,directions,xy,area

@lru_cache(None)
def sight_mark(k):
    """Wall contact height at the engraved nominal fill in the static bore."""
    nominal=(300. if k=='a' else 425.)*1e-6
    _,direction,edge,area=bore_section(k)
    radius=R[k]
    inset=np.r_[0.,.00023,.00065,.0014,.0026,.0045,.0075,.014,np.linspace(.021,radius,17)]
    rings=edge[None,:,:]*(1-inset[:,None,None]/radius)
    rings[0]+=.000015*direction
    heights=np.exp(-inset/.0027)
    # Integrate the same piecewise-linear capillary profile over each
    # triangle. The central collapsed ring has zero outer triangle area.
    integral=0.
    for j,(outer,inner) in enumerate(zip(rings,rings[1:])):
        out1=np.roll(outer,-1,axis=0);in1=np.roll(inner,-1,axis=0)
        for u,v,weight in [(out1-outer,in1-outer,(2*heights[j]+heights[j+1])/3),
                           (in1-outer,inner-outer,(heights[j]+2*heights[j+1])/3)]:
            integral+=weight*.5*np.sum(u[:,0]*v[:,1]-u[:,1]*v[:,0])
    boundary=rings[0];next_boundary=np.roll(boundary,-1,axis=0)
    optical_area=.5*np.sum(boundary[:,0]*next_boundary[:,1]-boundary[:,1]*next_boundary[:,0])
    return FLOOR[k]-.000015+nominal/optical_area+.0017*(1-integral/optical_area)
