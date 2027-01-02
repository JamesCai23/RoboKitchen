import numpy as np
from .tap import TIP,LEVER
SUB=4
H=1/(20*SUB)
SEED=2047
X,Y,Z=TIP
FLOOR=.697
POT=(-1.109,-1.503)
STAND=(-.926,-1.504)
BR=(-1.295,-1.69)
JUG=(-1.291,-1.502)
SLOTS=[(-1.275,-1.966),(-1.099,-1.966),(-.924,-1.966)]
DECK=.812
ORIG={'Jug':(*JUG,.74105),'Disk':(*STAND,.8251),'Brush':(*BR,.73005),'Funnel':(*STAND,.80705),'Existing':(*SLOTS[1],.84905)}
MASS=dict(Jug=.128,Disk=.037,Brush=.098,Funnel=.144,Existing=.141)
INERTIA=dict(Jug=(.000218,.000218,.000252),Disk=(.000024,.000024,.000047),Brush=(.000043,.000055,.000038),Funnel=(.000144,.000144,.000194),Existing=(.000156,.000156,.00021))
V=list(ORIG)
PATHS={k:'/World/'+k for k in V}
PATHS['TapLever']=LEVER
SEAT=.018
def seeds():
    r=np.random.default_rng(SEED)
    # Capillary aggregation favours the inlet. Grow a connected cake from
    # an irregular nucleus. New fragments attach beside an exposed neighbour.
    pos=[r.uniform(-.001,.001,2)]
    while len(pos)<64:
        candidates=[]
        while len(candidates)<4:
            a=r.uniform(0,np.pi*2)
            xy=pos[r.integers(len(pos))]+r.uniform(.00342,.00386)*np.array([np.cos(a),np.sin(a)])
            if np.min(np.sum((np.array(pos)-xy)**2,axis=1))<.003415**2:continue
            candidates.append(xy)
        pos.append(min(candidates,key=lambda x:x@x+r.uniform(0,.00008)))
    return np.column_stack((pos,np.full(len(pos),.003157)+pad()))

def pad():
    return np.random.default_rng(SEED+4).uniform(.00109,.00134,64)
