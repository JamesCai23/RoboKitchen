"""Material coordinates, measured portion volumes, physical stations and controller schedule. SI."""
from dataclasses import dataclass
from math import pi
import numpy as np

DT = .05
BOARD = np.array([.90, -2.86, .947])
HOB = np.array([1.251, .241, .9705])
PLATE = np.array([1.46, -2.845, .919])
BOWL = np.array([.51, -2.87, .925])
OVEN = np.array([.24, -2.86, .937])  # microwave glass turntable
DRAIN = np.array([.51, -2.87, 1.002])
X = np.array([1., 0, 0])
Z = np.array([0., 0, 1])
PORK = np.arange(8)
GREEN = np.arange(8,16)
ORANGE = np.arange(16,32)
VEG = np.r_[GREEN,ORANGE]
ROOT = np.arange(32,36)
KNIFE, PEEL, TONG, DISH, FILM, SPOON, STICKS, SIEVE = range(36,44)
DOSES = ('steaming_water','oil','sake','mirin','sugar','soy_sauce','salt','black_pepper')
GRAMS = np.array([15.,4.55,14.8,17.1,3.,17.4,1.,.25])
STALKS = np.array([.191,.197,.202,.194])
RADII = np.array([.0064,.0068,.0067,.00655])
SHEET_W = np.array([.063,.065,.066,.064,.068,.062,.064,.067])
SHEET_L = np.array([.129,.133,.125,.136,.132,.127,.130,.135])
THICK = np.array([.0022,.0021,.0024,.0022,.0021,.0024,.0023,.0021])
AMBIENT = 22.
# Irregular xylem/phloem cells share the same geometric map on both sides of each cut.
def root_map(u,v,x):
    r = .016 * (1-.018*x+.004*np.cos(4.3*x))
    return np.array([u*np.sqrt(1-.13*v**6)*r, v*np.sqrt(1-.13*u**6)*r])

def carrot_centers():
    return np.array([root_map((j%4-1.5)/2,(j//4-1.5)/2,0.) for j in range(16)])

def portions():
    names = [f'pork_{j}' for j in PORK]+[f'asparagus_{j//2}_{j%2}' for j in range(8)]
    names += [f'carrot_{j}' for j in range(16)]+[f'root_trim_{j}' for j in range(4)]
    names += ['knife','peeler','tongs','bowl','film','spoon','chopsticks','strainer']
    pos=np.zeros((len(names),3)); m=np.zeros(len(names)); height=np.zeros(len(names))
    for j in PORK:
        pos[j]=BOARD+[(-.159+.106*(j%4)),(-.178+.144*(j//4)), .012]
        m[j]=SHEET_W[j]*SHEET_L[j]*THICK[j]*1045*.91
        height[j]=.0119
    for j,(length,r) in enumerate(zip(STALKS,RADII)):
        base=BOARD+[-.107,.122+.017*j,r]
        for half in range(2):
            i=8+2*j+half
            pos[i]=base+X*((half-.5)*(length-.006)/2)
            height[i]=r
            m[i]=pi*r*r*((length-.006)/2)*990*(1. if half==0 else .86)
        pos[32+j]=base-X*(length/2)
        height[32+j]=r
        m[32+j]=pi*r*r*.006*990
    center=BOARD+[.138,.147,.0164]
    yz=carrot_centers()
    pos[ORANGE]=center
    pos[ORANGE,1:]+=yz
    height[ORANGE]=.0164+yz[:,1]
    # Integrate area of each root cell before normalizing the sole gram allocation.
    areas=[]
    for j in range(16):
        a,b=j%4/2-1,j//4/2-1
        area=0.
        for u in np.linspace(a,a+.5,9)[:-1]:
            for v in np.linspace(b,b+.5,9)[:-1]:
                dy=root_map(u+.0625,v,0)-root_map(u,v,0)
                dz=root_map(u,v+.0625,0)-root_map(u,v,0)
                area+=abs(dy[0]*dz[1]-dy[1]*dz[0])
        areas.append(area)
    m[ORANGE]=.09*np.array(areas)/sum(areas)
    pos[36:]=[BOARD+[.0,.25,.10],BOARD+[-.13,.25,.08],BOARD+[.22,-.19,.11],
              BOWL,BOWL+[0,.15,.06],BOARD+[.25,.22,.10],PLATE+[0,.15,.09],BOWL+.003*Z]
    # Chopstick effective mass includes the moving portion of the gripper fixture.
    m[36:]=[.115,.042,.085,.19,.0015,.022,.083,.203]
    return names,pos,m,height

def bundle(j):
    return np.array([8+(13-j if j>=6 else j),16+2*j,17+2*j])

def core_offsets(j):
    return np.array([[.0016*np.cos(3*j),-.00582,.00032*np.sin(j)],
                     [.0028*np.sin(4*j),.00596,-.00448],
                     [.0024*np.cos(5*j),.00596,.00448]])

def pan_slot(j):
    return HOB+[.052*(2*(j%2)-1),.037*(j//2-1.5),.0145]

def plate_slot(j):
    return PLATE+[.054*(2*(j%2)-1)+.002*np.sin(j),.038*(j//2-1.5)+.001*np.cos(3*j),.0145]

def bowl_slot(i):
    k,b=np.argwhere(IDS==i)[0]
    return np.array([0,.017*(k-3.5),[.012,.0245,.0336][b]])

def stock(k):
    # Level quartz supports adjacent to each receiving vessel.
    if k==0:return np.array([.51,-3.033,.915])
    if k in (1,2,3,5):
        return np.array([.951+.057*(k in (2,5)),.262-.061*(k in (3,5)),.915])
    return BOARD+[.275+.053*(k%2),-.148+.064*(k//2),-.032]

IDS=np.stack([bundle(j) for j in PORK])
OFF=np.stack([core_offsets(j) for j in PORK])
R=.01335
# Winding angle is trailing-edge advance divided by mean curvature radius.
LIMIT=SHEET_L/R
BASKET=np.stack([bowl_slot(i) for i in VEG])
PHASE=np.arange(12)*pi/6
def grip_station(k):
    return np.array([0,.017*(k-3.5),.020])


@dataclass(frozen=True)
class Action:
    name:str
    seconds:float
    index:int=0



def clock(a,verify):
    # Every mode advances the original 20 Hz controls and material interval.
    # Verification only restricts the set of captured exposures.
    ticks=round(a.seconds/DT)
    return ticks,1.
