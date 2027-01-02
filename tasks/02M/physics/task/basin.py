"""Finite-volume heat exchange on the calibrated stainless basin bottom."""
from collections import deque
from typing import NamedTuple
import math
import numpy as np
from .spec import H, FLOOR, X, Y

STEEL='/World/Suite/steel_bottom'
ORIGIN=np.array([-1.382,-2.0965])
SHAPE=(81,59)
PITCH=np.array([.582/SHAPE[1],.801/SHAPE[0]])
AREA=float(np.prod(PITCH))
CAP=7900.*500.*.0015*AREA
CENTRES=[ORIGIN[k]+PITCH[k]*(np.arange(n)+.5) for k,n in enumerate(SHAPE[::-1])]
PARAMS=dict(origin_xy_m=ORIGIN.tolist(),cell_xy_m=PITCH.tolist(),shape_yx=SHAPE,
    density_kg_m3=7900.,specific_heat_J_kgK=500.,active_sheet_m=.0015,
    diffusivity_m2_s=4.e-6,backing_W_m2K=14.,max_wet_W_m2K=1700.,
    initial_C=22.,drain_xy_m=[-1.110,-1.693],drain_radius_m=.030)
RIM_ANGLES=np.array([.12,1.04,2.86,4.09,5.13])
RIM_DIR=np.column_stack((np.cos(RIM_ANGLES),np.sin(RIM_ANGLES),RIM_ANGLES*0))

def init(L):
    L.basin_C=np.full(SHAPE,22.)
    L.basin_clock=0.
    L.basin_falling=deque()
    L.basin_hits=[]
    L.basin_water_J=L.basin_back_J=0.
    L.basin_wet=False

def rim_flow(L):
    rim=L.pos['Funnel']+(.047*RIM_DIR+[0,0,.0205])@L.rot['Funnel'].T
    head=np.maximum(0,.00045+rim[:,2].min()-rim[:,2])
    flows=head**1.5*np.array([.85,1.1,.96,.89,1.21])
    return rim,flows*(L.overflow/flows.sum())

def air_sections(L):
    # Endpoints and field values for each emitted parcel during its flight.
    result={}
    for p in L.basin_falling:
        if p.rate<=1.e-9:continue
        age=L.basin_clock-p.start
        ends=[]
        for u in (max(0.,age-H),min(age,p.duration)):
            ends.append((p.src[0]+p.horizontal[0]*u,p.src[1]+p.horizontal[1]*u,
                         p.src[2]-(p.speed+4.905*u)*u))
        result.setdefault(p.name,[]).append((*ends,p.temperature,p.rate))
    return result

def stream_temperature(sections,world):
    starts=np.array([r[0] for r in sections])
    delta=np.array([r[1] for r in sections])-starts
    rel=world[:,None,:]-starts
    fraction=np.einsum('ijk,jk->ij',rel,delta)/np.maximum(1.e-20,(delta*delta).sum(1))
    rel-=np.clip(fraction,0.,1.)[:,:,None]*delta
    nearest=np.argmin(np.einsum('ijk,ijk->ij',rel,rel),axis=1)
    return np.array([r[2] for r in sections])[nearest]

def exchange(L,xy,ml,water_C):
    if ml<=0:return
    cell=(np.asarray(xy)-ORIGIN)/PITCH
    if np.any(cell<0) or np.any(cell>=SHAPE[::-1]):return
    centre=cell-.5
    ix,iy=np.floor(centre).astype(int)
    col=slice(max(0,ix-4),min(SHAPE[1],ix+6))
    row=slice(max(0,iy-4),min(SHAPE[0],iy+6))
    x=CENTRES[0][col][None,:];y=CENTRES[1][row][:,None]
    if x.size==0 or y.size==0:return
    sigma=.006+.005*min(1.,ml/(H*75))
    weight=np.exp(-((x-xy[0])**2+(y-xy[1])**2)/(2*sigma**2))
    wet_capacity=4.18*ml*weight/max(weight.sum(),1.e-20)
    common=CAP*wet_capacity/(CAP+wet_capacity)
    # The open strainer transmits water. Its contacting metal occupies
    # about one third of the nominal mouth area.
    metal=np.where((x+1.110)**2+(y+1.693)**2<.030**2,.34,1.)
    h=1700.*(-math.expm1(-ml/(H*24.)))*weight*metal
    patch=L.basin_C[row,col]
    heat=common*(patch-water_C)*(-np.expm1(-h*AREA*H/np.maximum(common,1.e-20)))
    patch-=heat/CAP
    L.basin_water_J+=float(heat.sum())
    L.basin_wet=True

class Parcel(NamedTuple):
    name:str
    branch:int
    start:float
    src:tuple
    horizontal:tuple
    speed:float
    duration:float
    rate:float
    temperature:float

def falling(L,name,src,end_xy,rate,temp,speed,branch=0):
    if rate<=0:return
    height=max(0.,src[2]-FLOOR)
    impact_speed=math.sqrt(speed*speed+19.62*height)
    flight=(impact_speed-speed)/9.81
    vx=(end_xy[0]-src[0])/flight if flight else 0.
    vy=(end_xy[1]-src[1])/flight if flight else 0.
    L.basin_falling.append(Parcel(name,branch,L.basin_clock-H,tuple(src),(vx,vy),speed,flight,rate,temp))

def advance(L,free_tap_ml):
    L.basin_clock+=H
    L.basin_hits=[]
    if free_tap_ml>0:exchange(L,(X,Y),free_tap_ml,15.)
    if L.outlet>0:
        src=L.pos['Funnel']-.05*L.rot['Funnel'][:,2]
        falling(L,'outlet',src,src[:2],L.outlet,L.T['Outlet'],1.)
    if L.spill>0:
        src=L.pour_point;velocity=L.pour_velocity
        down=-velocity[2]
        flight=(math.sqrt(down*down+19.62*max(0.,src[2]-FLOOR))-down)/9.81
        falling(L,'pour',src,src[:2]+velocity[:2]*flight,L.spill,L.T['Pour'],down)
    if L.overflow>0:
        rim,rates=rim_flow(L)
        for branch,(src,rate,direction) in enumerate(zip(rim,rates,RIM_DIR)):
            drop=max(.003,src[2]-FLOOR)
            t=(math.sqrt(.35**2+19.62*drop)-.35)/9.81
            end=src[:2]+direction[:2]*(.003*(-math.expm1(-drop/.001))+.053*t)
            falling(L,'overflow',src,end,rate,L.T['Overflow'],.35,branch)
    start=L.basin_clock-H
    for _ in range(len(L.basin_falling)):
        parcel=L.basin_falling.popleft()
        first=parcel.start+parcel.duration
        last=first+H
        a=max(first,start);b=min(last,L.basin_clock)
        if b>a+1.e-12:
            xy=(parcel.src[0]+parcel.horizontal[0]*parcel.duration,
                parcel.src[1]+parcel.horizontal[1]*parcel.duration)
            ml=parcel.rate*(b-a)
            exchange(L,xy,ml,parcel.temperature)
            impact_speed=math.hypot(*parcel.horizontal,parcel.speed+9.81*parcel.duration)
            L.basin_hits.append((parcel.name,a-start,(xy[0],xy[1],FLOOR),ml,impact_speed,b-a))
        if last>L.basin_clock+1.e-12:L.basin_falling.append(parcel)
    if not L.basin_wet:return
    field=L.basin_C
    dx=np.diff(field,axis=1)*(4.e-6*H/PITCH[0]**2)
    dy=np.diff(field,axis=0)*(4.e-6*H/PITCH[1]**2)
    field[:,:-1]+=dx;field[:,1:]-=dx
    field[:-1]+=dy;field[1:]-=dy
    back=(22.-field)*(14.*AREA*H)
    L.basin_back_J+=float(back.sum())
    field+=back/CAP

def sample(field,xy):
    # Cell-centred bilinear reconstruction at the native 3D ray hit.
    coord=np.clip((xy-ORIGIN)/PITCH-.5,0,np.array(SHAPE[::-1])-1)
    a=coord.astype(int);b=np.minimum(a+1,np.array(SHAPE[::-1])-1)
    u,v=(coord-a).T;x,y=a.T;x1,y1=b.T
    return (1-v)*((1-u)*field[y,x]+u*field[y,x1])+v*((1-u)*field[y1,x]+u*field[y1,x1])
