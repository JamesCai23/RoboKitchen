"""Real gravity pour/sieve discharge and original packing work constants."""
from _rk04selected.model import CUP,SB,SAUCE,SIEVE,SP,SH,ON,KN,G,PAN,LID,COVER,PL
from _rk04selected import transfers as flow
import math
import numpy as np

def release(e,j,lot,dt):
    b=e.b
    is_bowl=j==SB
    r,h=(flow.BOWL_R,flow.BOWL_H) if is_bowl else (flow.RIM,flow.HEIGHT)
    R=e.rot[j];tilt=math.acos(min(max(float(R[2,2]),-1.),1.))
    b.charge[j]=tilt
    if tilt<.1:return
    initial=sum(b.dispensed[l] for l in SAUCE) if is_bowl else G[lot]
    stock=initial-b.ejected_sauce if is_bowl else b.reserve[lot]
    if stock<1.e-8:return
    repose=.47 if lot in ('potato_starch','sugar','salt','black_pepper','grated_ginger') else 0.
    hold=flow.retained(r,h,max(0.,tilt-repose),flow.DENSITY[lot])
    if tilt>1.62:hold=0.
    heel=.012*initial if is_bowl else 0.
    dm=min(max(0.,stock-max(heel,hold)),dt*initial*(2.1 if is_bowl else 3.85)*max(0.,math.sin(tilt-repose)))
    if dm<=1.e-10:return
    down=-R[2,:2];down=down/max(1.e-9,np.linalg.norm(down))
    direction=R[:,:2]@down
    lip=r*direction+h*R[:,2]
    origin=b.p[j]+lip
    v=b.v[j]+np.cross(e.spin[j],lip)+.068*direction-[0.,0.,.1]
    if is_bowl:b.ejected_sauce+=dm
    else:b.reserve[lot]-=dm
    b.packets.append((lot,dm,origin,v,j,0.))

def pour(e,dt):
    b=e.b
    for lot,j in CUP.items():release(e,j,lot,dt)
    release(e,SB,'sauce',dt)
    if b.sifter_g>0. and e.rot[SIEVE,2,2]>.35:
        dm=min(b.sifter_g,4*dt)
        b.sifter_g-=dm
        b.packets.append(('sift',dm,b.p[SIEVE]+[0,0,-.0032],b.v[SIEVE].copy(),SIEVE,0.))
    keep=[]
    for lot,g,x,v,src,unused in b.packets:
        z=float(x[2]);v[2]-=9.81*dt;x+=dt*v
        if v[2]>=0:
            keep.append((lot,g,x,v,src,0.))
            continue
        candidates=[]
        def surface(key,pos,r):
            if z>=pos[2]>=x[2] and np.linalg.norm(x[:2]-pos[:2])<r:candidates.append((pos[2],key))
        if src!=SIEVE:surface('sifter',b.p[SIEVE],.022)
        if src!=SB:surface('sauce_bowl',b.p[SB]+[0.,0.,.006],.059)
        surface('mince',e.mix+[0.,0.,.025],.065)
        surface('pan',PAN,.13)
        for i in range(6):
            if b.notch[i]<.84 or b.gap[i]<.014 or not b.hinge[i]:continue
            origin=b.p[i]+e.rot[i]@np.array([.022,0.,.007])
            surface('pocket'+str(i),origin,.025)
        if not candidates and x[2]>.927:
            keep.append((lot,g,x,v,src,0.));continue
        surface_name=max(candidates)[1] if candidates else 'counter'
        force=-v[2]*g*.001/dt
        b.splash+=g;e.splash=x.copy()
        if surface_name=='sifter' and lot=='potato_starch':
            b.sifter_g+=g;e.load(SIEVE,[0.,0.,-force],x)
        elif surface_name=='sauce_bowl' and lot in SAUCE and e.rot[SB,2,2]>.6:
            b.dispensed[lot]+=g;e.load(SB,[0.,0.,-force],x)
        elif surface_name=='pan' and lot=='vegetable_oil':b.dispensed[lot]+=g
        elif surface_name=='pan' and lot=='sauce':
            b.liquid=(b.wet*b.liquid+21*g)/(b.wet+g)
            b.sauce+=g;b.wet+=g;b.solute+=.24*g
        elif surface_name=='mince' and lot in ('salt','black_pepper'):
            inside=np.linalg.norm(b.p[6:12,:2]-e.mix[:2],axis=1)<.076
            if inside.all():
                b.dispensed[lot]+=g
                for i in range(6):e.load(i+6,[0.,0.,-force/6],b.p[i+6])
            else:b.spill_g[lot]+=g
        elif surface_name.startswith('pocket') and lot=='sift':
            i=int(surface_name[-1])
            b.dust[i]+=.964*g;b.dispensed['potato_starch']+=g
            e.load(i,[0.,0.,-force],x)
        else:b.spill_g['potato_starch' if lot=='sift' else lot]+=g
    b.packets=keep
