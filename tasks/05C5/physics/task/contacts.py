"""Loads from actual inventories and measured force on the punched cutting lips."""
import numpy as np
from .material import OFF, FLAKE, DT

def loads(b):
    serving=np.array([sum(b.v[n+str(i)].g.sum() for n in ('glass','cap','curls'))
                      for i in range(4)])*.001
    kg=dict(Bowl=.001*(b.solid.sum()+b.v['mix'].g.sum()),Tray=serving.sum(),
            Whisk=.001*b.v['wire'].g.sum(),Blade=.001*b.v['smear'].g.sum(),
            Bar=.001*b.shaving,Spoon=.001*b.v['spoon'].g.sum())
    return kg,serving

def teeth(relative,velocity):
    """N and signed N at a 6.5 mm high lip, positive shear opposes +X motion."""
    x,y,z=relative
    if abs(x)>.023 or abs(y)>.004 or z>=.0065 or z<.0046:
        return 0.,0.
    normal=float(np.clip(280.*(.0065-z)-.65*velocity[2],0.,.19))
    vx=float(velocity[0])
    mu=.58 if vx<0 else .17
    shear=mu*normal*np.tanh(vx/.013)
    return normal,float(shear)

def rasp_step(b,i,relative,velocity,plane,h,offset):
    """Only the loaded cutting direction fractures stock. Account per substep."""
    normal,shear=teeth(relative,velocity)
    vx=float(velocity[0])
    ds=abs(vx)*h
    work=abs(shear)*ds
    cut=0.
    receiving=np.linalg.norm(plane[:2])<.010 and .092<plane[2]<.16
    if normal>0 and work>0 and vx<0 and receiving:
        cut=b.tops[i].cut(b,relative,vx,ds,plane,normal,work,offset)
    if not b.rasp:
        b.rasp=dict(glass=i,normal_N=0.,reaction_N=0.,work_J=0.,travel_m=0.,cut_g=0.,
                    engaged=False,contacts=[])
    r=b.rasp
    r.update(local_m=relative,engaged=r['engaged'] or normal>0)
    r['travel_m']+=ds if normal>0 else 0.
    r['normal_N']+=normal*h/DT
    r['reaction_N']+=shear*h/DT
    r['work_J']+=work
    r['cut_g']+=cut
    r['contacts'].append(dict(t_s=offset,normal_N=normal,shear_N=shear,work_J=work,
                              travel_m=ds,cut_g=cut,lip_m=relative))
    return np.array([-shear,0.,normal])
