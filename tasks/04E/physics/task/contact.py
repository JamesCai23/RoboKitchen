"""The measured wall law. Every touching element has a force and a work receipt."""
from ctypes import c_int,c_void_p,c_double
import numpy as np
from .produce import PROFILE,EDGE_X
from .rest import COM
from .accelerate import address,lib

SLOPE=np.gradient(PROFILE[:,1],PROFILE[:,0])
lib.bevel.argtypes=[c_void_p,c_int,c_int,c_double]
lib.bevel.restype=c_int

def cut(m,F,Tau):
    m.last_cut=0.
    m.contact=[]
    j=m.pending
    if j is None or not m.active[j]:return
    w=m.worker
    if not hasattr(w,'bevel_args'):
        w.samples=np.empty((22,10))
        w.result=np.empty(2)
        constants=(w.rot,m.a,m.b,m.off,m.seams,COM,PROFILE,SLOPE,m.mass,m.temp,m.w,m.damage,w.F,w.T,w.samples,w.result)
        if not all(x.flags.c_contiguous for x in constants):raise RuntimeError('cut array strides')
        w.bevel_args=address(m.pos,m.vel,m.omega,*constants)
    for i in range(3):w.bevel_args[i]=w.args[i]
    count=lib.bevel(w.bevel_args,j,len(PROFILE),EDGE_X)
    if not count:return
    m.last_cut=float(w.result[0])
    m.tick_peak=max(m.tick_peak,m.last_cut)
    spent=float(w.result[1])
    m.tissue_work+=spent
    m.contact=[dict(link=int(j),element=int(e),xyz_m=[x,y,z],depth_m=depth,offset_m=lat,bevel_limit_m=width,
                    speed_m_s=speed,N=f,dW_J=work) for e,x,y,z,depth,lat,width,speed,f,work in w.samples[:count]]
    if spent>0:
        m.audio_events.append((m.t,'slice',spent,m.pos[-1,0]))
    if m.damage[j].min()>=1:
        m.active[j]=False
        m.events.append(dict(t=m.t,event='wall_fracture',link=int(j),a=m.ids[m.a[j]],b=m.ids[m.b[j]],
                             work_J=float(m.w[j].sum()),min_element_J=float(m.w[j].min()),knife_N=m.last_cut,points=22))
