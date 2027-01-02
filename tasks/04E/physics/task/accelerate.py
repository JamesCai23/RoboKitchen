"""Contiguous SI arrays only. No pose or velocity writes by the compiled kernel."""
from pathlib import Path
from ctypes import CDLL,c_void_p,c_int,c_double
import numpy as np
from .rest import COM

lib=CDLL(str(Path(__file__).with_name('mechanics.so')))
lib.drive.argtypes=[c_void_p]
lib.drive.restype=None
lib.bridges.argtypes=[c_void_p]
lib.bridges.restype=c_int
lib.friction.argtypes=[c_void_p,c_int,c_double,c_double]
lib.friction.restype=None

def address(*params):
    return (c_void_p*len(params))(*(x.ctypes.data for x in params))

class Forces:
    def __init__(self,m):
        self.m=m
        assert (len(m.ids),m.a.size,m.lips.shape)==(21,24,(16,146,3))
        assert m.a.dtype==m.b.dtype==m.wall_ids.dtype==np.int64
        assert m.active.dtype==m.enabled.dtype==bool
        self.cond=np.select([m.kind=='wall',m.kind=='rib'],[.044,.006],.00032)
        self.tears=np.empty((24,7))
        self.F=np.zeros((21,3))
        self.T=np.zeros_like(self.F)
        self.rot=np.zeros((21,4))
        self.static=(m.mass,m.inertia,m.a,m.b,m.left,m.right,m.off,m.lips,m.wall_ids,m.active,m.fail,m.K,m.C,
                     self.cond,self.F,self.T,m.temp,m.gap,m.peak_gap,m.lip_gap,m.tick_gap,m.max_gap,m.force,self.tears)
        self.grip=(m.target,m.pitch,m.mass,m.inertia,m.enabled,self.rot,COM,self.F,self.T)
        for arr in self.grip+self.static:
            assert arr.flags.c_contiguous and arr.dtype in (np.float64,np.int64,bool)
        self.dargs=address(m.pos,m.vel,m.omega,*self.grip)
        self.args=address(m.pos,m.vel,m.omega,self.rot,*self.static)

    def grip_forces(self):
        m=self.m
        self.rot[:]=m.rot.as_quat()
        pos,vel,spin=m.pos.ctypes.data,m.vel.ctypes.data,m.omega.ctypes.data
        self.args[0]=self.dargs[0]=pos
        self.args[1]=self.dargs[1]=vel
        self.args[2]=self.dargs[2]=spin
        lib.drive(self.dargs)
        return self.F,self.T

    def bridges(self):
        m=self.m
        count=lib.bridges(self.args)
        if count<0:raise RuntimeError(('Kelvin-Voigt solve',count))
        for vals in self.tears[:count]:
            j=int(vals[0])
            m.events.append(dict(t=m.t,event=m.kind[j]+'_tear',link=j,a=m.ids[m.a[j]],b=m.ids[m.b[j]],
                extension_m=m.gap[j],force_N=vals[1],elastic_J=vals[2],opening_m_s=vals[3],
                at_m=vals[4:].copy(),drive_N=m.external[m.a[j]],wall_seams_released=np.flatnonzero(~m.active&(m.kind=='wall'))))
            m.audio_events.append((m.t,'tear',float(vals[2]),m.pos[m.b[j],0]))

def friction(speed,p,J,B,W,tangent,bias,effective,reg,mu):
    args=(speed,p,J,B,W,tangent,bias,effective)
    if not all(x.flags.c_contiguous and x.dtype==np.float64 for x in args):raise RuntimeError('friction tensor layout')
    lib.friction(address(*args),len(p),reg,mu)

lib.clearance.argtypes=[c_void_p,c_int,c_double,c_double]
lib.clearance.restype=c_double

def clearance(tool,pos,rot,v,w,F,T,inertia,z,mass):
    return lib.clearance(address(tool,pos,rot,v,w,F,T,inertia),len(tool),z,mass)
