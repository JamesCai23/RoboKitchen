"""Tissue geometry only. The thermal, mass and contact solvers retain their data."""
from .scene import *
import ctypes,os,subprocess
from numpy.ctypeslib import ndpointer
kernel=None
def init(root):
    global kernel
    if kernel is not None:return
    path=root/'surface.so'
    if not path.exists():
        subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-std=c++17','-fPIC','-shared',
                        str(WORK/'surface.cpp'),'-o',str(path)],check=True,env={**os.environ,'TMPDIR':str(root)})
    kernel=ctypes.CDLL(str(path))
    def ptr(dtype):return ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
    d=ptr(np.float64);f=ptr(np.float32)
    kernel.wet.argtypes=[ctypes.c_double]+[d]*9+[f,f]
    kernel.wet.restype=None
    kernel.wet_packet.argtypes=kernel.wet.argtypes+[ctypes.c_int,ptr(np.int32),f,f,f]
    kernel.wet_packet.restype=None
    kernel.normal.argtypes=[ctypes.c_int,ctypes.c_int,d,ptr(np.int32),f]
    kernel.normal.restype=None
    kernel.bounds.argtypes=[ctypes.c_int,d,f]
    kernel.bounds.restype=None
    u=ptr(np.uint32);a=ptr(np.uint16)
    kernel.thermometry.argtypes=[ctypes.c_int,u,u,d,d,d,d,ctypes.c_double,u,f,a,a,u]
    kernel.thermometry.restype=None
    kernel.contacts.restype=ctypes.c_int
    kernel.contacts.argtypes=[ctypes.c_int,ctypes.c_int,ptr(np.uint64),ptr(np.int32),f,f,f,f,u,u,ptr(np.uint64),d,d,d]

def normals(p,f):
    if kernel is None:return norm(p,f)
    n=np.empty(p.shape,'f')
    kernel.normal(len(p),len(f),np.ascontiguousarray(p,'d'),np.ascontiguousarray(f,'i4'),n)
    return n

class Wet:
    def __init__(self,section,peel):
        self.peel=peel
        self.p0,self.f,self.c0,self.r0=section.pieces(peel,0.)
        self.dp=section.pieces(peel,1.)[0]-self.p0
        self.p=np.empty_like(self.p0);self.c=np.empty(self.p.shape,'f');self.r=np.empty(len(self.p),'f')
        self.f=np.ascontiguousarray(self.f,'i4')
        self.xyz=np.empty_like(self.c);self.n=np.empty_like(self.c);self.box=np.empty((2,3),'f')
        i=section.i;rho=section.rad
        assert (len(T),len(section.u),len(rho))==(113,25,51)
        self.angles=np.stack((np.cos(T),np.sin(T),.000046*np.sin(5*T+i*.62)+.000031*np.cos(11*T-i*.36)))
        self.texture=1.+.16*np.sin(T*5+i+.83*np.sin(8*T)+rho*15)*np.cos(2*T-17*rho)*np.sin(pi*rho)
        self.powers=np.hstack((np.minimum(1.,rho*3.),np.clip((rho-.29)/.58,0,1),rho**9,rho**23,rho**15,rho**6))
    def packet(self,soft,layer):
        kernel.wet_packet(soft,self.p0,self.dp,self.c0,self.r0,layer,self.angles,self.texture,
                          self.powers,self.p,self.c,self.r,len(self.f),self.f,self.xyz,self.n,self.box)
        # FromNumpy owns a copy. Subsequent heating cannot mutate a
        # previously published packet or the scene in flight.
        vec=Vt.Vec3fArray.FromNumpy
        return vec(self.xyz),vec(self.n),vec(self.box),vec(self.c),Vt.FloatArray.FromNumpy(self.r)
