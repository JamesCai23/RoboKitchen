import ctypes as ct
import subprocess, time
from pathlib import Path
import numpy as np
from .surfaces import unit,fields
from .cook import Z,A,pot,places,rack,clip

def camera(cue):
    p=pot+.076*Z
    width=.50
    slope=2.88
    dx=.095
    if cue in ['reset','wide','']:
        p=A([-.728,.033,1.015])
        width=2.38
        slope=2.
    elif cue in ['pats','oil','sugar','cascade','garlic','flour','wine','stock','premature']:
        p+=A([-.074,0,.065])
        width=.672 if cue!='cascade' else .83
        slope=1.42
    elif cue in ['gold','reduced','soft','scrape','raw','roux','broth','simmer','diluted','pan','butter']:
        width=.425
        p-=Z*.033
        slope=3.36
    elif cue in ['scoop','dip']:
        slope=2.35
        p+=.04*Z
        width=.586
    elif cue=='portion':
        p=places[1]+A([-.054,0,.071])
        width=.367
        slope=1.83
        dx=.24
    elif cue in ['ladle1','ladle4']:
        p=places[int(cue[-1])]+A([-.031,0,.094])
        width=.479
        slope=1.19
    elif cue in ['toast','grill','pinch']:
        p=A([-1.055,-.289,.973])
        width=.686
        slope=1.04 if cue=='grill' else 1.76
        if cue=='pinch':p=rack[0]+.049*Z;width=.331
    elif cue in ['bowls','pairs','release','hood']:
        p=A([-1.06,.286,.977])
        width=.802
        slope=1.93
        if cue=='release':width=.77;slope=2.20
    else:
        p=places[4 if cue=='eighth' else 1]+.043*Z
        width=.335
        slope=1.77
        if cue in ['fusion','blister']:slope=.54;width=.263;dx=.056
        if cue=='shave':slope=.64;dx=1.05;width=.318;p+=Z*.030
        if cue=='detail':width=.307;slope=2.05
    f=775. if width>1.9 else 1350.
    forward=unit(A([-dx,1.,-slope]))
    right=unit(np.cross(forward,Z))
    up=unit(np.cross(right,forward))
    eye=p-forward*(width*f/1152)
    cv=A([right,-up,forward])
    K=A([[f,0,576],[0,f,324],[0,0,1.]])
    P=np.ascontiguousarray(K@np.column_stack((cv,-cv@eye)),dtype='f')
    return eye,right,up,forward,K,P

_lib=None

def native_arrays(root=None):
    global _lib
    if _lib is None:
        import os
        src=Path(__file__).resolve().with_name('project.cpp')
        out=Path(root or os.environ.get('EN26_TRIAL_ROOT', '.')).resolve()
        lib=out/'surface.so'
        subprocess.run(['g++','-O3','-ffp-contract=off','-fno-math-errno','-pthread','-fPIC','-std=c++17','-shared',
                        str(src),str(src.with_name('surface_fast.cpp')),'-o',str(lib)],check=True,
                       timeout=90,env=dict(os.environ,TMPDIR=str(out)))
        _lib=ct.CDLL(str(lib))
        _lib.nearest_native.argtypes=[ct.c_int,ct.c_void_p,ct.c_double,ct.c_double]
        _lib.nearest_native.restype=ct.c_int
        for func,num,ptr in [(_lib.curd_native,4,22),(_lib.ribbons_native,3,8),(_lib.extent_native,1,2),(_lib.normals_native,2,3)]:
            func.restype=None
            func.argtypes=[ct.c_int]*num+[ct.c_void_p]*ptr
    return _lib

class Project:
    def __init__(self,root):
        self.lib=native_arrays(root)
        self.map=self.lib.map_tri
        self.map.restype=None
        self.map.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*9+[ct.c_int]
    def __call__(self,meshes,P):
        shape=(162,288)
        depth=np.full(shape,1000,'f')
        T=np.zeros(shape,'f')
        part=np.zeros(shape,'i')
        tri=np.zeros(shape,'i')
        off=0
        for name,v,f,c,t,i,rough in meshes:
            assert len(v)==len(c)==len(t)==len(i) and f.shape[1]==v.shape[1]==3
            arrays=(v,f,t,i,P,depth,T,part,tri)
            arrays=[np.ascontiguousarray(a) for a in arrays]
            self.map(len(v),len(f),*[a.ctypes.data for a in arrays],off)
            off+=len(f)
        return depth,T,part,tri

class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(704)
        self.t=np.arange(2400)/48000
        self.phase=0.
        self.ring=np.zeros(3)
        self.last=np.zeros(3)
        self.hiss=np.zeros(2400)
    def tick(self,s):
        # A continuous resonator and filtered broadband model, with no canned clips.
        n=self.rng.standard_normal((5,2400))
        scrape,impact,land,grate,boil,grill=s.noise
        t=self.t
        self.phase+=.05
        speed=sum(np.linalg.norm(c.v)*c.mass() for c in s.tools if c.active)
        source=next((c.p for c in s.tools if c.active),pot)
        a=clip(.48+.5*(source[0]+.8),.07,.93)
        boil+=s.watts*.000014
        hit=min(1,impact*3+land*29)
        rubbed=min(1,scrape*8)
        sound=(.000026+.0006*speed)*n[0]+.023*grate*n[1]+.013*boil*n[2]+.004*grill*n[3]+.049*rubbed*n[4]
        amp=hit+.07*grate+.06*rubbed
        for i,(hz,decay) in enumerate([(296,22),(733,34),(1661,51)]):
            self.ring[i]+=amp*.054
            sound+=self.ring[i]*np.sin(2*np.pi*hz*(self.phase+t))*np.exp(-decay*t)
            self.ring[i]*=np.exp(-decay*.05)
        sound+=hit*.094*n[0]*np.exp(-48*t)
        sound=.54*sound+.31*np.r_[self.hiss[-1],sound[:-1]]+.15*np.r_[self.hiss[-2:],sound[:-2]]
        R=np.r_[self.hiss[-9:],sound[:-9]]*(.38+.62*a)
        L=sound*(1-.62*a)
        self.hiss=sound
        return np.round(np.clip(np.column_stack([L,R]),-.999,.999)*32767).astype('<i2')
