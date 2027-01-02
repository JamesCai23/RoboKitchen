"""One real MuJoCo solve per 480 Hz receipt. Only long calls drop the GIL."""
from pathlib import Path
import ctypes as ct
import numpy as np

P,I,D=ct.c_void_p,ct.c_int,ct.c_double
path=str(Path(__file__).with_name('loads.so'))
lib=ct.CDLL(path)
small=ct.PyDLL(path)
small.prepare.argtypes=[P,P,I,I,D,I,D,D,I,D,D]
small.prepare.restype=None
small.gaskets.argtypes=[P]*5
small.feet.argtypes=[P]*5
small.contacts.argtypes=[P,P,P,I]
lib.advance.argtypes=[P]*10
lib.advance.restype=None

class Forces:
    def __init__(self,t):
        self.t=t
        self.peak=np.zeros(1)
        self.peaks=np.zeros(4)
        self.support=np.zeros((2,4))
        self.touch=np.zeros((2,6))
        self.pos=np.empty_like(t.ext)
        self.vel=np.empty_like(t.ext)
        self.info=(np.ascontiguousarray(t.ix,dtype=np.int64),t.target,t.theta,t.ext,t.work,t.maxF,t.mass,np.ascontiguousarray(t.inertia),t.ctr,
                   self.pos,self.vel,self.peak)
        for arr in (*self.info,t.init,t.load_history,t.padN):
            assert arr.flags.c_contiguous and arr.itemsize==8
        assert t.ix.shape==(36,3) and t.init.shape==(36,3)
        self.grip=(P*16)(0,*(v.ctypes.data for v in self.info),0,0,t.d._address)
        self.actor=np.ascontiguousarray(t.actor,dtype=np.int64)
        self.liners=np.ascontiguousarray(t.liners,dtype=np.int64)
        from .model import PAD
        self.pad=np.ascontiguousarray(PAD,dtype=float)
        self.pan=np.ascontiguousarray(t.panQ,dtype=np.int64)
        self.load=np.empty(2)
        self.gaskets=(self.grip,t.clips.ctypes.data,t.compression.ctypes.data,t.spring.ctypes.data,self.load.ctypes.data)
        self.feet=(self.grip,self.pan.ctypes.data,self.pad.ctypes.data,t.padN.ctypes.data,self.touch.ctypes.data)
        self.advance=(t.m._address,t.d._address,self.actor.ctypes.data,self.liners.ctypes.data,self.grip,self.pan.ctypes.data)
        self.extras=self.peaks.ctypes.data,self.support.ctypes.data,t.load_history.ctypes.data
        self.buffer=np.empty((256,8))
        self.names=[t.m.body(b).name if b else t.m.geom(i).name for i,b in enumerate(t.m.geom_bodyid)]

    def prepare(self,ids):
        t=self.t
        self.grip[0]=ids.ctypes.data
        hold=-1 if t.hold is None else t.hold+30
        base=(self.grip,t.init.ctypes.data,len(ids),hold,0. if hold<0 else t.carry)
        if t.curve:
            start,end,t0,span,rot0,rot1=t.curve
            assert start.flags.c_contiguous and end.flags.c_contiguous
            self.grip[13],self.grip[14]=start.ctypes.data,end.ctypes.data
            self.init=(*base,1,t0,span,1 if rot1 is not None else 0,rot0 or 0.,rot1 or 0.)
        else:
            self.init=(*base,0,0.,1.,0,0.,0.)
        self.drive=t.snd.ctypes.data

    def step(self,step,valve,speed):
        t=self.t
        sub=step//2
        t.d.qfrc_applied.fill(0)
        small.prepare(*self.init)
        if self.peak[0]>.038:raise RuntimeError(('grip travel',t.stage,t.tick,self.peak[0]))
        if valve>.075:t.rinse(self.pos,step,valve)
        else:t.flow=0.
        if t.blade is not None:t.edge(self.pos,t.ext,sub)
        snapped=small.gaskets(*self.gaskets)
        if snapped:
            for j in range(2):
                if snapped & (1<<j):
                    t.event('snap',box=j,load=self.load[j],deflection=t.compression[j])
                    t.snd[sub,3]+=.078
        for k in range(small.feet(*self.feet)):
            j,N,rate,*point=self.touch[k]
            t.impact('pad',int(j),step,N,rate,np.array(point))
        t.snd[sub,4]+=.015*abs(speed)
        extrema,support,history=self.extras
        lib.advance(*self.advance,history+16*(t.sample%240),extrema,self.drive+40*sub,support)
        t.sample+=1
        if self.peaks[0]>4.:raise RuntimeError(('unstable',t.stage,t.tick,self.peaks[0]))
        if self.peaks[1]>t.worst:
            t.worst=float(self.peaks[1])
            t.worstpair=[self.names[int(g)] for g in self.peaks[2:]]+[t.tick]
        for j in range(2):
            normal=self.support[j,0]
            if normal>0 and not t.shelfN[j]:
                t.impact('liner',j,step,normal,-self.vel[30+j,2],self.support[j,1:]/normal)
            t.shelfN[j]=normal

    def contacts(self):
        t=self.t
        if t.d.ncon>len(self.buffer):self.buffer=np.empty((2*t.d.ncon,8))
        n=small.contacts(t.m._address,t.d._address,self.buffer.ctypes.data,len(self.buffer))
        if n<0:raise RuntimeError('contact count changed during observation')
        entries=self.buffer[:n]
        entries[:,4:7]=np.round(entries[:,4:7],6)
        return [[self.names[int(a)],self.names[int(b)],round(N,6),round(T,6),*tail]
                for a,b,N,T,*tail in entries.tolist()]
