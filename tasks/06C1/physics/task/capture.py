"""PCM, native exposures and the single monotonic delivery clock."""
from .model import *
import wave,os
from scipy.signal import lfilter
from concurrent.futures import ThreadPoolExecutor
from collections import deque
clock=time.monotonic
class Mic:
    def __init__(self):
        self.rng=np.random.default_rng(601)
        self.tail=np.zeros((2,2))
        self.last=0
    def tick(self,b):
        r=self.rng
        n=2400
        t=np.arange(n)/48000.
        # Impact excitation and damped resonances. No samples borrowed from the film.
        impacts=min(.7,2.4*b.impulse+.006*b.cutload)
        texture=r.normal(0,1,n)
        speed=min(1,b.speed)
        hiss=max(0,min(1,b.ev*6))+min(1,b.left[3]/6)*max(0,b.onT-95)*.013
        excite=.006*speed*texture+.027*hiss*np.diff(np.r_[self.last,texture])
        self.last=texture[-1]
        excite+=.054*min(1.,b.slide*b.drag[S]*6)*r.normal(0,1,n)
        excite+=.033*min(1,b.flow*.4)*r.normal(0,1,n)
        if b.serve.hit:
            # Viscous impact noise follows the landed flux rather than the valve command.
            excite+=.025*min(1,b.serve.hit*.24)*lfilter([.3],[1,-.7],r.normal(0,1,n))
        if b.serve.leaf_hit:
            excite+=.003*b.serve.leaf_hit/.175*texture*np.exp(-105*t)
        for j in range(r.poisson(hiss*4)):
            f=r.uniform(400,3100);u=t-r.uniform(0,.047)
            excite+=.21*np.sin(2*pi*f*u)*np.exp(-np.maximum(0,u)*385)*(u>0)
        excite[0]+=impacts
        signal=excite*.68
        for idx,(freq,decay) in enumerate([(1227,.994),(3546,.989)]):
            mode,self.tail[idx]=lfilter([.012],[1.,-2*decay*cos(2*pi*freq/48000),decay**2],excite,zi=self.tail[idx])
            signal+=mode*.37
        signal+=impacts*.24*np.cos(2*pi*460*t)*np.exp(-125*t)
        # Fixed stereo pair looking across the counter, independent microphone noise floor.
        x=b.spat if speed>.005 or b.flow or b.serve.hit or b.serve.leaf_hit else PAN[0]
        side=np.clip((x-.22)/1.27,-.88,.88)
        stereo=signal[:,None]*np.sqrt([1-side,1+side])+r.normal(0,.000064,(n,2))
        return np.rint(np.tanh(stereo)*32767).astype('<i2')
