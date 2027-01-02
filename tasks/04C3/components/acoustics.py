"""Source excitations from selected sense.Audio at the moving microphone pair."""
import math
import numpy as np
from _rk04selected.model import PAN,KN,SP,LID,SH

class Ears:
    def __init__(self):
        self.rng=np.random.default_rng(4403)
        self.t=np.arange(2400)/48000.
        self.ring=0.
        self.tail=np.zeros((7200,2))
    def render(self,e):
        b=e.b
        t=self.t;r=self.rng;pi=math.pi
        def emit(x,p,onset=0):
            idx=min(11,max(0,int(onset//200)))
            center,left=e.mic[idx]
            sep=p-center
            side=float(np.clip(sep@left/max(1e-6,np.linalg.norm(sep)),-1.,1.))
            for ear,sign in enumerate((1,-1)):
                distance=np.linalg.norm(sep-sign*.085*left)
                head=onset+round(48000*distance/343.)
                finish=min(len(self.tail),head+len(x))
                if finish>head:
                    self.tail[head:finish,ear]+=x[:finish-head]*math.sqrt(.5+.37*sign*side)/max(.6,distance)
        for x,j,where,loud in e.sounds:
            if loud>1e-9:
                emit(min(.19,math.sqrt(loud)*1.46)*np.sin(2*pi*where*t)*np.exp(-107*t),x,j*200)
        if b.hit>0:
            emit(min(.35,math.sqrt(b.hit)*1.48)*(np.sin(2*pi*572*t)+.6*np.sin(2*pi*2351*t)+r.normal(size=len(t))*.64)*np.exp(-111*t),b.p[KN])
        if b.contact.scrub>0:
            a=r.normal(size=len(t))
            emit(min(.105,.57*math.sqrt(b.contact.scrub))*np.convolve(a,np.ones(8)/3,'same'),e.scrub)
        if b.scrape>0:
            a=r.normal(size=len(t));emit(.3*math.sqrt(b.scrape)*(a+.58*np.roll(a,1)),b.p[SP])
        self.ring+=min(.27,b.rattle*1.55)
        if self.ring>1.e-8:
            emit(self.ring*np.exp(-16*t)*(np.sin(2*pi*1420*t)+.48*np.sin(2*pi*2080*t)),b.p[LID])
            self.ring*=math.exp(-.8)
        if b.splash:
            a=r.normal(size=len(t))
            emit(.029*math.sqrt(b.splash)*np.convolve(a,np.ones(6)/4,'same'),e.splash)
        if b.hiss:
            a=r.normal(size=len(t));bubbles=r.random(len(t))<min(.08,.041*b.hiss)
            emit(min(.13,.066*math.sqrt(b.hiss))*(a-.56*np.roll(a,1)+bubbles*a*4.),PAN)
        if b.sticks.noise>0:
            a=r.normal(size=len(t))
            emit(min(.115,3.4*math.sqrt(b.sticks.noise))*(a-.42*np.roll(a,1)+np.sin(2*pi*1180*t)*np.exp(-78*t)),e.stick_pos)
        if b.power:
            emit(.0035*math.sqrt(b.power/1005)*np.convolve(r.normal(size=len(t)),np.ones(18)/8,'same'),PAN)
        y=self.tail[:2400].copy()
        y+=r.normal(0,.00005,y.shape)
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0.
        return np.rint(np.clip(y,-1,1)*32767).astype('<i2')
