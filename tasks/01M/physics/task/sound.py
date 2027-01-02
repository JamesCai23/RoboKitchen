"""Continuous filtered flow excitation, damped surface modes, stereo at fixed ears."""
import numpy as np
from scipy.signal import butter,sosfilt
from .geometry import J,D,C,H
class Acoustics:
    def __init__(self,s):
        self.rng=np.random.default_rng(7105)
        self.prev=np.array([s.inflow,s.impact,s.q,0.])
        self.wet=s.frac.copy()
        self.filters=[butter(2,f,fs=48000,btype='bandpass',output='sos') for f in
                      ((1600,8700),(390,12300),(78,940),(900,5400))]
        self.states=[np.zeros((len(b),2)) for b in self.filters]
        self.contacts={}
        self.tail=np.zeros((12000,2))
        self.index=np.arange(2400)/2400
        self.axis=np.arange(9700)/48000
        self.events=[]
    def pan(self,pos):
        ears=np.array([[.72,-.13,1.27],[.89,-.13,1.27]])
        r=np.linalg.norm(ears-pos,axis=1)
        return .54/(.16+r)
    def hit(self,pair,point,amp,freq,rate,at):
        k=int(at*48000);k=max(0,min(k,2399))
        x=self.axis[:12000-k]
        a=amp*np.exp(-rate*x)*(np.sin(2*np.pi*freq*x)+.37*np.sin(2*np.pi*freq*2.63*x))
        self.tail[k:k+len(x)]+=a[:,None]*self.pan(point)
        self.events.append([pair,k,float(amp),freq])
    def block(self,s):
        self.events=[]
        out=np.zeros((2400,2))
        values=np.array([s.inflow,s.impact,s.q,s.drip])
        trace=np.array(s.flux)
        for i,(pos,peak,gain) in enumerate(((J,61,.063),([*J[:2],.729+s.h],61,.118),(D,2600,.12),(C,1.2,.055))):
            flux=self.prev[i]+(values[i]-self.prev[i])*self.index
            if i<3 and len(trace):
                flux=np.interp(self.index,np.arange(len(trace)+1)/len(trace),np.r_[self.prev[i],trace[:,i]])
            signal,self.states[i]=sosfilt(self.filters[i],self.rng.standard_normal(2400),zi=self.states[i])
            if i==2:signal*=1+.38*np.sin(2*np.pi*16*(s.d.time-.05+.05*self.index))
            out+=(signal*gain*np.sqrt(np.maximum(0,flux)/peak))[:,None]*self.pan(pos)
        self.prev=values
        for n,e in s.events.items():
            impact=max(0.,e['peak_N']-self.contacts.get(n,0.)-.05)
            if impact<.05:continue
            freq,decay=(1340,37) if 'Basket' in n else (730,59) if 'Colander' in n else (260,89)
            self.hit(n,e['point'],min(.31,.042*np.sqrt(impact)),freq,decay,e['peak_at']*s.dt)
        self.contacts={n:r['peak_N'] for n,r in s.events.items()}
        for i,w in enumerate(self.wet-s.frac):
            if w>.05:self.hit('meniscus',s.d.xipos[s.ids[i]],.09*w,490+61*i,115,.018)
        self.wet=s.frac.copy()
        speed=abs(s.d.qvel[0])
        if speed>.08:
            out+=(self.rng.standard_normal(2400)*min(.008,speed*.0007))[:,None]*self.pan(H)
        out+=self.tail[:2400]
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        return (np.tanh(out)*32766).round().astype('<i2')
