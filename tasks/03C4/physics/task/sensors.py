"""Contact acoustics for the live host and separate CPU optical component tests."""
import math
from pathlib import Path
import numpy as np
import ctypes
from dataclasses import dataclass

class Sound:
    """Stateful acoustic modes with point excitation and stereo panning.

    Contact work drives slip noise, impulse drives modal initial conditions.
    This is a near-field engineering estimate, not a microphone calibration.
    """
    def __init__(self,seed=304,listener=(0.,0.,.30)):
        self.listener=np.array(listener)
        self.ear_span=.176
        self.sound_speed=343.
        self.arrivals=[]
        self.steam_noise=np.random.default_rng(seed+1)
        self.rng=np.random.default_rng(seed)
        self.tail=np.zeros((12000,2))
        self.t=np.arange(len(self.tail))/48000
        self.frames=0
        self.decay={t:np.exp(-self.t[:min(len(self.t),int(t*48000*10))]/t)
                    for t in (.014,.008,.0023,.0017,.011,.021)}
        self.ring={}
        for name,freqs,decay in [('ceramic',(1533,2918,4129),.045),('metal',(753,2412,3901),.032),
                    ('hinge',(129,268,530),.027),('food',(221,459,1098),.014)]:
            source=sum(np.sin(2*np.pi*f*self.t)/(j+1) for j,f in enumerate(freqs))
            self.ring[name]=source*np.exp(-self.t/decay)
    def tick(self,events,offsets=None):
        if offsets is None:offsets=[0]*len(events)
        if len(events)!=len(offsets):raise ValueError("source offsets")
        self.arrivals=[]
        for event,start in zip(events,offsets):
            if start<0 or start>=2400:raise ValueError("sample offset")
            a,b=event.pair
            x,y,z=np.asarray(event.xyz_m)-self.listener
            distance=math.hypot(x,y,z)
            pan=max(-.88,min(.88,x/max(.20,distance)))
            radius=.5*self.ear_span
            # A world-aligned matched pair at the actual listener. The two
            # propagation paths are recalculated from each impulse position.
            d0=math.hypot(x+radius,y,z)
            d1=math.hypot(x-radius,y,z)
            arrival=(start+round(d0*48000/self.sound_speed),start+round(d1*48000/self.sound_speed))
            self.arrivals.append(arrival)
            gain=(math.sqrt(.5-.5*pan)/(1+d0), math.sqrt(.5+.5*pan)/(1+d1))
            if a=='brush' and event.slip_m>0. and event.work_J>0.:
                envelope=self.decay[.014]
                noise=self.rng.standard_normal(len(envelope)+2)
                source=noise[2:]+noise[1:-1]+.5*noise[:-2]
                v=.42*np.sqrt(event.work_J)*source*envelope
            elif a=='steam':
                # A damped pressure pulse and short broadband turbulent tail.
                # Frequency from the bubble breathing mode. Radius and energy
                # are specific to the reacting contact cell, in SI units.
                f=math.sqrt(3.*1.3*101325/1000.)/(2.*math.pi*event.bubble_radius_m)
                envelope=self.decay[.0023]
                wave=np.sin(min(18000.,f)*2*math.pi*self.t[:len(envelope)])
                jet=self.steam_noise.standard_normal(len(envelope)+1)
                source=wave+.31*(jet[1:]-jet[:-1])
                v=1.55*math.sqrt(event.work_J)*source*envelope
            elif a in ('salt','black_pepper'):
                f=self.rng.uniform(3400,8000)
                envelope=self.decay[.0023]
                v=4.*np.sqrt(event.work_J)*np.cos(f*2*np.pi*self.t[:len(envelope)])*envelope
            elif a=='juice' or b=='jaw':
                envelope=self.decay[.011 if a=='juice' else .021]
                noise=self.rng.standard_normal(len(envelope)+4)
                source=np.convolve(noise,[.12,.21,.34,.21,.12],mode='valid')
                v=.55*np.sqrt(event.work_J)*envelope*source
            else:
                material='food'
                if 'dish' in event.pair or any(k.startswith('plate') for k in event.pair):material='ceramic'
                if 'fork' in event.pair or 'knife' in event.pair:material='metal'
                if b=='hinge':material='hinge'
                v=min(.21,1.7*event.impulse_Ns)*self.ring[material]
                if event.released_J>0:
                    env=self.decay[.008]
                    v[:len(env)]+=np.sqrt(event.released_J)*self.rng.standard_normal(len(env))*1.61*env
                if a=="fork" and event.work_J>0:
                    env=self.decay[.0017]
                    v[:len(env)]+=np.sqrt(event.work_J)*.42*self.rng.standard_normal(len(env))*env
            for channel,index in enumerate(arrival):
                n=min(len(v),len(self.t)-index)
                if n>0:self.tail[index:index+n,channel]+=v[:n]*gain[channel]
        block=self.tail[:2400].copy()
        self.tail[:-2400]=self.tail[2400:]
        self.tail[-2400:]=0
        self.frames+=2400
        return np.rint(np.tanh(block)*32767).astype('<i2')
