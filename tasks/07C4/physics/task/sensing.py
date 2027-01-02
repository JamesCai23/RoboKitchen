"""Synchronous native RTX acquisition and contact-excited binaural microphones."""
from pathlib import Path
import json, math, time, wave
import cv2
import numpy as np
from scipy.signal import lfilter
from pxr import Gf, UsdGeom as G
from geometry import BASE, dvec
from ingredients import xyz
from stock import ROOM

class Microphones:
    def __init__(self):
        self.rng=np.random.default_rng(70704);self.z=np.zeros((2,3,2));self.previous=0.
        self.pesto_rng=np.random.default_rng(707041)
        self.pesto_tail=np.zeros((256,2))
        self.pesto_low=np.zeros(1)
        self.microphones=BASE+np.array([[-.085,.55,.42],[.085,.55,.42]])
    def dressing(self,events,drive,fric):
        # Low-passed slip at the lip and a soft impulse on adhesion.
        # The flow model integrates a 50 ms interval. Adhesion is
        # registered at the last exchange, substep 11, in that interval.
        fric[:256]+=self.pesto_tail
        self.pesto_tail.fill(0.)
        for kind,kg,point,velocity in events:
            speed=np.linalg.norm(velocity)
            propagation=np.linalg.norm(self.microphones-point,axis=1)
            if kind=='lip':
                # Shared source waveform, independent of contact RNG.
                noise,self.pesto_low=lfilter([.125],[1.,-.875],
                    self.pesto_rng.standard_normal(2400),zi=self.pesto_low)
                noise*=min(.018,.24*(kg/.05)*(speed/.12))
            for ch,dist in enumerate(propagation):
                delay=round(dist*48000/343)
                if kind=='lip':
                    fric[delay:,ch]+=noise[:2400-delay]/(1+dist)
                    if delay:self.pesto_tail[:delay,ch]+=noise[-delay:]/(1+dist)
                else:
                    # Wet bed dissipates most of the momentum. Keep the
                    # same microphone resonators and their continuing tail.
                    drive[2200+delay,ch]+=min(.008,1.08*kg*speed)/(1+dist)

    def sample(self,dyn):
        drive=np.zeros((2400,2));fric=np.zeros_like(drive)
        for when,point,force,tool,speed in dyn.acoustic:
            origin=np.asarray(point);change=max(0,force-self.previous);self.previous=force
            for ch,mic in enumerate(self.microphones):
                dist=np.linalg.norm(mic-origin)
                ix=min(2399,int((when+dist/343)*48000));n=min(200,2400-ix)
                drive[ix,ch]+=min(.32,.0055*change)/(1+dist)
                noise=self.rng.normal(0,1,n);fric[ix:ix+n,ch]+=np.diff(noise,prepend=noise[0])*min(.09,force*speed*.009)/(1+dist)
        if not dyn.acoustic:self.previous=0.
        # Resolve the excitation at the measured substep and strongest
        # contact position. Preserve resonator decay across tick boundaries.
        for j,s in enumerate(dyn.stats):
            if s[3]<=0:continue
            source=BASE+s[5:8]
            pulse=self.rng.choice([-1.,1.])*min(.034,1.6*s[3])
            for ch,m in enumerate(self.microphones):
                dist=np.linalg.norm(m-source)
                delay=min(198,round(dist*48000/343))
                drive[200*j+delay,ch]+=pulse/(1+dist)
        if dyn.stock.hit>0:
            source=dyn.pose["bowl"][:3]
            for ch,m in enumerate(self.microphones):
                dist=np.linalg.norm(m-source)
                drive[2100+int(dist*48000/343),ch]+=min(.044,dyn.stock.hit*10)/(1+dist)
        if dyn.stock.flow>0:
            noise=self.rng.normal(size=2400);stream=dyn.pose["jug"][:3]
            for ch,m in enumerate(self.microphones):
                dist=np.linalg.norm(m-stream);delay=min(200,int(dist*48000/343))
                fric[delay:,ch]+=np.diff(noise,prepend=0)[:2400-delay]*min(.04,dyn.stock.flow*.19)/(1+dist)
        self.dressing(dyn.stock.pesto_events,drive,fric)
        out=.45*fric
        for ch in range(2):
            for j,(freq,tau) in enumerate([(440,.034),(1467,.017),(3440,.009)]):
                decay=np.exp(-1/(48000*tau))
                y,self.z[ch,j]=lfilter([.12],[1,-2*decay*np.cos(2*np.pi*freq/48000),decay**2],
                                       drive[:,ch],zi=self.z[ch,j])
                out[:,ch]+=y/(j+1)
        return np.rint(np.tanh(out*8)*32767).astype('<i2')
