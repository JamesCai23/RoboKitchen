"""Synchronized optical and acoustic observations. No detached sensor stage."""
from .mechanics import *
import wave,ctypes
from math import tau
class Audio:
    def __init__(self):
        self.i=0
        self.rng=np.random.default_rng(971)
        self.local=np.arange(2400)/48000.
        self.ring=np.zeros(3)
        self.phase=np.zeros(3)
    def tick(self,b,eye):
        a,friction,flow,steam,motor=b.noise
        t=self.local
        modes=V(237,641,1740) if b.actor in (b.tray,b.b['cutter']) else V(126,358,989)
        self.ring+=min(1,a*3.5)*V(.32,.21,.14)
        dry=np.zeros(2400)
        for j in range(3):
            dry+=self.ring[j]*np.sin(tau*modes[j]*t+self.phase[j])*np.exp(-t*(15+j*13))
            self.ring[j]*=exp(-.05*(15+j*13))
            self.phase[j]=(self.phase[j]+tau*modes[j]*.05)%tau
        nt=self.rng.standard_normal(2402)
        rough=nt[:2400]+.56*nt[1:2401]+.4*nt[2:]
        dry+=min(.13,friction*.86)*rough
        dry+=min(.11,steam*.15)*(nt[2:]-nt[1:-1])
        dry+=min(.19,flow*.32)*rough*(.6+.3*np.sin(2*pi*t*54))
        dry+=motor*(np.sin(tau*120*t)+.19*np.sin(tau*240*t))
        dx=b.source-eye[:3]
        pan=clamp(dx@eye[3:6]/max(300,np.linalg.norm(dx)),-.95,.95)
        stereo=np.stack([dry*sqrt(1-pan),dry*sqrt(1+pan)],1)
        stereo*=min(1,650/max(1,np.linalg.norm(dx)))
        self.i+=2400
        return np.rint(np.clip(stereo,-1,1)*32767).astype('<i2')
import os,time,json
from concurrent.futures import ThreadPoolExecutor
from collections import deque
