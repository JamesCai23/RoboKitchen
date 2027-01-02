"""Per-substep acoustic excitations integrated into 2400 stereo sample frames."""
import math
import numpy as np
from scipy.signal import butter,sosfilt
from .spec import *
from . import _wash

MICS=np.array([[.35,.26,1.20],[.35,.06,1.20]])
SPEED=331.3+.606*ROOM

class Sound:
    def __init__(self):
        self.gen=np.random.default_rng(5005)
        self.tail=np.zeros((12000,2))
        self.filters=[butter(2,b,fs=48000,btype='bandpass',output='sos') for b in [(850,7800),(280,4200),(70,820)]]
        self.state=[np.zeros((s.shape[0],2)) for s in self.filters]
        self.modes=[]
        t=np.arange(9600)/48000
        for i,f in enumerate([2230,2060,930,872,990,952,490,462,1240,210,1390,830,5810,5590]):
            self.modes.append(sum(amp*np.sin(2*pi*mult*f*t)*np.exp(-t*(decay+8*j)) for j,(amp,mult,decay) in enumerate([(.54,1.,26),(.28,1.84,40),(.13,3.12,58)])))
        self.snap=(.52*np.sin(2*pi*1470*t)+.31*np.sin(2*pi*3240*t)+.13*np.sin(2*pi*5170*t))*np.exp(-t*155.)
        self.wet_decay=np.exp(-np.arange(960)/(48000*.0078))
        self.j=np.zeros(len(ALL));self.latch=False;self.opened=False
        self.bodies={'/World/'+name:i for i,name in enumerate(ALL)}
    def radiate(self,start,wave,point,gain):
        _wash.radiate(self.tail,MICS,start,wave,point,gain,SPEED)
    def tick(self,subs):
        block=2400//SUB
        bands=[]
        for j,sos in enumerate(self.filters):
            wave,self.state[j]=sosfilt(sos,self.gen.standard_normal(2400),zi=self.state[j])
            bands.append(wave)
        for j,r in enumerate(subs):
            impacts=np.maximum(0,r['J']-self.j-.002);self.j=r['J']
            start=j*block
            door=r['pose'][9]
            if abs(2*math.atan2(door[4],door[6]))>math.radians(5):self.opened=True
            if self.opened and r['latch'] and not self.latch:
                seal=[e for e in r['contacts'] if '/World/Strike/Seal' in e[:4]]
                if seal:
                    impulse=sum(math.hypot(*e[6]) for e in seal)
                    self.radiate(start,self.snap,np.asarray(seal[0][4]),min(.32,.68*impulse))
                    self.opened=False
            self.latch=r['latch']
            for event in r['fracture_events']:
                if 'fracture_work_J' in event:
                    amplitude=min(.48,math.sqrt(event['fracture_work_J'])*2.2)
                    self.radiate(start,self.modes[12+event['glass']],np.asarray(event['point']),amplitude)
            ringing=np.flatnonzero(impacts>.0006)
            strikes={}
            if len(ringing):
                for a,b,_,_,point,_,impulse,_ in r['contacts']:
                    strength=math.hypot(*impulse)
                    for actor in (a,b):
                        i=self.bodies.get(actor)
                        if i is not None and impacts[i]>.0006 and strength>strikes.get(i,(0.,None))[0]:
                            strikes[i]=(strength,point)
            for i,(_,point) in strikes.items():
                gain=min(.62,float(impacts[i])*3.9)
                mode=self.modes[i]
                self.radiate(start,mode,np.asarray(point),gain)
            for event in r['fluid_events']:
                if event[0]=='glass_impact':
                    point,impulse,fraction=event[4],math.hypot(*event[5]),event[6]
                elif event[0] in ('basin_floor','strainer_bar','mat_impact'):
                    point,impulse,fraction=event[2],event[4],event[5]
                else:continue
                if impulse<1.e-7:continue
                offset=(int(event[1])*71+j*block)%1360
                pulse=bands[1][offset:offset+960]*self.wet_decay
                self.radiate(start+int(fraction*block),pulse,np.asarray(point),min(.19,.30*math.sqrt(impulse)))
            for event in r.get('machine_water_events',()):
                if event[0] not in ('jet_contact','pan_impact'):continue
                _,serial,collider,point,ml,impulse,fraction=event
                strength=math.hypot(*impulse)
                if strength<1.e-7:continue
                offset=(serial*71+j*block)%1360
                pulse=bands[1][offset:offset+960]*self.wet_decay
                self.radiate(start+int(fraction*block),pulse,np.asarray(point),min(.16,.24*math.sqrt(strength)))
            for band,gain,source in ((bands[0],r['flow']*.00045,JET),(bands[2],r['pump']*.0013,ARM)):
                if gain:self.radiate(start,band[start:start+block],source,gain)
        signal=self.tail[:2400].copy()
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0.
        pcm=np.rint(np.tanh(signal)*32767).astype('<i2')
        return pcm.tobytes()
