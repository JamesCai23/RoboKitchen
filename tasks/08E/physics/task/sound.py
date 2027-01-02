"""Continuous flow, loaded bristles and resonant board/dish seating at 48 kHz."""
import numpy as np
from scipy.signal import butter,sosfilt,lfilter
from station import PATH,NAMES,H,SUB
class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(808)
        self.filter=butter(2,[430,9400],fs=48000,btype='bandpass',output='sos')
        self.zi=np.zeros((len(self.filter),2,2))
        self.bristles=butter(2,[1350,11600],fs=48000,btype='bandpass',output='sos')
        self.bristle_state=np.zeros((len(self.bristles),2))
        self.water_state=np.zeros((2,2))
        self.tap_pan=np.array([[.92,.28],[.31,.90]])
        self.last=np.zeros(6);self.res=np.zeros((6,2))
        self.bands=[(510,.027),(635,.035),(1260,.010),(1470,.010),(1350,.065),(2290,.094)]
    def observation(self,plant,row):
        total=plant.material.normal_impulse
        impulse=np.maximum(0.,total-self.last-.005)
        self.last[:]=total
        drops=[]
        for event in row['transfers']:
            if event[0]=='landing':volume,point,speed,fraction=event[3:]
            elif event[0]=='dish splash':volume,point,speed,fraction=event[2:]
            else:continue
            energy=.5*volume*.001*speed**2
            drops.append((fraction,point[0],energy))
        return (plant.step_flow,plant.material.brush_power,float(plant.p[2,0]),impulse,plant.p[:6,0].copy(),drops)
    def render(self,events):
        count=2400//SUB
        flow_amp=np.zeros((2400,2));scrub_amp=np.zeros((2400,2))
        splash=np.zeros((2400,2));exc=np.zeros((6,2400))
        for j,(flow,work,x,imp,centres,drops) in enumerate(events):
            pan=float(np.clip((x+1.5)/2.6,.04,.96))
            flow_amp[j*count:(j+1)*count]=flow*.00072
            scrub_amp[j*count:(j+1)*count]=np.sqrt([1-pan,pan])*min(.18,.13*np.sqrt(work))
            exc[:,j*count]=np.tanh(4*imp)*.23
            for when,at,energy in drops:
                pixel=j*count+min(count-1,int(when*count))
                balance=float(np.clip((at+1.5)/2.6,.04,.96))
                splash[pixel]+=min(.16,2.7*np.sqrt(energy))*np.sqrt([1-balance,balance])
        water,self.zi=sosfilt(self.filter,self.rng.standard_normal((2400,2))*flow_amp,axis=0,zi=self.zi)
        scrub,self.bristle_state=sosfilt(self.bristles,self.rng.standard_normal(2400),zi=self.bristle_state)
        r=np.exp(-1/(48000*.008));angle=2*np.pi*1640/48000
        droplets,self.water_state=lfilter([np.sin(angle)],[1,-2*r*np.cos(angle),r*r],splash,axis=0,zi=self.water_state)
        pressure=water@self.tap_pan+scrub[:,None]*scrub_amp+droplets
        for i,(freq,decay) in enumerate(self.bands):
            r=np.exp(-1/(48000*decay));angle=2*np.pi*freq/48000
            y,self.res[i]=lfilter([np.sin(angle)],[1,-2*r*np.cos(angle),r*r],exc[i],zi=self.res[i])
            pan=float(np.clip((centres[i]+1.5)/2.6,.04,.96))
            pressure+=y[:,None]*np.sqrt([1-pan,pan])
        return np.rint(32767*np.tanh(pressure)).astype('<i2').tobytes()
