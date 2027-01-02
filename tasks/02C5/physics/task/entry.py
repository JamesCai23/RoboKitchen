import os,time,sys,wave,json,traceback
from pathlib import Path
import numpy as np
from .process import *
from .support import STONE,PANEL
clock=time.monotonic
views={
 'coldbath':(H+[0,-.128,.048],.632,55),
 'receiver':(S+[0,.044,.035],.386,54),
 'bypass':(S+[0,0,-.022],.443,13),
 'direct':(G+[.027,0,.136],.305,16),
 'jarSurface':(G+[0,0,.076],.136,63),
 'chips':(Z+[0,-.01,.042],.178,3),
 'grains':(H+[0,0,.079],.243,21),
 'pats':(H+[.017,0,.093],.279,17),
 'landed':(H+[0,0,.031],.22,67),
 'outlet':(E+[0,0,.098],.224,14),
 'rackEgg':([.699,-.195,.918],.219,29),
 'rackL0':([.702,-.560,.921],.226,31),
 'rackL1':([.702,-.427,.919],.232,30),
 'rackAll':([.704,-.376,.916],.567,52),
 'dry':(H+[0,0,.042],.251,54),
 'wide':([-.015,-.395,1.003],1.61,47), 'prep':([.202,-.39,1.022],.61,60),
 'empty':([-.602,-.436,.96],.55,51),'rasp':(Z+[0,0,.077],.249,34),'cut':(J+[0,0,.185],.203,21),
 'faces':(J+[0,0,.187],.202,-24),'water':(H+[0,-.021,.005],.451,62),
 'jaw':(J+[0,0,.096],.229,23),
 'press':(J+[0,0,.076],.204,-7),'crack':(E+[0,-.01,.095],.24,23),'beat':(E+[0,0,.041],.21,46),
 'dose':(H+[0,0,.066],.338,42),'hot':(H+[0,0,.042],.30,48),'eggIn':(H+[0,0,.065],.35,50),
 'custard':(H+[0,0,.036],.289,54),'side':(H+[0,0,.019],.347,23),'bath':(H-[0,0,.017],.29,43),
 'sieve':(S+[0,0,.05],.29,29),'under':(S-[0,0,.01],.226,6),'mesh':(S+[0,0,.021],.191,57),
 'jar':(G+[0,0,.089],.29,16),'sample':(G+[0,0,.076],.205,30),'toast':(P+[0,0,.023],.191,56),
 'pour':(G+[.007,0,.110],.213,27),
 'clearance':(G+[.030,0,.103],.341,13),
 'transfer':([-.625,-.443,1.008],.465,33),
 'edge':(P+[.001,-.010,.034],.178,20),
 'service':([-.622,-.519,.947],.399,46)}
class Dynamics:
    def read(self):
        x=self.globalView.get_transforms()[self.ids];v=self.globalView.get_velocities()[self.ids]
        theta=np.arctan2(2*x[:,4]*x[:,6],1-2*x[:,4]**2)
        return np.column_stack((x[:,:3],theta)),np.column_stack((v[:,:3],v[:,4]))
    def advance(self,h):
        self.sim.simulate(h,self.t);self.sim.fetch_results();self.t+=h
    def tick(self,c):
        f=c.f;h=1/120;f.contacts=[];f.discharge=[];f.flow={};f.stress=0.;eff=[];f.slice.samples=[];f.clearances=[];f.impact={};f.sliceLoads=[];f.pressLoads=[]
        f.landings=[]
        for _ in range(6):
            X,V=self.read();p=dict(zip(keys,X));f.interact(p,dict(zip(keys,V)),h,c.scale)
            f.clearances.append(f.jarGap)
            F,t=c.forces(X,V,p,h);self.forces[self.ids]=F;self.torque[self.ids,1]=t
            eff.append(c.effort.copy())
            self.globalView.apply_forces_and_torques_at_position(self.forces,self.torque,None,self.ids,True)
            self.advance(h)
        X,V=self.read()
        if not np.isfinite(X).all() or np.max(abs(X))>5:raise ArithmeticError('lost fixture restraint')
        return X,V,np.stack(eff)
class Sound:
    def __init__(self):
        self.r=np.random.default_rng(8071);self.t=np.arange(2400)/48000;self.tail=np.zeros((2400,2))
    def pcm(self,f,p,v):
        a=self.tail.copy();self.tail*=0;power={}
        def emit(k,x,y):
            pan=cap((x+.85)/1.48);power[k]=float(np.mean(y*y))
            a[:,0]+=y*sqrt(1-pan);a[:,1]+=y*sqrt(pan)
        t=self.t;r=self.r
        # Per-tick dissipated work, transient shell, blade, press and utensil load
        for k,j in set((e[0],e[1]) for e in f.contacts):
            e=[x for x in f.contacts if x[0]==k and x[1]==j]
            impulse=sum(np.linalg.norm(x[2])*x[4] for x in e)
            speed=np.linalg.norm(v[k][:3])
            if j in ('Near','Far'):speed=np.linalg.norm(v[k][:3]-v[j][:3])
            fr=1250 if j=='Grate' else 419 if k in ('Whisk','Wood') else 2560
            if j=='quartz':
                # Use the approach velocity measured before the contact impulse.
                speed=max(max(x[5],x[6]) for x in e)
                fr=2950 if k.startswith('E') else 438
            if j=='Plate':
                # Do not turn the static tare into a sound source.
                speed=np.linalg.norm(v[k][:3]-v[j][:3])
                if speed<.00002:continue
                fr=350
            amp=min(.25,sqrt(impulse*speed)*.6)
            if j=='Bread':
                fr=625; amp*=.67
            noise=r.normal(size=2400);z=np.convolve(noise,np.ones(11 if fr<600 else 3),'same')
            y=amp*(.26*z+.33*np.sin(2*pi*fr*t)*np.exp(-t*130))
            emit(k+'_'+j,p[k][0],y)
        if f.sliceLoads:
            rind,pith,pulp=sum(e[3] for e in f.sliceLoads)
            emit('cut_fracture',p['Blade'][0],np.sqrt(rind)*.36*np.diff(r.normal(size=2401))+
                 np.sqrt(pith+pulp)*.071*np.convolve(r.normal(size=2400),np.ones(7),'same'))
        if f.boil>.01:
            y=r.normal(size=2400)*.002
            for _ in range(r.poisson(f.boil*.033)):
                dt=t-r.uniform(0,.046);fr=r.uniform(355,1120)
                y+=.023*np.sin(2*pi*dt*(fr+2400*dt))*np.exp(-np.maximum(dt,0)*200)*(dt>0)
            emit('bubbles',H[0],y*f.boil/64)
        if f.flow or f.stress>0:
            amp=cap((sum(f.flow.values())+f.stress)/10)
            noise=np.convolve(r.normal(size=2400),np.ones(24),'same')
            x=f.air[-1][1][0] if f.air else p.get(next(iter(f.flow),''),H)[0]
            emit('flow',x,amp*(.011*noise+.019*np.sin(2*pi*r.uniform(200,420)*t)))
        # Short early room return crossing the block boundary.
        a[691:]+=.15*a[:-691,::-1];self.tail[:691]=a[-691:,::-1]*.15
        return (np.clip(a,-.997,.997)*32767).astype('<i2'),power
