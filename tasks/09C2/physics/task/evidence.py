import json, time, wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import os
from .kernel import lib
import numpy as np

from scipy.signal import lfilter
from pxr import Gf,UsdGeom as U
from .scene import CUPS,HOME,BOWL
from .material import ROOM,ZONES

class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(92062);self.state=np.zeros((3,2))
    def packet(self,task,retain=True):
        b=task.b;count=2400;t=np.arange(count)/48000.;a=np.zeros((count,2))
        info=[]
        def emit(name,p,signal,energy):
            d=p-self.eye;pan=np.clip(np.dot(d,self.right)/max(.18,np.linalg.norm(d)),-.9,.9)
            gain=np.sqrt([.5*(1-pan),.5*(1+pan)])/max(.38,np.linalg.norm(d))
            a[:]+=signal[:,None]*gain;info.append([name,p,energy])
        self.eye,self.right=task.camera.eye,task.camera.right
        if b.shear_w>0:
            noise=self.rng.normal(0,1,count)
            emit("wood_drag",task.xyz['Wood'],lfilter([.17],[1,-.83],noise)*.10*min(1.,np.sqrt(b.shear_w)),b.shear_w)
        if b.stream>0:
            emit("ingredient_flow",BOWL,lfilter([.09],[1,-.91],self.rng.normal(size=count))*.0007*b.stream,b.stream)
        impacts=[(e['xyz'],e['impulse_Ns'],e['after']) for e in b.events if e['impulse_Ns']>1.e-6]
        for pos,ns,surface in impacts:
            f=1160 if surface=='wire_rack' else 397 if 'paper' in surface else 780
            emit(surface,pos,min(.26,6*ns)*np.exp(-t*75)*(np.sin(2*np.pi*f*t)+.36*np.sin(2*np.pi*f*2.73*t)),ns)
        for key in ('Spoon','Wood','Blade','Tray0','Tray1'):
            impulse=task.impacts.get(key,0.)
            if impulse>.0004:
                f=610 if key=='Wood' else 1430
                emit(key,task.xyz[key],min(.2,impulse*1.8)*np.exp(-t*94)*np.sin(2*np.pi*f*t),impulse)
        energy=b.friction_J.sum()
        if energy>1e-9:
            rough=lfilter([.34,-.34],[1.,-.91],self.rng.normal(size=count))
            emit('steel_crumb_slide',b.knife,rough*min(.18,4.5*np.sqrt(energy)),energy)
        if b.flux>1e-6:
            emit('evaporation',np.mean(b.pos[:b.n],axis=0),self.rng.normal(size=count)*min(.032,b.flux*.35),b.flux)
        if b.snap_j>0:
            emit('fracture',task.xyz['Probe'],self.rng.normal(size=count)*np.exp(-t*221)*min(.45,100*b.snap_j),b.snap_j)
        # Friction at the real door hinge and flow through a hot cavity.
        speed=abs(task.velocity['Door'][3])
        if speed>.01:
            emit('hinge',task.xyz['Door'],lfilter([.16],[1,-.84],self.rng.normal(size=count))*min(.034,.007*speed),speed)
        draft=(b.oven-ROOM)*(.0013+.012*min(abs(task.angle['Door']),1.))
        if draft>.0001:
            emit('oven_draft',np.array([0.,.32,.50]),lfilter([.08],[1,-.92],self.rng.normal(size=count))*.009*draft,draft)
        # Free membrane modes persist across tick and window boundaries.
        for col in range(2):
            a[:,col],self.state[0,col:col+1]=lfilter([.35],[1.,-.65],a[:,col],zi=self.state[0,col:col+1])
        if not retain:return
        return np.rint(np.clip(a,-1,1)*32767).astype('<i2'),info
