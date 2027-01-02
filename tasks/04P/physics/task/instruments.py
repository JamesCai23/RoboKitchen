from time import monotonic_ns as now
from collections import defaultdict
from math import sqrt,tanh
import numpy as np
from . import scene as sc
from .physics import actor
class Audio:
    def __init__(self):
        self.tail=np.zeros((7200,2))
        t=np.arange(4800)/48000
        self.responses={}
        for name,(freq,loss) in {'pan':(728,36),'shelf':(395,45),'plastic':(474,72),'mat':(183,86)}.items():
            self.responses[name]=sum(a*np.sin(2*np.pi*t*freq*r)*np.exp(-t*loss*r**.48) for a,r in [(.7,1),(.32,2.14),(.16,3.66),(.09,5.2)])
        self.rng=np.random.default_rng(41673)
    def make(self,sub,plant):
        stride=2400//len(sub)
        for j,s in enumerate(sub):
            off=j*stride
            gains={}
            for pair,p,imp in s['audio']:
                if imp<.00012:continue
                kind='pan' if any(x.startswith('Pan') for x in pair) else 'shelf' if 'ColdShelf' in pair else 'mat' if 'Mat' in pair else 'plastic'
                pan=min(.92,max(.08,.5+p[0]))
                # A loaded but stationary support repeatedly redistributes
                # forces between contacts. Weight those small impulses by
                # relative motion. Large shocks can still propagate through
                # a nearly stationary box into its weighing pan.
                a,b=(s['v'][plant.index[k]] if k in plant.index else (0.,0.,0.) for k in pair)
                speed2=sum((x-y)**2 for x,y in zip(a,b))
                excitation=speed2/.015**2+(imp/.006)**2
                amplitude=tanh(imp*48)*.65*excitation/(1.+excitation)
                g=gains.setdefault(kind,[0.,0.])
                g[0]+=sqrt(1-pan)*amplitude;g[1]+=sqrt(pan)*amplitude
            for kind,gain in gains.items():
                self.tail[off:off+4800]+=self.responses[kind][:,None]*gain
            for k,other,factor in [('Cloth','Mat',.12),('Knife','Mat',.07)]:
                load=s['loads_N'].get('/'.join(sorted((k,other))),0.)
                speed=np.linalg.norm(s['v'][plant.index[k]][:2])
                self.tail[off:off+stride]+=self.rng.normal(size=(stride,1))*min(.12,load*speed*factor)*np.array([.72,.61])
            work=sum(load*advance for _,_,load,depth,advance in s.get('blade_contact',()))
            if work>0:
                x=s['p'][plant.index['Knife']][0];pan=min(.92,max(.08,.5+x))
                excitation=self.rng.standard_normal(stride+2)
                fibre=np.convolve(excitation,[.16,.38,-.54],mode='valid')
                self.tail[off:off+stride]+=min(.038,.61*sqrt(work))*fibre[:,None]*[sqrt(1-pan),sqrt(pan)]
        out=np.rint(np.tanh(self.tail[:2400])*32767).astype('<i2')
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        return out
