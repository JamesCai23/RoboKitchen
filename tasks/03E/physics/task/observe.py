"""Fresh native optics and metric temperature, with measured stereo excitations."""
from .engine import *
from . import botany
from types import SimpleNamespace
import os,wave,re
W_PIX,H_PIX=1152,648
clock=time.monotonic_ns
class Stereo:
    def __init__(self):
        self.ears=np.array([[-.084,-.036,.403],[.084,-.036,.403]])
        self.pending=np.zeros((7200,2));self.rng=np.random.default_rng(3671)
    def step(self,events):
        for k,name,p,F,E,f in events:
            length=np.linalg.norm(p-self.ears,axis=1)
            t=np.arange(1810)/48000.
            soft=name in ('scrape','cut')
            f=f*(.929+.147*self.rng.random())
            pulse=self.rng.standard_normal(len(t))
            grain=np.convolve(pulse,np.ones(4)*.25,'same')if soft else pulse
            body=np.sin(2*pi*f*t)+.31*np.sin(2*pi*2.83*f*t)
            response=(.65*body+grain*(1.11 if soft else .44))*np.exp(-t*(185 if soft else 121.))*(1-np.exp(-t*6122.))
            gain=min(.149,.59*math.sqrt(E)+.004*F)
            for j,d in enumerate(length):
                start=round(k*200+48000*d/343.)
                self.pending[start:start+len(t),j]+=gain*response/(.3+1.77*d)
        pcm=np.rint(32767*np.tanh(self.pending[:2400])).astype('<i2')
        self.pending[:-2400]=self.pending[2400:];self.pending[-2400:]=0.
        return pcm
class Meter:
    strokes=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
    def __init__(self,s):
        self.shown={}
        self.bars={}
        # Fixed display hardware. Never rebuild topology or rebind a material
        # on a live scale update. Only the electrically lit segments change.
        for j in S:
            base=PATH+'/scale_'+j+'/reading'
            UsdGeom.Xform.Define(s,base)
            origin=np.array([.005,-.110,.02043])
            for i in range(4):
                x=(i-1.5)*.014
                for ch,(y,xx) in zip('abcdefg',((1,0),(.5,1),(-.5,1),(-1,0),(-.5,-1),(.5,-1),(0,0))):
                    l,w=(.0087,.00153) if xx==0 else (.00153,.0081)
                    m=solid(l,w,.00045,[.566,.953,.707],.00032)
                    m=affine(m,v=origin+[x+xx*.00445,y*.0092,0.])
                    self.bars[j,i,ch]=graphic(s,base+f'/digit{i}_{ch}',m,hidden=True).GetVisibilityAttr()
            dot=solid(.0018,.0018,.00045,[.56,.95,.70],.00036)
            graphic(s,base+'/dot',affine(dot,v=origin+[.014,-.008,0.]))
    def refresh(self,h):
        for j in S:
            g=h.net[j]
            token='----' if g is None else f'{min(9999,max(0,round(g*10))):04d}'
            if self.shown.get(j)==token:continue
            old=self.shown.get(j,'    ')
            for i,(last,c) in enumerate(zip(old,token)):
                if last==c:continue
                on=self.strokes[int(c)] if c.isdigit() else 'g'
                prev=self.strokes[int(last)] if last.isdigit() else ('g' if last=='-' else '')
                for ch in 'abcdefg':
                    if (ch in on)!=(ch in prev):
                        self.bars[j,i,ch].Set('inherited' if ch in on else 'invisible')
            self.shown[j]=token
