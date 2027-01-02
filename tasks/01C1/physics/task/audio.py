"""Damped transients, filtered flow noise and a separated microphone pair."""
import numpy as np
class Ear:
 def __init__(self):
    self.g=np.random.default_rng(395);self.pending=np.zeros((5000,2));self.phase=0
 def packet(self,r):
    f=r.s[40:];t=np.arange(2400)/48000.
    def radiate(x,a,y):
        if not a>1e-11:return
        for i in range(2):
            d=np.sqrt(.38**2+(.39+.18*i-x)**2)
            sample=int(round(48000*d/343))
            self.pending[sample:sample+2400,i]+=y*a*.45/d
    def hit(x,a,freq,decay):
        wave=np.sum([np.sin(2*np.pi*freq*k*t)*np.exp(-decay*k*t)/k for k in (1.,1.77,3.61)],0)
        radiate(x,a,wave)
    def hiss(x,a,coef):
        if a>1e-11:
            u=self.g.normal(size=2400)
            radiate(x,a,np.convolve(u,coef,mode='same'))
    hit(.5,min(.31,f[0]*16.),1970,107)
    hiss(.5,min(.135,f[0]*6),[.6,-.37])
    hit(.41,min(.096,f[1]*1.45),370,58)
    hiss(.5,min(.042,1.8*f[2]),[.52,.24,-.18])
    hit(.5,min(.062,f[2]*1.7),1490.,94.)
    hit(r.b[0,0],min(.06,f[3]*1.25),434,71)
    hiss(r.b[0,0],min(.063,5*f[4]+f[11]*21),[.18,.28,.57,.34])
    for j in range(3):
        hiss(r.b[j,0],min(.087,f[8+j]*2.6),[.47,.25,-.12,.11])
        hit(r.b[j,0],min(.064,f[8+j]*1.7),386+181*j,92)
    hiss(r.b[0,0],min(.015,f[19]*7200),[.47,-.09,.36])
    # Sliding friction is broadband and follows measured slip work.
    if f[21]>0:
        hiss(r.b[12,0],min(.019,.46*np.sqrt(f[21])),[.44,.25,.16,-.12])
    if f[23]>0:
        x=f[24]/f[23]
        level=min(.052,.96*np.sqrt(f[23]))
        hit(x,level,158.,108.)
        hiss(x,level*.65,np.hanning(31)*.27)
    # Adhesion dissipates the pepper grains' kinetic energy relative
    # to the struck curd. Radiate a short, low amplitude granular tick.
    if f[28]>0:
        level=min(.026,2.5*np.sqrt(f[28]))
        hit(.425,level,1280.,270.)
        hiss(.425,level*.36,[.57,-.23,.13])
    hiss(0.,r.gas[r.tick]*.003,[.54,.31,.17])
    out=np.rint(np.tanh(self.pending[:2400])*32760).astype('<i2')
    self.pending[:2600]=self.pending[2400:];self.pending[2600:]=0
    return out
