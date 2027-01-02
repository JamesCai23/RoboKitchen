"""Contact-driven synthesis. Gain is fixed across cases and channels."""
import numpy as np
from .solver import PAN,SLIP,RUB,TOUCH,TOOLJ,VX,VZ,DECK,PAN_T
class Audio:
    def __init__(self,k,eye,width):
        self.rng=np.random.default_rng(803)
        self.eye=eye;self.width=width;self.prev={p:imp for p,(imp,_) in k.hits.items()}
        self.t=np.arange(2400)/48000
    def sample(self,k):
        events=list(k.signal);b=k.b;n=2400;s=np.zeros((n,2))
        def stereo(pos):
            x=np.clip((pos[0]-self.eye[0])/max(.16,self.width),-.88,.88)
            return np.sqrt([(.98-x)/2,(.98+x)/2])
        now={}
        for pair,(imp,p) in k.hits.items():
            now[pair]=imp;di=max(0.,imp-self.prev.get(pair,0.))
            if di>.00025:events.append((p,min(.28,di*.76),'impact'))
        self.prev=now
        for p,a,kind in events:
            freq={'impact':850.,'flow':390.,'fracture':2320.}[kind]
            delay=self.rng.integers(0,190);t=self.t[delay:]-self.t[delay]
            v=a*np.exp(-t*(92 if kind=='impact' else 138))*(.56*np.sin(6.283*freq*t)+.24*self.rng.normal(size=len(t)))
            s[delay:]+=v[:,None]*stereo(p)
        steam=float(k.h[b[:,PAN_T]>0,9].sum())
        if steam>0:s+=self.rng.normal(size=(n,1))*min(.083,steam*530)*stereo(PAN)
        for d in b[(b[:,SLIP]+b[:,RUB])>1e-7]:
            noise=self.rng.normal(size=n)
            s+=min(.061,.31*np.sqrt(d[SLIP]+d[RUB]))*(noise-.56*np.roll(noise,1))[:,None]*stereo(d)
        pcm=np.rint(26000*np.tanh(.84*s)).astype('<i2')
        return pcm,dict(samples=n,peak=int(np.abs(pcm).max()),rms=float(np.mean(pcm.astype(float)**2)**.5),
            hard_clipped=int((np.abs(pcm.astype(int))>=32767).sum()),events=len(events),evaporation_kg_s=steam,
            scrape_J=float(b[:,RUB].sum()),slip_J=float(b[:,SLIP].sum()))
