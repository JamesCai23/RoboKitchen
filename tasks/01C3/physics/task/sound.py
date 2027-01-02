"""Low-order, position-dependent contact and flash evaporation acoustics."""
import numpy as np
from scipy.signal import lfilter

RATE=48000
FRAMES=2400

class ExposureAudio:
    """One chronological event list owned by one solved control.

    The true RNG and the ongoing PCM tail remain exclusively on Ears.
    Deferred synthesis is joined before state logging or another control.
    """
    def __init__(self):
        self.contacts=[]
        self.steam_inputs=[]
    def impact(self,work,tool,x,offset=0):
        self.contacts.append((True,(work,tool,x,offset)))
    def friction(self,work,tool,x):
        self.contacts.append((False,(work,tool,x)))
    def render(self,ears):
        for impact,args in self.contacts:
            (ears.impact if impact else ears.friction)(*args)
        sources={}
        for name,kg,x in self.steam_inputs:
            event=ears.steam(kg,x)
            if event is not None:sources[name]=event
        return ears.read(),sources

class Ears:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.tail=np.zeros((FRAMES*3,2))
        self.clipped=0
        self.mode_time=np.arange(FRAMES*2-32)/RATE
        self.decay_cache={.0012:np.exp(-self.mode_time/.0012)}

    def spatial(self,wave,x_m,onset=0):
        pan=np.clip(x_m/1.2,-1,1)
        for ear,sign in enumerate((-1,1)):
            start=onset+int(round(14*(1-sign*pan)))
            self.tail[start:start+len(wave),ear]+=wave*np.sqrt(.5+.41*sign*pan)

    def impact(self,work,tool,x,offset=0):
        if work<=0:return
        # Resonance frequency and decay distinguish steel, board and paper.
        freq,decay={'knife':(1420,.019),'fork':(3120,.024),'pick':(762,.003),
                    'paper':(340,.007),'chopsticks':(1940,.009),'bowl':(2210,.018),
                    'skillet':(1040,.008),'pick_lip':(785,.004),
                    'plate':(2740,.023),'sieve':(3410,.008),
                    'mix_bowl':(2070,.018),'wash_bowl':(1995,.020),
                    'light_board':(510,.007),'board':(422,.009)}.get(tool,(475,.006))
        t=self.mode_time
        if decay not in self.decay_cache:self.decay_cache[decay]=np.exp(-t/decay)
        f=freq*self.rng.uniform(.97,1.03)
        mode=np.sin(6.283185*f*t)+.29*np.sin(6.283185*2.43*f*t)
        hit=self.rng.standard_normal(len(t))*.28*self.decay_cache[.0012]
        wave=(hit+mode*self.decay_cache[decay])*min(.112,np.sqrt(work)*17.5)
        self.spatial(wave,x,offset)

    def friction(self,work,tool,x):
        if work<=0:return
        noise=self.rng.normal(size=FRAMES)
        k={'paper':.53,'hand':.91,'rinse':.8,'water':.80,'sake':.73,'cake_flour':.94,
           'black_pepper':.54,'wash_potato_starch':.93,'salted_butter':.82,
           'olive_oil':.91,'garlic':.72,'washing':.77,'plate':.48}.get(tool,.66)
        wave=lfilter([1-k],[1,-k],noise)
        self.spatial(wave*min(.18,2.4*np.sqrt(work)),x)

    def steam(self,kg,x):
        # A stochastic train of individual vapour releases. A release has
        # nonnegative energy, random sub-frame onset and an interaural delay.
        if kg<=0:return
        n=self.rng.poisson(min(4200,kg/1.2e-8))
        if not n:return
        drive=np.zeros(FRAMES+64)
        onset=self.rng.integers(FRAMES,size=n)
        np.add.at(drive,onset,self.rng.normal(0,1,n)*self.rng.exponential(.027,n))
        hiss=lfilter([1,-.73],[1,-1.14,.57],drive)
        self.spatial(hiss,x)
        # Keep actual stochastic source timing. These measurements
        # consume no extra random draws or microphone samples.
        pan=float(np.clip(x/1.2,-1.,1.))
        first=int(onset.min())
        peak=float(.38*32767.*np.max(np.abs(hiss)))
        return dict(bursts=int(n),water_kg=float(kg),x_m=float(x),
                    first_pcm=[first+int(round(14*(1-sign*pan))) for sign in (-1,1)],
                    peak_before_sum_pcm=[peak*np.sqrt(.5+.41*sign*pan) for sign in (-1,1)])

    def read(self):
        block=self.tail[:FRAMES].copy()*.38
        self.tail[:-FRAMES]=self.tail[FRAMES:]
        self.tail[-FRAMES:]=0
        self.clipped+=int((np.abs(block)>1).sum())
        return np.rint(np.clip(block,-1,1)*32767).astype('<i2')
