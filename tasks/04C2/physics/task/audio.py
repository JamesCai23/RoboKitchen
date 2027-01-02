"""Streaming energy-driven contact sound. 48 kHz, linear stereo microphones."""
from .model import *
from math import dist
FS=48000
SAMPLES=2400
TIMBRES={'lid':(1153,.124,.27),'tear':(1720,.013,.85),'crack':(3100,.031,.77),'whisk':(341,.034,.84),
            'glass':(1260,.24,.18),'impact':(232,.058,.44),'scrape':(681,.024,.81),
            'flow':(424,.019,.66),'mash':(164,.029,.77),'cut':(820,.017,.69),'sift':(3700,.016,.95)}

class Microphones:
    def __init__(self,library=None):
        self.rng=np.random.default_rng(SEED)
        self.tail=np.zeros((FS//3,2))
        self.time=np.arange(FS//4)/FS
        self.decay={k:np.exp(-6.91*self.time[:int(t60*FS)]/t60) for k,(_,t60,_) in TIMBRES.items()}
        self.mics=((1.32,-.17,1.405),(1.32,-.57,1.405))
        self.modes=None
        if library is not None:
            import ctypes as ct
            self.library=ct.CDLL(str(library))
            self.modes=self.library.acoustic_modes
            self.modes.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_double]*3
            self.modes.restype=None
    def emit(self,pos,at,signal):
        for ch,mic in enumerate(self.mics):
            d=dist(mic,pos)
            idx=int((at+d/343)*FS)
            self.tail[idx:idx+len(signal),ch]+=signal*(.62/d)
    def pulse(self,kind,e):
        f,t60,noise=TIMBRES[kind]
        decay=self.decay[kind]
        f*=self.rng.uniform(.99,1.01)
        burst=self.rng.normal(0,.75,len(decay))
        gain=min(.32,1.48*sqrt(e))
        if self.modes is not None:
            self.modes(burst.ctypes.data,decay.ctypes.data,len(decay),2*pi*f/FS,noise,gain)
            return burst
        u=2*pi*f*self.time[:len(decay)]
        modes=np.sin(u)+.42*np.sin(2.43*u)+.15*np.sin(4.15*u)
        return gain*decay*((1-noise)*modes+noise*burst)
    def rupture(self,kind,e,span):
        # Each substep releases a finite amount of fracture work into sliding
        # friction and separate fibre failures. Distribute over the contact duration.
        cut=kind=='cut'
        n=round(span*FS)
        slip=self.rng.normal(0.,1.,n+6)
        filtered=np.convolve(slip,[.045,.119,.201,.27,.201,.119,.045],'valid')
        band=filtered-.86*np.roll(filtered,3)
        w=(1.4 if cut else 1.95)*sqrt(e)
        signal=w*band
        fibres=min(16,self.rng.poisson(e*(353 if cut else 178)))
        if fibres:
            clicks=self.rng.uniform(size=fibres)
            clicks*=e*(.54 if cut else .78)/clicks.sum()
            grain=np.zeros(n+int(.02*FS))
            for energy in clicks:
                k=self.rng.integers(n)
                impulse=self.pulse(kind,energy)
                grain[k:k+len(impulse)]+=impulse
            grain[:n]+=signal*.56
            return grain*.65
        return signal*.64
    def sample(self,s):
        for evt in s.contacts:
            t,a,b,x,y,z,jn,jt,e,kind=evt
            if e>1e-10:
                signal=self.rupture(kind,e,s.h) if kind in ('cut','tear') else self.pulse(kind,e)
                self.emit((x,y,z),t,signal)
        for i,m in s.steam.items():
            if m>0:
                source=world(s.rounds[i].p)
                n=self.rng.normal(0,1,SAMPLES+1)
                self.emit(source,0,min(.041,3.1*sqrt(m))*np.diff(n))
                for j in range(min(18,self.rng.poisson(3.7e5*m))):
                    self.emit(source,self.rng.random()*.05,self.pulse('crack',m*48))
        if s.gas:
            n=self.rng.normal(0,1,SAMPLES+7)
            self.emit(world(xyz(PAN,.038)),0,np.convolve(n,np.ones(8)*.00094*s.gas,'valid'))
        result=np.rint(32767*np.tanh(self.tail[:SAMPLES])).astype('<i2')
        self.tail[:-SAMPLES]=self.tail[SAMPLES:]
        self.tail[-SAMPLES:]=0.
        return result
