class Microphone:
    def __init__(self):
        self.rng=np.random.default_rng(1005);self.memory=np.zeros(2)
        self.prev=0.;self.power=0.;self.osc=0.;self.fan_hz=0.
        # Within-block time coordinate and decay factors only. Sinusoids,
        # stochastic excitation, loads and filter memory stay on live time.
        samples=np.arange(2400)
        self.sec=samples/48000
        self.decay=np.exp(-samples/250)
        self.fan_decay=np.exp(-self.sec/.147)
        self.filter_b=np.array([.45,-.36,.075])
        self.filter_a=np.array([1.,-.71,.18])
    def sample(self,k,t):
        n=2400;clock=t+self.sec
        vibration=min(.23,.29*math.sqrt(max(0,k.shear)))
        flow=min(.15,.012*math.sqrt(max(0,k.flow)))
        hiss=.056*math.sqrt(max(0,k.boil))+.13*math.sqrt(k.sizzle)
        if k.action.name in ('released','expose_end'):hiss*=.12
        load=k.contactN;impact=min(.24,max(0,load-self.prev)*.035);self.prev=load
        a=k.action.name
        active=k.microwave_W>0
        drive=.05*np.sin(2*pi*120*clock)+.012*np.sin(2*pi*360*clock) if active else 0.
        impulse=impact*self.decay*np.sin(2*pi*1260*clock) if impact else 0.
        self.opened=self.power>0 and not active
        if active or self.fan_hz>.1 or self.opened:
            # Free-running fan rotor and the casing response to relay release.
            sec=self.sec
            target=43.*k.microwave_W/600.
            hz=target+(self.fan_hz-target)*self.fan_decay
            angle=self.osc+2*pi*np.cumsum(hz)/48000
            self.osc=angle[-1]%(2*pi)
            self.fan_hz=float(hz[-1])
            drive+=.013*(hz/43.)**2*(np.sin(5*angle)+.31*np.sin(11*angle))
            if self.opened:
                impulse+=self.power/600.*(.18*np.exp(-sec/.0063)*np.sin(2*pi*1830*sec)
                                         +.07*np.exp(-sec/.014)*np.sin(2*pi*594*sec))
        self.power=k.microwave_W
        noise=self.rng.normal(0,1,n)
        friction, self.memory=lfilter(self.filter_b,self.filter_a,noise,zi=self.memory)
        if a in NAMES:
            flow=min(.10,.009*math.sqrt(k.flow)+.015*math.sqrt(k.scatter.hit_rate))
            flow=flow*(.35+2.4*(noise>1.66))
        elif a in DOSES or k.liquid.flight or k.liquid.contacts:
            # 200 samples per 1/240 s hydraulic step. Separate quiet valve
            # flow and lip noise from dissipation at the actual impact.
            fill,out,hit,power=np.repeat(np.array(k.liquid.samples),200,axis=0).T
            flow=.0024*np.sqrt(fill)+.004*np.sqrt(out)+.24*np.sqrt(power)+.004*np.sqrt(hit)
        wet=.034*min(1.,np.linalg.norm(k.v[TONG])*.8)*float(k.touch)
        source=k.p[PEEL if a=='peel' else KNIFE if a in ('trim','length_cut','halve') else DISH if active or a=="drain" else SPOON if a in DOSES else k.tool_id]
        pan=np.clip((source[0]-.89)*.78,-.8,.8)
        signal=drive+impulse+friction*(vibration+flow+hiss+wet)
        stereo=np.c_[signal*np.sqrt((1-pan)/2),signal*np.sqrt((1+pan)/2)]
        return np.asarray(np.clip(stereo,-.99,.99)*32767,dtype='<i2')

# Half-open intervals on the original 20 Hz action schedule. Some windows
# bridge action boundaries, especially power off, seam closing and return.
def plan():
    pass
