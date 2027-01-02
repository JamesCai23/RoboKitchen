class Mic:
    """Impulse responses and forced broadband excitation, with persistent tails."""
    def __init__(self):
        self.rand=np.random.default_rng(705)
        self.t=np.arange(2400)/48000
        self.tail=np.zeros((2400,2))
        self.speed=0.
    def sample(self,b):
        r=self.rand;t=self.t
        a,knock,impact,water,rub,pour,hiss,x=b.audio
        speed=norm(b.v[b.act]) if b.act>=0 else 0.
        # unloading transient and continuous friction
        noise=r.normal(size=2400)
        fine=noise-np.roll(noise,1)*.64
        coarse=np.convolve(noise,np.ones(13)/6,mode='same')
        sig=(.12*sqrt(a)+.013*hiss+.092*rub)*fine+(.00085*water+.059*pour+.003*speed)*coarse
        if pour:sig+=.035*pour*np.sin((1050+22150*t)*2*pi*t)*np.exp(-t*58)
        out=self.tail.copy()
        self.tail.fill(0.)
        pan=np.clip(x*.46,-.85,.85)
        amp=np.sqrt(A([1-pan,1+pan]))
        for energy,hz,decay in ((knock,1680.,70.),(impact,407.,53.),(a*.094,3310.,144.)):
            if energy<=0:continue
            q=np.arange(4800)/48000
            env=np.exp(-decay*q)*min(.36,1.35*sqrt(energy))
            pulse=env*(np.sin(2*pi*hz*q)+.32*np.sin(2*pi*hz*1.47*q)+.22*r.normal(size=4800))
            if hz==407. and b.dish.hits and b.dish.hits[-1]['tick']==b.clock:
                # Anchor the plate impact to the within-substep crossing.
                delay=int(b.dish.hits[-1]['offset_s']*48000)
                pulse=np.pad(pulse,(delay,0))[:4800]
            sig+=pulse[:2400]
            self.tail+=pulse[2400:,None]*amp
        # independent microphone noise at measured digital silence floor
        out+=np.column_stack([sig,np.roll(sig,int(pan*23))])*amp+r.normal(0,.000037,(2400,2))
        return np.rint(np.clip(out,-.996,.996)*32767).astype('<i2')
