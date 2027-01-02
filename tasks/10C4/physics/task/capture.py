# Every mode starts from fresh ingredients. These are camera cues only.

class Mic:
    def __init__(self):
        self.rng=np.random.default_rng(4528)
        self.last=0.
    def generate(self,s,eye):
        t=np.arange(2400)/48000
        xy=np.zeros((2400,2))
        def noise():
            return self.rng.standard_normal(2400)
        def add(x,p):
            rel=p-eye
            pan=np.clip(rel[0]/max(.1,np.linalg.norm(rel)),-.92,.92)
            amp=.72/max(.48,np.linalg.norm(rel))
            shift=int(23*abs(pan))
            y=np.zeros_like(x)
            y[shift:]=x[:len(x)-shift]
            xy[:,0]+=amp*np.sqrt(.5-.5*pan)*(x if pan<=0 else y)
            xy[:,1]+=amp*np.sqrt(.5+.5*pan)*(x if pan>=0 else y)
        # Decay and resonant energy start at physical events. No source in silence.
        delta=abs(s.contact-self.last)
        impulse=min(1.,delta*.09)
        self.last=s.contact
        # Actual PhysX angular travel since the previous 20 Hz control,
        # including controls without a camera exposure.
        for k,x in enumerate([1.171,1.305]):
            step=abs(s.dial_delta[k])
            if step>.001:
                click=(.185*np.sin(t*2*pi*1630)+.09*np.sin(t*2*pi*3711)+.04*noise())
                add(min(1.,step*4.)*click*np.exp(-t*127),A([x,.071,.952]))
        ring=np.exp(-t*85)*(.14*np.sin(2*pi*831*t)+.08*np.sin(2*pi*2623*t))
        scrape=min(.069,.013*np.sqrt(s.power))*(noise()+.33*np.diff(noise(),prepend=0))
        add(impulse*ring+scrape,s.tool)
        add(noise()*np.sqrt(s.flow)*.067,s.spout.lip if s.action=='pour' else s.tool)
        if s.action=='pour' and s.spout.delivered>0:
            add(noise()*.067*np.sqrt(s.spout.delivered),s.spout.strike)
        if s.millImpact>0:
            add(min(.29,s.millImpact*2.)*np.sin(2*pi*396*t)*np.exp(-71*t),s.mill)
        add((noise()*.018+np.sin((t+s.tick/20)*2*pi*72)*.007)*s.knob[0],HOT)
        add(noise()*(.007*s.knob[1]+.077*np.sqrt(s.evapRate)),POT)
        oil=noise()
        pops=self.rng.random(2400)<s.sizzle*.34
        add(np.sqrt(s.sizzle)*(.147*np.diff(oil,prepend=0)+pops*oil*.69),s.pan)
        if s.insert.J>0:
            # Impulse against the steel and hot fat, before visible browning.
            level=min(1.,s.insert.J/.048)
            add(level*(noise()*.081+.053*np.sin(2*pi*691*t))*np.exp(-t*54),s.pan)
        if s.insert.sliding>0:
            add(.34*noise()*min(.10,np.sqrt(s.insert.sliding)),s.insert.lip)
        if s.p.fork.stats[1] and s.action=='twist':
            add(noise()*.024*min(1.,np.sqrt(abs(s.p.fork.stats[1]))*3),s.tool)
        if s.film.hit>0:
            add(noise()*.019*np.sqrt(s.film.hit),s.pan)
        if s.water_impact>0:
            add(noise()*.027*np.sqrt(s.water_impact),s.water_xyz)
        if s.p.band.any():
            add(noise()*.019*min(s.p.load[0],1.)*(.45+s.p.h),s.tool)
        return np.asarray(np.clip(xy*28000,-32768,32767),'<i2')
