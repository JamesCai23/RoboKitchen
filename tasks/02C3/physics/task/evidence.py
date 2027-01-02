class Sound:
    def __init__(self):
        self.gen=np.random.default_rng(203)
        self.t=np.arange(2400)/48000.
        self.ring=np.zeros((2400,2))
        self.ceramic=np.zeros((2400,2))
        self.tail=np.sin(2*m.pi*879*(self.t+.05))*np.exp(-(self.t+.05)*69)
        self.resonance=[]
        for frequencies in ((879,1603,2840),(421,758,1213)):
            self.resonance.append(sum(.45*np.sin(self.t*2*m.pi*f)*np.exp(-self.t*69) for f in frequencies))
    def advance(self,c):
        # Advance event-driven resonances even through uncaptured intervals.
        self.ring*=m.exp(-.05*69)
        if c.bowl.active:return
        power=min(.52,c.impact*6.7+.009*c.drive_N)
        if power:
            mode=self.tail
            self.ring+=power*mode[:,None]*np.sqrt(A(1-c.d.p[0],1+c.d.p[0]))
    def tick(self,c):
        g=self.gen
        t=self.t
        def spatial(signal,x):
            pan=np.clip(x/.84,-.94,.94)
            return signal[:,None]*np.sqrt(np.array([1-pan,1+pan]))
        # Turbulent flow, random vapor bubble collapse, rasp, and excited damped utensil modes.
        b=max(0,c.bubble)
        steam=g.normal(0,1,t.shape)
        hiss=(steam-np.r_[0,steam[:-1]])*.02*m.sqrt(b)
        for at in g.uniform(0,.05,g.poisson(10*b)):
            u=t-at
            hiss+=.084*np.exp(-np.maximum(u,0)*g.uniform(330,780))*np.sin(g.uniform(11500,34900)*u)*(u>0)
        noise=g.normal(0,1,t.shape)
        liquid=(noise+np.r_[0,noise[:-1]])*.044*m.sqrt(c.flow/120)
        rasp=(noise-np.r_[0,noise[:-1]])*.035*m.sqrt(c.scrape)
        power=min(.52,c.impact*6.7+.009*c.drive_N+float(c.d.v@c.d.v)**.5*.005)
        modes=self.resonance[c.tool=='grip']
        src=c.d.p[0]
        signal=spatial(hiss,PAN[0] if c.frying or not c.potwater else POT[0])+spatial(liquid+rasp+power*modes,src)
        if c.bowl.active:
            # Impulse on the underside of the rim or foot excites the
            # damped bowl. Static weight contributes no repeated tones.
            signal=spatial(hiss,PAN[0])+self.ceramic
            self.ceramic.fill(0.)
            for when,impulse,x in c.bowl_hits:
                for f,d,a in [(628.,38.,2.5),(1532.,57.,3.1),(2737.,91.,1.3)]:
                    for shift,out in [(0.,signal),(.05,self.ceramic)]:
                        u=t+shift-when
                        out+=spatial(impulse*a*np.sin(2*m.pi*f*u)*np.exp(-d*np.maximum(0.,u))*(u>=0.),x)
            # Viscous surface loss and carriage travel produce low-level
            # broadband sound between pickup and landing.
            s=.012*m.sqrt(c.bowl.loss)+.002*np.linalg.norm(c.d.v)
            signal+=spatial((noise+np.r_[0,noise[:-1]])*s,c.bowl.p[0])
        signal+=self.ring
        self.advance(c)
        return np.clip(np.round(signal*31000),-32767,32767).astype('<i2')
