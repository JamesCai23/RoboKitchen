class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(SEED+27)
        self.filter=np.zeros(2)
        self.phase=0.; self.impact=0.; self.prev_work=0.
        self.prev_contact=np.zeros(len(NAMES+LEAVES))
        self.prev_fork=0.
    def block(self,e):
        n=2400
        # Fluid turbulence and contact radiation are synthesized from current
        # mechanical work, thermal boiling rate, liquid impact and displaced water.
        rng=self.rng
        delta=np.maximum(0,e.last_support-self.prev_contact)
        self.prev_contact=e.last_support.copy()
        # Transfer between the two shoulders and metal can occur at nearly
        # constant net support. Include that change of measured pair load.
        fork=e.bite_pairs[e.receivers.index('fork')]
        rise=float(delta.sum()+abs(fork-self.prev_fork))
        self.prev_fork=fork
        self.impact+=min(.36,max(0,rise-.002)*.2+e.splash*.32+e.dress.impact*.0008)
        t=np.arange(n)/48000
        scrape=np.sqrt(max(0,e.blade_power))*.044
        stir=np.sqrt(max(0,(e.dress.shear_J-self.prev_work)/DT))*.12
        self.prev_work=e.dress.shear_J
        bubbles=.018*np.sqrt(e.tissue.evap_rate)+.004*max(0,(e.tissue.hot-92)/8)*min(1,e.power/300)
        rngnoise=rng.normal(0,1,n)
        resonance=np.sin(2*np.pi*646*t+self.phase)+.32*np.sin(2*np.pi*1282*t+2*self.phase)
        signal=self.impact*np.exp(-t*69)*resonance
        self.impact*=np.exp(-DT*69)
        self.phase=(self.phase+2*np.pi*646*DT)%(2*np.pi)
        tex, self.filter=lfilter([.24,0,0],[1,-1.13,.43],rngnoise,zi=self.filter)
        flow=min(.08,.00075*e.dress.flow+.00035*e.dress.impact)+min(.11,e.splash*.28)
        signal+=(bubbles+stir+flow)*tex+scrape*np.diff(rngnoise,prepend=rngnoise[0])
        # Separate acoustic sources are panned with the scene's counter x axis.
        pan=float(np.clip(.50+.42*(e.focus[0]-.1),.08,.92))
        stereo=np.c_[signal*np.sqrt(1-pan),signal*np.sqrt(pan)]
        return np.rint(np.clip(stereo,-.98,.98)*32767).astype('<i2')
