class Sound:
    def __init__(self):
        from scipy.signal import butter
        self.rng=np.random.default_rng(2026);self.filters={
            k:butter(2,band,btype='bandpass',fs=48000,output='sos')
            for k,band in [('lip',(1200,8200)),('a',(610,5100)),('b',(380,3600))]}
        self.zi={k:np.zeros((len(f),2)) for k,f in self.filters.items()};self.tail=np.zeros((14400,2))
        self.prev={};t=np.arange(12000)/48000.
        self.modes={k:sum(w*np.sin(2*pi*t*f*mult)*np.exp(-t*(decay+13*j)) for j,(w,mult) in enumerate(((.46,1),(.28,1.71),(.18,2.73),(.08,4.30)))) for k,f,decay in [('la',682,28),('lb',552,24),('ia',934,40),('ib',817,38),('jug',1280,41)]}
    def tick(self,sub,L):
        from scipy.signal import sosfilt
        sample=2400//SUB
        for j,row in enumerate(sub):
            impulses={};moments={}
            for e in row['contacts']:
                for k in self.modes:
                    if PATH[k] in e[:2]:
                        pair=(k,*sorted(e[:2]))
                        impulse=math.hypot(*e[6])
                        impulses[pair]=impulses.get(pair,0.)+impulse
                        moments[pair]=moments.get(pair,0.)+impulse*e[4][0]
            for pair,impulse in impulses.items():
                k=pair[0];rise=max(0,impulse-self.prev.get(pair,0.)-.0015)
                if rise:
                    pan=np.clip(.5+.66*moments[pair]/impulse,.06,.94)
                    sound=self.modes[k][:,None]*np.sqrt([1-pan,pan])*min(.50,7.5*rise)
                    self.tail[j*sample:j*sample+len(sound)]+=sound
            self.prev=impulses
        mix=self.tail[:2400].copy();self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        # The lip moves with the jug. Each landing reservoir radiates from its
        # own position and has a different band of splash/bubble resonances.
        for key,filt in self.filters.items():
            if key=='lip':
                env=[.0022*np.sqrt(r['pour']) for r in sub]
                position='outlet_m';body='jug'
            else:
                env=[.045*np.sqrt(r['impact'][key]) for r in sub]
                position='landing_m';body=key
            noise,self.zi[key]=sosfilt(filt,self.rng.normal(size=2400)*np.repeat(env,sample),zi=self.zi[key])
            x=[r[position][0] if r[position] is not None else L.P[body][0] for r in sub]
            pan=np.repeat(np.clip(.5+.65*np.array(x),.08,.92),sample)
            mix+=noise[:,None]*np.sqrt(np.column_stack((1-pan,pan)))
        return np.rint(np.tanh(mix)*32765).astype('<i2').tobytes()
