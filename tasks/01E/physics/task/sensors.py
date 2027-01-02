class Sound:
    def __init__(self):
        self.tail=np.zeros((7200,2))
        self.old={}
        self.rng=np.random.default_rng(10105)
        from scipy.signal import butter
        self.filter=butter(2,[950,7300],btype='bandpass',fs=48000,output='sos');self.filter_state=np.zeros((2,2))
        t=np.arange(4800)/48000
        rng=np.random.default_rng(10105)
        self.modes={k:np.exp(-decay*t)*(np.sin(2*np.pi*f*t)+.31*np.sin(2*np.pi*f*2.32*t)+noise*rng.normal(size=t.shape)) for k,f,decay,noise in [('egg',1260,78,.10),('door',110,33,.13),('cloth',280,130,1.7),('food',430,100,.22),('fracture',2950,380,.85)]}
    def emit(self,rows):
        for j,row in enumerate(rows):
            impulses={}
            energy=row.get('gasket_loading_J',0.)
            if energy>1e-8:
                onset=j*(2400//len(rows))
                wave=self.modes['door']*min(.30,1.4*math.sqrt(energy))
                self.tail[onset:onset+len(wave)]+=wave[:,None]*np.sqrt([.89,.11])
            for _,energy,point in row['shell_breaks']:
                pan=np.clip((point[0]+1.6)/3.2,.08,.92)
                wave=self.modes['fracture']*min(.32,2.1*math.sqrt(energy))
                onset=j*(2400//len(rows))
                self.tail[onset:onset+len(wave)]+=wave[:,None]*np.sqrt([1-pan,pan])
            for c,d,J,closing_speed,x in row['acoustic']:
                pair=(c,d)
                jump=max(0.,J-self.old.get(pair,0.))
                impulses[pair]=J
                energy=.5*jump*closing_speed
                if energy<2e-6:continue
                materials=c+' '+d
                key='door' if 'fridge' in materials else 'egg' if 'socket' in materials else 'cloth' if any(k in materials for k in ('strap','sewn','sole')) else 'food'
                pan=np.clip((x+1.6)/3.2,.08,.92)
                amplitude=min(.26,math.sqrt(energy)*(1.15 if key=='door' else .83))
                wave=self.modes[key]*amplitude
                i=j*(2400//len(rows))
                self.tail[i:i+len(wave)]+=wave[:,None]*np.sqrt([1-pan,pan])
            self.old=impulses
        from scipy.signal import sosfilt
        env=np.repeat([min(.21,2.8*math.sqrt(r.get('cloth_work_J',0))) for r in rows],2400//len(rows))
        rustle,self.filter_state=sosfilt(self.filter,self.rng.standard_normal(2400)*env,zi=self.filter_state)
        self.tail[:2400]+=rustle[:,None]*np.array([.46,.79])
        pcm=np.rint(np.tanh(self.tail[:2400])*32767).astype('<i2').tobytes()
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        return pcm
