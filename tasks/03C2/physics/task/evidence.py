class Recorder:
    def sound(self):
        t=self.task;d=t.mat.sounds;n=2400
        # Independent stochastic sources excited by measured dissipated power,
        # propagated from their positions to the left/right microphone pair.
        sources=[('sizzle',PAN,5900.,.58),
            ('crackle',t.p[:8].mean(0),6700.,.75),
            ('steel_board',t.p[K['serrated']],2100.,.20),
            ('steel_plate',t.p[K['serrated']],3600.,.25),('steel',t.p[TURN],2850.,.14),('rub',t.p[TURN],1180.,.42),('whisk',BOWL,1450.,.11),
            ('return_drip',BOWL,1750.,.08),('wet_contact',BOWL,820.,.18),
            ('flow',PLATE if (t.mat.cream.sum()>0 or t.mat.airborne) else BOWL,1060.,.014),
            ('scrape',t.p[K['serrated']] if t.mat.blade_work else t.p[K['spreader']],2600.,.29),
            ('paper',PAPER,5800.,1.5),('fracture',BOWL,3100.,.16)]
        s=np.zeros((n,2));eye=self.recipe.listener
        for key,pos,hz,gain in sources:
            drive=d.get(key,0.)
            prev=self.last_audio.get(key,0.)
            if not drive and not prev:continue
            amp=np.linspace(np.sqrt(max(prev,0)),np.sqrt(max(drive,0)),n)
            wn=self.rng.standard_normal(n);alpha=np.exp(-2*np.pi*hz/48000.)
            noise=lfilter([1-alpha],[1,-alpha],wn)*amp*gain
            if key=='steel':
                # Damped bending mode excited only by the contact load change.
                pole=.983
                noise=lfilter([.022],[1.,-2*pole*np.cos(2*np.pi*1320./48000),pole*pole],noise)
            if key in ('sizzle','crackle'):
                noise=lfilter([1.,-.71],[1.],noise)
            for ear in range(2):
                dist=np.linalg.norm(pos-(eye+xyz((ear-.5)*.16)))
                s[:,ear]+=noise/(1+2.3*dist)*(.90+.10*(1 if ear else -1)*np.tanh((pos[0]-eye[0])*4))
            self.last_audio[key]=drive
        pcm=np.rint(np.clip(s,-1,1)*32767).astype('<i2')
        if self.name:self.audio.writeframesraw(pcm.tobytes())
