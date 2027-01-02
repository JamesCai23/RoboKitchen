class Capture:
    def audio(self,hits,snaps,vapor,sizzle,stir,k):
        n=2400;t=np.arange(n)/48000;out=np.zeros((n,2))
        def add(signal,p):
            pan=np.clip(np.dot(np.asarray(p)-self.eye,self.right)/max(.12,np.linalg.norm(p-self.eye)),-1,1)
            out[:,0]+=signal*np.sqrt((1-pan)/2);out[:,1]+=signal*np.sqrt((1+pan)/2)
        if k.cut_accum>0:
            rub=self.rng.normal(size=n)
            add(min(.26,1.6*np.sqrt(k.cut_accum))*(rub-np.convolve(rub,np.ones(22)/22,'same')),
                k.tools.xyz[k.ti['Blade']])
        if snaps:
            add(min(.6,.06*snaps)*self.rng.normal(size=n)*np.exp(-t*250),PAN)
        if getattr(k,'rim_event',None):
            import rim_sound
            rim_sound.ring(k,t,add)
        for pair,(imp,p) in hits.items():
            if pair==('Asset','Cover') and getattr(k,'rim_seated',False):continue
            if imp<.00015:continue
            pitch=710 if 'Cover' in pair else 1870 if 'Fork' in pair else 440
            speed=max([np.linalg.norm(k.tools.vel[k.ti[name]]) for name in pair if name in k.ti] or [0])
            amp=min(.38,imp*2.5)*min(1.,speed/.07)
            add(amp*np.exp(-t*115)*(np.sin(2*np.pi*pitch*t)+.32*np.sin(2*np.pi*pitch*2.61*t)),p)
        if vapor>0 or sizzle>0 or stir:
            noise=self.rng.normal(size=n);low=np.convolve(noise,np.ones(13)/13,'same')
            add(low*min(.28,.17*np.sqrt(vapor))+(noise-low)*min(.10,sizzle*.018+stir*.00015),PAN)
        # Wet food shear excites a muffled rustle at each dish. Silence
        # the source as soon as the slip energy goes to zero.
        for point,work in zip(PLATES,k.slip_J):
            if work>0.:
                friction=np.convolve(self.rng.normal(size=n),np.ones(9)/9,'same')
                add(min(.12,2.4*np.sqrt(work))*friction,point)
        fq=k.ti['Fork']
        drag=np.linalg.norm(k.tools.vel[fq])*np.linalg.norm(k.rods.fork_force+k.stick_force)
        if drag>0:
            rough=self.rng.normal(size=n)
            add(min(.16,6*drag)*np.convolve(rough,np.ones(6)/6,'same'),k.tools.xyz[fq])
        if k.impact_energy>0:
            # Broadband splash excited by the measured inelastic landing.
            noise=self.rng.normal(size=n)
            add(min(.21,.18*np.sqrt(k.impact_energy))*np.convolve(noise,np.ones(3)/3,'same'),
                np.r_[k.pan.impact_xy,k.pan.level])
        if k.air:
            add(min(.13,sum(p[1] for p in k.air)*.003)*self.rng.normal(size=n),PAN)
        # Vapour produces discrete decaying bubble tones as well as hiss.
        for _ in range(self.rng.poisson(min(12.,130*vapor))):
            a=t-self.rng.uniform(0,.045);u=np.maximum(0,a)
            f=self.rng.uniform(370,1250)
            add(.07*np.sin(2*np.pi*f*u*(1+5*u))*np.exp(-180*u),PAN+self.rng.uniform(-.08,.08,3))
        # Low-level microphone self-noise also measures quiet intervals.
        out+=self.rng.normal(0,2.8/32767,out.shape)
        if self.wav:self.wav.writeframesraw(np.int16(np.clip(out,-.98,.98)*32767).tobytes())
