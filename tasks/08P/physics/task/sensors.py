class Sensors:
    def audio(self,k):
        # Flow noise radiated by impacting jets. Each new block uses fresh turbulence;
        # measured fracture work and lid impact energy excite damped body modes.
        n=2400;t=np.arange(n)/48000
        out=np.zeros((n,2))
        def add(source,position):
            direction=self.look-self.eye
            right=np.cross(direction,[0,0,1]);right/=np.linalg.norm(right)
            delta=position-self.eye;distance=np.linalg.norm(delta)
            pan=np.clip(delta@right/max(distance,.12),-.96,.96)
            out[:]+=source[:,None]*np.sqrt([(1-pan)/2,(1+pan)/2])/(.68+distance)
        for s,xy in enumerate((DIRTY,CLEAN)):
            if k.jet[s]<.04:continue
            noise=self.rng.normal(0,1,n)
            filtered=noise-.72*np.r_[self.last_noise[s],noise[:-1]]
            self.last_noise[s]=noise[-1]
            power=(k.jet[s]*1e-3)*9.81*(1.12-DECK)
            add(.095*np.sqrt(power)*filtered,xyz(xy,DECK))
        # Resolve the hiss of sliding wet tissue from measured incremental
        # fracture work. Use the same substep sample offsets as the impulses.
        for pos,interval,energy in k.scrape:
            first=int(round(n*interval/k.substeps))
            last=int(round(n*(interval+1)/k.substeps))
            source=np.zeros(n)
            source[first:last]=self.rng.normal(0.,.8*np.sqrt(energy),last-first)
            add(source,pos)
        for pos,energy,kind,onset in k.impacts:
            u=t-np.clip(onset,0,.0498)
            freq=(910 if kind=="lid" else 1740)
            ringing=np.exp(-np.maximum(0,u)*145)*np.sin(2*np.pi*freq*u)
            attack=self.rng.normal(0,1,n)*np.exp(-np.maximum(0,u)*570)
            add((u>=0)*(ringing+.54*attack)*min(.72,4*np.sqrt(energy)),pos)
        self.wav.writeframesraw((np.clip(out,-1,1)*32767).astype('<i2').tobytes())
        return time.monotonic_ns()
