class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(80137)
        self.tail=np.zeros(2400)
        self.delay=np.zeros((4,24))
        self.t=np.arange(4800)/48000
        self.latent=np.zeros(3)
        self.noise=np.zeros((3,2))

    def hear(self,s,cal):
        h=s.heat
        power=np.asarray(h.power)
        hot=np.array([h.bed,h.milk,h.water])
        water=np.array([s.mass['rice']['rice_water'],s.mass['poach']['milk'],s.mass['boil']['egg_water']])
        vap=np.maximum(0,(np.array([s.loss[l] for l in ('rice_water','milk','egg_water')])-self.latent)*20)
        self.latent+=vap*.05
        boil=np.sqrt(np.minimum(1.,vap*3.5))*np.clip((hot-74.)/25.,0.,1.)
        boil+=np.minimum(1.,power/400.)*np.clip((hot-78.)/22.,0.,1.)*(water>0)*.46
        if s.lid:boil[0]*=.36
        fry=min(1.,s.mass['rice']['onion']/60.)*min(1.,s.mass['rice']['vegetable_oil']/16.)*max(0.,min(1.,(h.bed-72)/28.))*(water[0]<2)
        motion=np.linalg.norm(s.hv) if s.motion else 0.
        waves=np.zeros((2400,2))
        pans=[]
        def radiate(k,x,pt):
            d=pt-cal['eye']
            distance=max(.12,np.linalg.norm(d))
            pan=np.clip(np.dot(d,cal['basis'][0])/distance,-.9,.9)
            pans.append(pan)
            delay=round(abs(pan)*23)
            z=np.concatenate([self.delay[k],x])
            self.delay[k]=x[-24:]
            y=z[24-delay:2424-delay]
            waves[:,0]+=(x if pan<=0 else y)*np.sqrt(1-pan)/(1.+.61*distance)
            waves[:,1]+=(y if pan<=0 else x)*np.sqrt(1+pan)/(1.+.61*distance)
        for i,k in enumerate(('rice','poach','boil')):
            n=np.r_[self.noise[i],self.rng.standard_normal(2400)]
            self.noise[i]=n[-2:]
            x=.0034*boil[i]*(n[2:]+.65*n[1:-1]+.34*n[:-2])
            if not i:x+=.013*fry*(n[2:]-.58*n[:-2])
            for _ in range(self.rng.poisson(boil[i]*6+(fry*12 if i==0 else 0))):
                o=int(self.rng.integers(1,2399))
                t=self.t[:2400-o]
                f=self.rng.uniform(350,1780)
                x[o:]+=.012*np.sin(6.283*f*t*(1+t*12))*np.exp(-245*t)
            radiate(i,x,s.center(k))
        scrape=min(1.,np.sqrt(s.scrape)*.75)
        jet=min(1.,abs(s.flow)/300)
        v=self.rng.standard_normal(2402)
        x=.000032*v[2:]+(.017*scrape+.011*jet)*(v[2:]-.31*v[:-2])
        x+=.0016*motion*(v[:-2]+v[1:-1]+v[2:])
        x+=self.tail
        self.tail*=0
        crack=s.pad_contact and s.pad_contact.get('fracture')
        contact=min(.30,s.shock*(.61 if s.tool=='cracker' else 2.3))
        onset=min(2200,s.hit_sub*200)
        if contact:
            f=3610 if crack else (605 if s.flow else 1670)
            t=self.t[:4800-onset]
            y=np.zeros(4800)
            for z in [f*.4,f,f*2.13]:
                y[onset:]+=contact*.34*np.sin(2*np.pi*z*t)*np.exp(-t*(90+z*.03))
            y[onset:]+=contact*.36*self.rng.standard_normal(len(t))*np.exp(-380*t)
            if crack:
                # Brittle shell releases accumulated compression over a
                # few milliseconds. The lighter stroke has no brittle burst.
                y[onset:]+=min(.16,np.sqrt(s.pad_contact['compression_J']))*self.rng.standard_normal(len(t))*np.exp(-645*t)
            x+=y[:2400]
            self.tail+=y[2400:]
        for _ in range(self.rng.poisson(14*jet+3*scrape)):
            o=int(self.rng.integers(1,2399))
            t=self.t[:2400-o]
            f=self.rng.uniform(300,2300)
            x[o:]+=(.012*jet+.014*scrape)*np.sin(6.283*f*t*(1+t*12))*np.exp(-210*t)
        radiate(3,x,s.hand if s.motion else s.center('dish'))
        pcm=np.clip(np.rint(waves*32767),-32767,32767).astype('<i2')
        return pcm,dict(impact_Ns=s.shock,impact_sample=onset if contact else None,scrape_W=s.scrape,
                        flow_g_s=s.flow,boil=boil,evaporation_g_s=vap,fry=fry,speed=motion,pan=pans,
                        rms=np.sqrt(np.mean(waves**2,axis=0)),peak=int(abs(pcm).max()))
