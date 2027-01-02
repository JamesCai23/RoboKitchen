# Fixed pixel centres only. Use live depth, pose and projection on every call.

class Sound:
    def __init__(self):
        self.previous_vel=None;self.previous_mass=0.;self.rng=np.random.default_rng(2303);self.last=0.;self.lid_age=1.;self.lid_amp=0.;self.phase=0.;self.state=np.zeros(2);self.tail=0.;self.n=0
    def block(self,f,m):
        n=2400;t=np.arange(n)/48000
        air=self.rng.standard_normal(n);high=np.diff(np.r_[self.last,air]);self.last=air[-1]
        bubbles=np.clip(f.evap_power/3/2800,0,1);fric=np.clip(f.scrape*.18,0,1)
        closure=m.closure_Ns/m.masses[m.lid]
        env=min(.55,6.5*f.impact+np.sqrt(f.crack_event)*8)
        impulse=(self.tail+env)*np.exp(-t*138);self.tail=impulse[-1]
        tone=np.sin(2*np.pi*1327*(self.n+t))+.38*np.sin(2*np.pi*2694*(self.n+t))
        y=impulse*(.36*tone+.09*air)+high*(.011*bubbles+.013*fric+.023*min(1,f.pour))
        # Stochastic bubble rupture count is proportional to measured evaporative power.
        count=self.rng.poisson(6*bubbles)
        # Use the positions of hot liquid and solids for stereo bubble sources.
        hot=f.on_pan & (f.juice|f.tom|f.aromatic|f.white) & (f.T>88)
        weight=f.mass[hot]*np.clip((f.T[hot]-88)/12,0,1)*np.where(f.juice[hot],.0019,.00040)
        locations=f.p[hot,1]
        bursts=np.zeros((n,2))
        for _ in range(count):
            start=self.rng.integers(0,n);tt=t[:n-start];freq=self.rng.uniform(300,1150)
            offset=self.rng.choice(locations,p=weight/weight.sum()) if weight.size else 0.
            pan=np.clip(offset/.3,-.75,.75)
            wavelet=.021*bubbles*np.exp(-tt*95)*np.sin(2*np.pi*freq*tt)
            bursts[start:]+=wavelet[:,None]*np.sqrt([(1-pan)/2,(1+pan)/2])
        # Load shedding and bread wetting excite short damped noise.
        # Couple impacts to the measured loss of downward velocity at rest.
        shed=sum(e.get('exit_g',0.) for e in f.events)
        wet=max(0.,f.dip_load-self.previous_mass);self.previous_mass=f.dip_load
        rigid=0.
        if self.previous_vel is not None:
            closing=np.maximum(0.,-self.previous_vel[:,2])-np.maximum(0.,-m.vel[:,2])
            near=(m.pos[:,2]<.02)&(m.vel[:,2]>=-.04)
            rigid=float((m.masses[near]*np.maximum(0,closing[near]-.06)).sum())
        self.previous_vel=m.vel.copy()
        level=min(.12,.00064*shed+wet*85+.055*f.normal_N+rigid*.48)
        if level:
            pos=m.body['Bread0'][0] if wet or f.normal_N else m.pos[m.spoon]
            x=np.clip(pos[1]/.35,-.8,.8)
            signal=level*np.exp(-t*85)*np.convolve(air,np.ones(10)*.28,'same')
            bursts+=signal[:,None]*np.sqrt([(1-x)/2,(1+x)/2])
        # Short coupled steel and glass modes decay continuously after
        # first contact. The onset sits inside the measured substep pair.
        def lid_modes(age):
            return np.exp(-age*43)*(np.sin(2*np.pi*1087*age)+.52*np.sin(2*np.pi*2361*age)+
                                    .27*np.sin(2*np.pi*3780*age))*self.lid_amp
        ring=lid_modes(self.lid_age+t)
        self.lid_age+=DT
        if m.closure_Ns:
            k=m.closure_sample
            self.lid_amp=min(.27,4.2*m.closure_Ns)
            ring[k:]+=lid_modes(t[:n-k])
            self.lid_age=(n-k)/48000
        pan_lid=np.clip(m.pos[m.lid,1]/.36,-.8,.8)
        bursts+=ring[:,None]*np.sqrt([(1-pan_lid)*.5,(1+pan_lid)*.5])
        self.n+=DT
        pan=float(np.clip(m.pos[m.spoon,1]/.5,-.75,.75)) if fric>.001 else 0.
        stereo=np.column_stack((y*np.sqrt((1-pan)/2),y*np.sqrt((1+pan)/2)))+bursts
        return (np.clip(stereo,-1,1)*32767).astype('<i2'),dict(rigid_impact_Ns=rigid,release_g=shed,uptake_g=1000*wet,dip_N=f.normal_N,impact_Ns=f.impact,evaporation_W=f.evap_power/3,scrape_N=f.scrape,
              crack_J=f.crack_event,lid_deceleration_m_s=closure,lid_closure_Ns=m.closure_Ns,lid_support_Ns=m.lid_support_Ns,lid_onset_sample=m.closure_sample,flow_kg_s=f.pour)
