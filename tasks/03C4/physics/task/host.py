def support(contacts,a,b):
    return contacts.get('|'.join(sorted([a,b])),{}).get('N',0.)

class Host(Bench):
    dial_bias_deg=1.0  # measured residual stiction of the CPU knob
    def init_kitchen(self,recorder):
        self.appliance=Appliance()
        from .granary import lots
        self.store={name:lots(name) for name in ('salt','black_pepper')}
        self.kitchen=Kitchen()
        self.start_dose=dict(**self.kitchen.available,juice=float(self.kitchen.lemon_water.sum()))
        from .boiling import Boiling
        self.boiling=Boiling(self.kitchen)
        self.sound=Sound(listener=(-.22,-.65,1.38))
        self.sink=recorder
        self.focus='prep'
        self.pending=[]
        self.hold=None
        self.hand=None
        self.parcel=None
        self.plunger=np.zeros((4,2))
        self.juice=Juice()
        self.film=Film()
        from .objects import brush
        tufts=brush()['bristles'].xyz
        self.front=tool_matrix('brush')@tufts[tufts[:,1].argmax()]
        self.rim_local=None
        self.rim_reading=None
        self.events=[]
        self.snap=[]
        self.missed={}
        self.last={}
        self.impact_mass={key:row[2]for key,row in self.start.items()}
        self.impact_mass.update(OvenDoor=9.21,Dial3=.106)
        self.temperature={k:(41.-int(k[-1])+1 if k.startswith('broccoli') else 21.) for k in KEYS+['rack','serve','prep','Dial3','OvenDoor']}
        self.face_pressure=0.
        self.burn_s=0.
        self.clock_scale=1
        self.material_ticks=0
        self.dissipated=0.
        self.material_losses={}
        self.lastheat=0.
        self.assist_data={}
        self.current_action=None
        self.energy=0.
        self.tick=0
        self.substeps=0
        self.t0=None
        if self.sink is not None:self.sink.start(self)
    def local(self,k,p):
        return self.R(k).T@(p-self.get(k))
    def world(self,k,p):
        return self.R(k)@p+self.get(k)
    def collect(self,e,local=None,at=None):
        if e is not None:
            if local:e=replace(e,xyz_m=tuple(self.world(local,e.xyz_m)))
            self.pending.append((self.d.time if at is None else at,e))
    @staticmethod
    def rigid_impact(a,b,reading,prev,now,mass):
        # A persistent support reaction carries weight. Only the onset of
        # contact can excite the rigid impact mode. Bristle/tine motion,
        # squeeze and particles use their own continuous work witnesses.
        impulse=reading['N']*.05
        if impulse<=.000065:return None
        point=reading['center_m']
        def prior(key):
            if key not in prev or key not in now:return point
            # Map the pressure centre to each body's preceding transform.
            # This includes rotation of the real off-centre contact patch.
            def rotate(q,v,sign):
                w,x,y,z=q
                i,j,k=v
                a,b,c=(y*k-z*j,z*i-x*k,x*j-y*i)
                return (i+2*(sign*w*a+y*c-z*b),j+2*(sign*w*b+z*a-x*c),k+2*(sign*w*c+x*b-y*a))
            current=now[key]
            local=rotate(current['q'],[x-y for x,y in zip(point,current['position'])],-1)
            at=rotate(prev[key]['q'],local,1)
            return [x+y for x,y in zip(prev[key]['position'],at)]
        u,v=prior(a),prior(b)
        speed=sum((x-y)**2 for x,y in zip(u,v))**.5/.05
        inv=(1./mass[a]if a in mass else 0.)+(1./mass[b]if b in mass else 0.)
        if not inv or speed<=0:return None
        # Upper bounds from momentum and available relative kinetic energy.
        impulse=min(impulse,2.*speed/inv)
        if impulse<=.000065:return None
        work=.5*speed*min(impulse,speed/inv)
        return Contact((a,b),tuple(point),min(reading['N'],32.),0.,0.,impulse,work)
    def observe(self):
        self.tick+=1
        packet=self.logs[-1]
        contacts=packet['contacts']
        k=self.kitchen
        power,opening,controls=self.appliance.measure(self.d,k.oven_C)
        rack=support(contacts,'dish','rack')
        seats=[support(contacts,'dish',name) for name in NAMES]
        # Validation only: accelerate unattended closed-oven heat transfer.
        # Sample the thermostat anew for each finite-volume substep, always
        # from live mechanics. All manipulation and captured time stays at 1x.
        n=self.clock_scale
        if n!=1 and (self.current_action or self.parcel or self.hold or self.rim_local is not None
                     or self.appliance.commands['door'] is not None or opening>.02):
            raise RuntimeError('concurrent activity in passive cooking interval')
        for sub in range(n):
            if sub:power,opening,controls=self.appliance.measure(self.d,k.oven_C)
            k.thermal(.05,power,opening,rack,seats)
            packet["contact_vapor"]=self.boiling.step(self,seats,.05)
        # All cell writes and tine responses for this tick are complete.
        # Let workers interpolate while ceramic flow and acoustics advance.
        # Neither writes tissue fields. before_exposure joins before any USD edit.
        if getattr(self,'sync',False) and hasattr(self.sink,'due') and self.sink.due(self.tick):
            self.sink.fields.start_mapping(self)
        self.material_ticks+=n
        self.film.step(self,seats,.05)
        if rack>1:self.burn_s+=.05*n
        packet['material_ticks']=self.material_ticks
        packet['thermal_scale']=n
        self.temperature['dish']=k.tray_C
        for f in k.fish:self.temperature[f.key]=float(f.temperature[:,:,-1].mean())
        self.temperature['rack']+=(k.oven_C-self.temperature['rack'])*(.05*n)/31.
        self.temperature['OvenDoor']+=((21+.55*(k.oven_C-21))-self.temperature['OvenDoor'])*(.05*n)/68
        for pair,w in contacts.items():
            a,b=pair.split('|')
            if pair not in self.last and len(self.logs)>=2:
                impact=self.rigid_impact(a,b,w,self.logs[-2]['bodies'],packet['bodies'],self.impact_mass)
                if impact is not None:self.collect(impact,at=w.get('onset_s'))
            if a in self.temperature and b in self.temperature:
                power_contact=(self.temperature[b]-self.temperature[a])*.24*min(1.,w['N'])
                for key,flow in ((a,power_contact),(b,-power_contact)):
                    if key in self.start and key not in NAMES+['dish']:
                        self.temperature[key]+=flow*.05/(self.start[key][2]*1850)
        self.last={name:r['N'] for name,r in contacts.items()}
        for key in KEYS:
            if key in NAMES+['dish']:continue
            self.temperature[key]+=.05*(21.-self.temperature[key])/890.
        for joint,body in [('door','OvenDoor'),('dial','Dial3')]:
            speed=abs(float(self.d.joint(joint).qvel[0]))
            if speed>.08:
                torque=abs(self.appliance.torque[joint])
                self.collect(Contact((body,'hinge'),tuple(self.get(body)),min(28.,torque),0.,.05*speed,.0004*speed,.05*torque*speed))
        # Index by actual substep onset. The meter is silent when support is static.
        events=[e for t,e in self.pending]
        offsets=[int(np.clip(round((t-(self.d.time-.05))*48000),0,2399)) for t,e in self.pending]
        audio=self.sound.tick(events,offsets)
        self.events.extend((self.tick,t,e) for t,e in self.pending)
        packet.update(tick=self.tick,rim_grip=self.rim_reading,listener_world_m=self.sound.listener.tolist(),oven=controls,oven_C=k.oven_C,tray_C=k.tray_C,oven_Wh=k.oven_Wh,
                      assist_net_work_J=float(self.work),rack_s=self.burn_s,poses_tool=self.current_action,measured_loads_N=seats,
                      emissions=[dict(offset=o,arrival_samples=a,**vars(e)) for o,a,e in zip(offsets,self.sound.arrivals,events)],pcm_peak=int(abs(audio).max()),
                      reservoirs_kg=dict(**k.available,on_brush=k.brush,juice_available=k.lemon_water.tolist()),
                      lost_dose_kg=k.residue.copy(),parcel=self.parcel_reading(),squeeze=self.plunger.tolist(),
                      jaw=self.hold,runoff=self.film.reading(),liquid=self.juice.report(),food=[f.summary() for f in k.fish],body_C=self.temperature.copy(),excess_contacts=self.missed.copy())
        packet['mass_residual_kg']=self.closure(packet)
        self.pending=[]
        self.audio=audio
        if hasattr(self,"before_exposure"):self.before_exposure()
        if self.sink:self.sink.write(self,audio,packet)
        if len(self.logs)>200:self.logs.pop(0)
        if len(self.events)>10000:del self.events[:-5000]
