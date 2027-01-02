class Sound:
    """Contact-driven source at the tool, distance and interaural delay at the camera."""
    def __init__(self):
        self.rng=np.random.default_rng(505)
        self.phase=0.;self.mains=0.;self.old_noise=0.;self.hist=np.zeros(42)
        self.last_v={};self.ring=0.
        self.last_load=0.;self.fan_phase=0.
        self.ringing=[]

    def collisions(self,events,eye,t):
        # Impulse excitation of damped modes of steel, glass and wood. Keep
        # onset time within the physics tick and propagate the tail into rest.
        modes={'Bar':(685.,.019),'Grater':(2510.,.047),'Tray':(360.,.032),
               'Bowl':(1440.,.049),'Gate':(1080.,.025),'Whisk':(1820.,.037),
               'Spoon':(2150.,.045),'Blade':(520.,.017)}
        out=np.zeros((len(t),2))
        self.ringing.extend((e,-e['time_s']) for e in events)
        keep=[]
        for e,age in self.ringing:
            hz,decay=modes[e['body']]
            delta=e['point_m']-eye
            distance=max(.10,float(np.linalg.norm(delta)))
            pan=float(np.clip(delta[0]/distance,-1.,1.))
            gain=min(.18,1.25*math.sqrt(e['energy_J']))*.42/(distance+.27)
            for ch,side in enumerate((-1.,1.)):
                u=np.maximum(0.,t+age-distance/343.-.00032*(1.-pan*side))
                out[:,ch]+=gain*(1.+.3*side*pan)*np.exp(-u/decay)*(
                    np.sin(u*hz*2*np.pi)+.49*np.sin(u*hz*3.33*np.pi)+.2*np.sin(u*hz*4.7*np.pi))
            if age<13.*decay:keep.append((e,age+DT))
        self.ringing=keep
        return out

    def sample(self,c,eye):
        b,p=c.b,c.p
        i=np.arange(2400);t=i/48000.
        spin=b.shafts.omega
        # Integrate the actual geared shaft velocity across the 2400 samples,
        # including acceleration and unpowered braking. Torque drives commutator noise.
        motor=np.zeros_like(t)
        drag_W=0.
        if b.shafts.samples:
            rows=np.asarray(b.shafts.samples)
            shaft=np.interp(t,np.r_[rows[:,0],DT],np.r_[rows[:,1],spin])
            phase=self.phase+9.*np.cumsum(shaft)/48000.
            self.phase=phase[-1]%(2*np.pi)
            drive=np.zeros_like(t)
            drag=np.zeros_like(t)
            for row in rows:
                start=round(row[0]*48000)
                drive[start:start+2400//p.steps]=row[3]
                drag[start:start+2400//p.steps]=row[6]
            drag_W=float(np.mean(drag))
            amp=np.clip(shaft/70.,0.,1.)*(.16+.84*np.clip(drive/.0029,0.,1.))
            motor=amp*(.036*np.sin(phase)+.016*np.sin(2*phase)+.010*np.sin(4*phase)
                   +.006*np.sin(7*phase))+.005*np.sqrt(drag)*np.sin(5.*phase/9.)
        a=self.mains+2*np.pi*120*t
        self.mains=(self.mains+12*np.pi)%(2*np.pi)
        hum=(b.power/510)*(.018*np.sin(a)+.009*np.sin(2*a))
        noise=self.rng.normal(0,1,2400)
        smooth=np.convolve(np.r_[self.old_noise,noise],np.ones(13)/13,'same')[1:]
        self.old_noise=noise[-1]
        scrape=np.clip(b.load*4,0,1)*.070*smooth
        if b.shafts.samples:
            scrape+=.046*np.sqrt(drag)*(1.+.22*np.cos(phase*10./9.))*smooth
        flow=min(1.,b.flow/70)*.05*smooth
        grat=np.zeros(2400)
        for hit in b.rasp.get('contacts',[]):
            k=round(48000*hit['t_s'])
            sl=slice(k,k+2400//p.steps)
            power=hit['work_J']*p.steps/DT
            grat[sl]=min(1.,math.sqrt(power/.003))*(.043 if hit['cut_g'] else .014)*(noise-smooth)[sl]
        delta=max(0.,b.load-self.last_load);self.last_load=b.load
        self.ring=min(.10,self.ring+.09*delta)
        contact=self.ring*np.exp(-t/.019)*np.sin(2*np.pi*1750*t)
        self.ring*=math.exp(-.05/.019)
        # Reduced acoustic model of the cold-air fan under the four measured heat loads.
        heat_W=sum(.2*max(0.,b.v[f'glass{j}'].wall-4.) for j in range(4)) if c.cabinet.get('cold') else 0.
        hz=83.+min(50.,heat_W*4.)
        fan=(.002+.002*min(1.,heat_W))*(np.sin(self.fan_phase+2*np.pi*hz*t)+smooth) if heat_W else 0.
        self.fan_phase=(self.fan_phase+2*np.pi*hz*DT)%(2*np.pi)
        thud=min(1.,b.impact*24.)*.042*smooth*np.exp(-t/.016)
        sound=motor+hum+scrape+flow+grat+contact+fan+thud
        source=p.pos['Whisk' if spin>4 or b.shafts.contact>0 else 'Gate' if b.power else 'Grater' if b.rasp else 'Spoon' if b.flow or c.phase=='probe' else 'Blade']
        if heat_W:source=COLD+[0,.15,.08]
        elif b.impact and not b.rasp:source=b.spoon_tip
        delta=source-eye
        dist=max(.20,float(np.linalg.norm(delta)));pan=np.clip(delta[1]/dist,-1.,1.)
        delay=round(abs(pan)*27);buf=np.r_[self.hist,sound];self.hist=buf[-42:].copy()
        delayed=buf[42-delay:42-delay+2400]
        lr=(delayed,sound) if pan>0 else (sound,delayed)
        stereo=np.column_stack(lr)*A([1-.24*pan,1+.24*pan])*(.47/(.28+dist))
        stereo+=self.collisions(p.impacts,eye,t)
        pcm=np.clip(np.rint(stereo*32767),-32768,32767).astype('<i2')
        return pcm,dict(collision_events=p.impacts,rasp_work_J=b.rasp.get('work_J',0.),source_m=source,load_N=b.load,spin_rad_s=spin,motor_target_rad_s=p.omega,fluid_power_W=drag_W,flow_g_s=b.flow,heat_W=b.power,fan_heat_W=heat_W,grate_g_s=b.grate,impact_N=b.impact,
                        rms_counts=np.sqrt(np.mean(pcm.astype(float)**2,axis=0)),sample_frames=len(pcm))
class Sensors:
    pass
