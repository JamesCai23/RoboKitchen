class Sound:
    def __init__(self,masses):
        t=np.arange(7200)/48000.
        self.inverse_mass={k:1./m for k,m in masses.items()}
        self.microphones=np.array([[-1.47,-.94,1.38],[-1.65,-.94,1.38]])
        self.sound_speed=343.
        self.modes=[sum(w*np.sin(2*np.pi*t*f*r)*np.exp(-t/(decay/r)) for r,w in [(1,.6),(2.65,.27),(5.18,.13)])
                    for f,decay in [(550,.046),(265,.027),(119,.016),(910,.032),(185,.058)]]
        self.tail=np.zeros((14400,2));self.prev={}
    def sample(self,history):
        self.impacts=[]
        for sub,rows in enumerate(history):
            sums={}
            for pair,load,pos,incident in rows:
                sums[pair]=(load,pos,incident)
            for pair,(load,pos,incident) in sums.items():
                step=load-self.prev.get(pair,0.)
                if step<.00030 or incident<.011:continue
                a,b=pair
                if 'ScalePlate' in pair:typ=0
                elif a.startswith('Bay') or b.startswith('Bay'):typ=4
                elif a in FOOD or b in FOOD:typ=2
                elif a in JAWS or b in JAWS:typ=3
                else:typ=1
                inverse=self.inverse_mass.get(a,0.)+self.inverse_mass.get(b,0.)
                if inverse<=0.:continue
                kinetic=.5*incident**2/inverse
                energy=min(.5*step*incident,kinetic)
                excitation=np.sqrt(energy)*(9. if typ!=2 else 3.8)
                pulse=self.modes[typ]*(excitation/(1.+excitation/.72))
                distances=np.linalg.norm(self.microphones-np.asarray(pos),axis=1)
                event_frame=(sub+1)*(2400//len(history))
                first_sample=[]
                for channel,distance in enumerate(distances):
                    delay=int(round(distance*48000/self.sound_speed))
                    start=event_frame+delay
                    first_sample.append(start)
                    self.tail[start:start+len(pulse),channel]+=pulse*(.70/max(.35,distance))
                self.impacts.append(dict(pair=pair,substep=sub,event_frame=event_frame,impulse_increase_Ns=step,
                    incident_m_s=incident,available_relative_J=kinetic,excitation_J=energy,
                    point_m=pos,mode=typ,arrival_lr_frames=first_sample))
            self.prev={k:v[0] for k,v in sums.items()}
        pcm=np.rint(np.tanh(self.tail[:2400])*32767).astype('<i2').tobytes()
        self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0.
        return pcm
