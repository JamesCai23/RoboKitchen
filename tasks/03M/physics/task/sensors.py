class Audio:
    def __init__(self,out):
        self.wav_buffer=(out/'audio.wav').open('xb')
        self.wav=wave.open(self.wav_buffer,'wb');self.wav.setparams((2,2,48000,0,'NONE','uncompressed'))
        self.rng=np.random.default_rng(303);self.tail=np.zeros((12000,2))
        self.last={};self.last_h=None;self.modes={}
        t=np.arange(7100)/48000
        # Estimated modes of the wetted strainer, latch tongue, rack and tub.
        # Short, heavily damped transients excite the metal when it bottoms out.
        self.mics=np.array([[-.91,.63,.95],[-.91,.81,.95]])
        strike=self.rng.standard_normal(len(t))*np.exp(-t*1150)
        for f,decay in [(480,48),(1140,96),(1710,120),(3220,235),(770,61)]:
            modes=sum(.5**i*np.sin(t*2*pi*f*r)*np.exp(-t*decay*(1+.5*i))
                      for i,r in enumerate([1,2.37,3.88]))
            self.modes[f]=modes+.27*strike
        from scipy.signal import butter
        self.flow_filter=butter(2,[260,7800],btype='bandpass',fs=48000,output='sos')
        self.flow_zi=np.zeros((len(self.flow_filter),2,2))
    def tick(self,rows,record=True):
        counts=np.rint(np.asarray([r['h'] for r in rows])*48000).astype(int)
        if counts.sum()!=2400 or np.any(counts<=0):raise RuntimeError('Invalid PCM substep durations')
        offsets=np.r_[0,np.cumsum(counts[:-1])]
        for j,row in enumerate(rows):
            # Static support supplies an impulse proportional to the step
            # duration. Compare its force over the current integration time.
            h=row['h']
            duration_ratio=h/self.last_h if self.last_h is not None else 1.
            pairs={}
            strongest={}
            for a,b,p,n,imp,d,u,v in row['contacts']:
                if not (imp[0] or imp[1] or imp[2]):continue
                key=(a,b) if a<=b else (b,a)
                magnitude=math.hypot(*imp)
                pairs[key]=pairs.get(key,0.)+magnitude
                if key not in strongest or magnitude>strongest[key][0]:
                    strongest[key]=(magnitude,p)
            for key,J in pairs.items():
                names=' '.join(key)
                f=3220 if 'Scrap' in names else 1710 if 'SumpScreen' in names else 1140 if 'Latch' in names else 770 if 'Rack' in names else 480
                exc=J-self.last.get(key,0.)*duration_ratio
                # Suppress changes in static load distribution below the
                # measured contact-speed floor (sleep and solver chatter).
                if exc<.00013:continue
                moving=0.
                for obj in key:
                    obj=obj.split('/')[2] if obj.startswith('/World/') else ''
                    if obj in MASS:
                        u=NAMES.index(obj);v=row['v'][u];omega=row['w'][u]
                        moving=max(moving,math.sqrt(v@v+.001*(omega@omega)))
                if f in (1710,1140):
                    # Initial seating gives a distinct click, even when
                    # the post-contact velocity is essentially zero.
                    moving=max(moving,abs(exc)*.75)
                exc*=min(1.,moving/.018)
                amp=.21*math.tanh(max(0,exc-(.00015 if f==3220 else .001))*(210 if f==3220 else 42 if f in (1140,1710) else 9))
                if amp>.0004:
                    distances=np.linalg.norm(self.mics-strongest[key][1],axis=1)
                    for channel,distance in enumerate(distances):
                        i=offsets[j]+round(distance/343.*48000)
                        gain=.9/(.45+distance)
                        self.tail[i:i+7100,channel]+=self.modes[f]*amp*gain
            self.last=pairs
            self.last_h=h
        y=self.tail[:2400].copy();self.tail[:-2400]=self.tail[2400:];self.tail[-2400:]=0
        t=np.arange(2400)/48000+rows[0]['start_s']
        from scipy.signal import sosfilt
        noise,self.flow_zi=sosfilt(self.flow_filter,self.rng.normal(0,1,(2400,2)),
                                   axis=0,zi=self.flow_zi)
        tap,pump,drag=np.repeat([[r['flow']['tap']/96,r['flow']['spray']/58,abs(r['w'][2,2])*.001+abs(r['v'][1,0])*.035+abs(r['w'][0,1])*.004+abs(r['w'][3,2])*.003] for r in rows],counts,axis=0).T
        # Substep-resolved dissipated jet/drop power excites the steel and
        # water. Use the same calibrated stereo placement as the tap flow.
        splash=np.repeat([np.sqrt(r['flow']['routing']['impact_J']/r['h']) for r in rows],counts)
        y+=noise*(.039*splash[:,None])*[.57,1.]
        y+=noise*(drag[:,None]+.046*tap[:,None]*[.54,1.]+.034*pump[:,None]*[1.,.69])
        y+=(pump*(.035*np.sin(2*pi*98*t)+.014*np.sin(2*pi*294*t)))[:,None]*[1.,.78]
        pcm=np.rint(32767*np.tanh(y)).astype('<i2')
        if record:
            self.wav.writeframes(pcm.tobytes())
            self.wav_buffer.flush()
        return pcm
    def close(self):
        if self.wav_buffer.closed:return
        self.wav.close()
        self.wav_buffer.close()
