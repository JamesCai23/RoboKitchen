class Acoustics:
    def __init__(self):
        self.rng=np.random.default_rng(9062)
        self.state=np.zeros((4,2,2))
        # Calibrated sample clock, illustrative blade, wet tissue, bowl and tray modes.
        self.modes=[(880,.022),(1740,.011),(1030,.084),(346,.095)]
    def sample(self,d):
        signals=np.zeros((4,2,2400))
        for event,i,amount,sub in d.events:
            n=d.names[i]
            k=(1 if event in ('fracture','slice') or n in d.k.pieces else 2 if n.startswith('bowl') else 3 if n in ('tray','prior') else 0)
            pos=400*sub  # PCM at 48 kHz, solver at 120 Hz
            amp=min(1.,amount*(13 if event=='impact' else 58))
            pan=np.clip((d.pose[i,0]+.46)/1.72,0.,1.)
            stereo=np.array([math.sqrt(.9-.78*pan),math.sqrt(.12+.78*pan)])
            signals[k,:,pos]+=amp*stereo
            if event in ('slice','fracture'):
                length=70 if event=='slice' else 150
                noise=self.rng.normal(size=length)*np.exp(-np.arange(length)/(length*.22))
                signals[k,:,pos:pos+length]+=.19*amp*stereo[:,None]*noise
        out=np.zeros((2,2400))
        for k,(hz,seconds) in enumerate(self.modes):
            r=math.exp(-1/(48000*seconds*.22))
            coeff=[1.,-2*r*math.cos(2*math.pi*hz/48000),r*r]
            for c in range(2):
                response,self.state[k,c]=lfilter([.055],coeff,signals[k,c],zi=self.state[k,c])
                out[c]+=response
        return np.round(24500*np.tanh(out.T)).astype('<i2')
