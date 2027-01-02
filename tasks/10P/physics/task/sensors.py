class Microphone:
 def __init__(self):
    self.rng=np.random.default_rng(1107)
    self.modes=[np.zeros(2) for _ in range(4)]
    self.tail=np.zeros(36)
 def sample(self,s,cam):
    eye,axes,_=cam
    src=s.sndpoint-eye
    dist=np.linalg.norm(src)
    pan=np.clip(src@axes[0]/max(.15,dist),-.93,.93)
    hit,water,fract,snap,drag=s.snd.T
    excitation=np.zeros(2400)
    # Pad and liner contacts are resolved at 480 Hz. Keep their impulse
    # inside the measured 100-sample interval, including odd substeps.
    work=hit.copy()
    for event in s.impacts:
        work[event['step']//2]-=event['J']
        excitation[event['sample']]+=math.sqrt(event['J']*85)
    excitation[::200]+=np.sqrt(np.maximum(work,0.)*85)+np.sqrt(snap*3.1)
    np.minimum(excitation,1.,out=excitation)
    noise=self.rng.standard_normal(2400)
    dry=noise*np.repeat(.085*np.sqrt(fract*10)+.053*water/109+.024*np.sqrt(drag),200)
    out=dry.copy()
    for k,(freq,decay) in enumerate([(298,.039),(817,.021),(1390,.012),(2931,.009)]):
        w=math.tau*freq/48000
        g=math.exp(-1/(48000*decay))
        y,self.modes[k]=lfilter([math.sin(w)],[1.,-2*g*math.cos(w),g*g],excitation+dry*.027,zi=self.modes[k])
        out+=y*(.093/(1+.42*k))
    out*=.69/(.45+dist)
    # Propagation difference for two microphones separated by 17 cm
    delay=int(abs(pan)*.17/343*48000)
    far=np.concatenate((self.tail,out))[36-delay:2436-delay]
    self.tail=out[-36:]
    mix=np.column_stack([far,out] if pan>=0 else [out,far])*np.sqrt([1-pan,1+pan])
    return np.rint(np.clip(mix,-1,1)*32767).astype('<i2')
