class Stereo:
    def __init__(self):
        self.rng=np.random.default_rng(5267)
        self.tail=np.zeros((6400,2))
    def audio(self,taps):
        checks={}
        for s,kind,x,joules in taps:
            index=(s,kind,round(x,2))
            checks[index]=checks.get(index,0.)+joules
        for (s,kind,x),energy in checks.items():
            timbre,damp,level={
                'press':(343,.012,.04),'slice':(2130,.005,.29),'bore':(1240,.008,.31),
                'rub':(830,.008,.29),
                'rail':(470,.014,.21),'impact':(750,.017,.82),'snap':(2400,.009,.56)}[kind]
            t0=s*200
            u=np.arange(3200)/48000.
            f=timbre*self.rng.uniform(.81,1.23)
            noise=self.rng.normal(size=len(u))
            grain=lfilter([.57,-.38],[1,-.76],noise)
            strike=(np.sin(2*pi*f*u)+.41*np.sin(2*pi*1.67*f*u))
            response=(grain*(1.2 if kind in ('rub','slice','bore') else .37)+strike*(.08 if kind=='rub' else .46))*np.exp(-u/damp)
            pan=np.clip(x,-.9,.9)
            for ch,d in enumerate([-1,1]):
                a=t0+int(12*(1-d*pan))
                self.tail[a:a+len(u),ch]+=response*np.sqrt(1+d*pan)*level*np.sqrt(energy)
        pcm=np.rint(np.tanh(self.tail[:2400])*32767).astype('<i2')
        self.tail[:-2400]=self.tail[2400:].copy()
        self.tail[-2400:]=0.
        return pcm
    def emit(self,taps,wav):
        pcm=self.audio(taps)
        if wav is not None:wav.writeframesraw(pcm.tobytes())
        return time.monotonic(),int(np.max(np.abs(pcm.astype('i'))))
