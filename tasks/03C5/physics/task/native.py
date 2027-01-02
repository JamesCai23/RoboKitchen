class Microphone:
    def __init__(self):
        self.g=np.random.default_rng(190305)
        self.tail=np.zeros(2400);self.phase=0.;self.delay=np.zeros(24)
    def audio(self,b):
        # Rolling granular contact, stick-slip and damped impacts, radiating from the active tool.
        x=np.arange(2400)/48000
        m=self.g.normal(0,1,len(x));scrape=m-np.roll(m,1)
        speed=0.;pan=0.
        if b.driven:
            tool=max([b.b[k] for k in b.driven],key=lambda t:length(t.v[:3]))
            speed=length(tool.v[:3]);pan=np.clip(tool.x[0]*1.25,-.8,.8)
        hum=70+18*b.heatOn
        tone=np.sin(2*pi*hum*x+self.phase)
        self.phase=(self.phase+hum*.05*2*pi)%(2*pi)
        # Only positive dissipation at actual landings excites the plate.
        # Neither removing a tool nor bearing its payload produces a strike.
        radiated=np.zeros(4800);radiated[:2400]=self.tail
        dissipated=0.
        for t,impulse,loss,source,name in b.impacts:
            if impulse<=0 or loss<=0:continue
            dissipated+=loss
            k=round(t*48000)
            flutter=self.g.normal(0,.27,len(x))
            if name=='cream':
                flutter=np.convolve(flutter,np.ones(9)/9,mode='same')
                carrier=.54*np.sin(2*pi*(253*x-1340*x*x))
            else:carrier=np.sin(2*pi*(585 if name=='plate' else 925)*x)
            radiated[k:k+2400]+=min(.17,.85*impulse+.32*np.sqrt(loss))*np.exp(-136*x)*(flutter+carrier)
            pan=np.clip(source*1.25,-.8,.8)
        self.tail=radiated[2400:]
        high=any('knife' in s or 'fork' in s for s in b.cont)
        grains=min(.08,.075*np.sqrt(max(0,b.energy-dissipated-b.crack)))
        s=grains*(scrape if high else m)+radiated[:2400]
        # Quiet viscous drainage excites only a weak, low-passed component.
        loss=np.array([f.dissipation for f in b.films or ()])
        if loss.sum()>0:
            s+=.023*np.sqrt(loss.sum())*np.convolve(m,np.ones(31)/31,mode='same')
            if not b.impacts:pan=float(np.clip(1.25*plates[:,0]@loss/loss.sum(),-.8,.8))
        if b.crack>0:
            s+=min(.10,.21*np.sqrt(b.crack))*scrape
        s+=.0022*b.heatOn*tone
        rate=b.h.bubble if b.h.ta.max()>88 else 0
        if rate>0:
            s+=min(.017,rate*.25)*m
            for onset in self.g.random(self.g.poisson(32*rate))*.05:
                w=np.maximum(x-onset,0)
                s+=.067*np.sin(2*pi*1120*w)*np.exp(-540*w)
        # capsule noise floor and interaural path delay
        d=int(pan*21)
        stream=np.r_[self.delay,s]
        self.delay=s[-24:].copy()
        l=24-max(0,d);r=24+min(0,d)
        stereo=np.stack([stream[l:l+2400]*(1-pan*.47),stream[r:r+2400]*(1+pan*.47)],1)
        stereo+=self.g.normal(0,.00013,stereo.shape)
        return np.rint(np.clip(stereo,-.99,.99)*32767).astype('<i2')
def observe_control():
    pass
