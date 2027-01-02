class Audio:
    def __init__(self):
        self.rng=np.random.default_rng(141);self.tail=np.zeros((2400,2));self.time=0.
    def block(self,b,eye):
        n=2400;pcm=np.zeros((2*n,2));pcm[:n]=self.tail;t=np.arange(n*2)/48000.
        # Room microphone floor, continuous low amplitude colored noise, no repeated sample.
        pcm[:n]+=lfilter([.45],[1,-.55],self.rng.normal(0,.000086,(n,2)),axis=0)
        for name,(energy,ex) in b.sounds.items():
            if energy<=1e-12:continue
            x=ex/energy; pan=np.clip((x-eye[0])/.55,-.93,.93)
            w=self.rng.normal(size=2*n)
            if name in ('boil','gas','fry'):
                freq={'gas':114,'boil':515,'fry':4380}[name]
                Q={'gas':.96,'boil':.855,'fry':.18}[name]
                y=lfilter([1-Q],[1,-Q],w)
                gain={'gas':.008,'boil':.16,'fry':.112}[name]*math.sqrt(energy)
                y+=.09*sin(TAU*freq*(t+self.time)) if name=='gas' else 0
                if name!='gas':
                    idx=self.rng.integers(0,n,round(energy*92))
                    y[idx]+=self.rng.uniform(.3,2.9,len(idx))
                y*=gain;y[n:]=0
            else:
                tone={'tap':460,'crack':1300,'metal':961,'scrape':233,'flow':701}.get(name,651)
                y=(.43*sin(TAU*tone*t)+.18*sin(2.23*TAU*tone*t)+.56*w)
                y*=np.exp(-t*(43 if name=='metal' else 91 if name!='scrape' else 33))
                y*=min(.35,math.sqrt(energy)*.66)
            for k,side in enumerate((-1,1)):
                delay=int(17*(1-side*pan))
                pcm[delay:,k]+=y[:-delay or None]*math.sqrt(.5+.46*side*pan)
        self.tail=pcm[n:];self.time+=.05
        return np.rint(np.tanh(pcm[:n])*32767).astype('<i2')
class Capture:
    pass
