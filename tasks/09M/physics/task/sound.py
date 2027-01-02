"""Per-contact modal impacts and motor sound from actual shaft speed. Stereo 48 kHz."""
import math
import numpy as np
class Sound:
    def __init__(self):
        self.prev={};self.rng=np.random.default_rng(9026);self.phase=0.
        self.tail=np.zeros((9600,2));self.switch=False
        self.pcmodes={}
        for k,freq in [('Door',184),('Cassette',462),('CatchL',1360),('CatchR',1490),('Tray1',622),('Tray2',549),('Relay',2100)]:
            t=np.arange(8000)/48000.
            self.pcmodes[k]=sum(amp*np.sin(t*(2*np.pi*f*freq))*np.exp(-t*decay) for amp,f,decay in ((.41,1,32),(.28,1.71,57),(.15,3.81,89),(.08,7.32,140)))
    def emit(self,steps):
        out=self.tail
        samples=2400//len(steps)
        for n,(hit,spin,on,x) in enumerate(steps):
            pos=samples*n
            changes={k:math.sqrt(max(0.,a-self.prev.get(k,0.)-.000003)) for k,a in hit.items()}
            if on!=self.switch:changes['Relay']=.036;self.switch=on
            self.prev=hit
            for k,delta in changes.items():
                if delta<=0:continue
                mode=self.pcmodes[k];length=min(len(mode),len(out)-pos)
                pan=np.clip(.5+.52*x.get(k,0.),.08,.92)
                amplitude=.67*math.tanh(5*delta)
                out[pos:pos+length,0]+=amplitude*math.sqrt(1.-pan)*mode[:length]
                out[pos:pos+length,1]+=amplitude*math.sqrt(pan)*mode[:length]
            freq=abs(spin)/(2*math.pi)
            phi=self.phase+np.arange(1,samples+1)*(2*np.pi*freq/48000)
            self.phase=phi[-1]%(2*np.pi)
            amp=min(1.,freq/13.7)
            fan=amp*(.020*np.cos(7*phi)+.013*np.sin(14*phi)+.008*np.sin(phi)+.003*self.rng.normal(size=samples))
            out[pos:pos+samples]+=fan[:,None]*np.array([.69,.72])
        pcm=np.rint(np.tanh(out[:2400])*32767).astype('<i2')
        out[:-2400]=out[2400:];out[-2400:]=0.
        return pcm.tobytes()
