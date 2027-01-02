class Sound:
    """Stereo receiver driven by measured contact work, outflow and evaporation."""
    def __init__(self):
        self.rng=np.random.default_rng(2202);self.time=np.arange(2400)/48000;self.tail=np.zeros((2400,2))
        self.last_v={}
        self.zero=np.zeros(3)
        # Fixed coefficients of the same impact response. Amplitude,
        # direction, onset and excitation remain live on every tick.
        t=np.arange(4800)/48000
        self.decay=np.exp(-t*92)
        self.mode={f:np.sin(t*f*2*np.pi)+.42*np.sin(t*f*4.53*np.pi) for f in (370,1140)}
        self.sweep=.5*np.sin(2*np.pi*(1250+5000*self.time)*self.time)
    def tick(self,d,p):
        pcm=self.tail.copy();self.tail[:]=0
        for (a,b),j in d.hits.items():
            if j<.00001:continue
            va=self.last_v.get(a,self.zero);vb=self.last_v.get(b,self.zero)
            speed=np.linalg.norm(va-vb)
            if speed<.023:continue
            xy=d.pos.get(a,d.pos.get(b,self.zero))
            pan=np.clip(.5+xy[0]*.52,.04,.96)
            e=min(.28,.85*np.sqrt(j*speed));freq=370 if a in PANS or b in PANS else 1140
            hit=e*self.mode[freq]*self.decay
            stereo=hit[:,None]*np.sqrt([1-pan,pan]);pcm+=stereo[:2400];self.tail+=stereo[2400:]
        for dest,g,pos,speed in p.flow:
            pan=np.clip(.5+pos[0]*.53,.05,.95);t=self.time
            noise=self.rng.normal(0,1,2400)
            pcm+=np.sqrt([1-pan,pan])*((noise*.5+self.sweep)*min(.13,.022*np.sqrt(g*speed)))[:,None]
        # Wet nests crossing the measured free surface displace water. Model
        # the short rustle from the drag work of the submerged projected area.
        self.drag_J={}
        for n,f in p.food.items():
            if not n.startswith('ramen_') or f['where']!='noodles' or p.ml('noodles')<1.:continue
            z=d.pos[n][2]-d.pos['noodles'][2]-p.level('noodles')
            speed=abs(d.vel[n][2]-d.vel['noodles'][2])
            x,y,h=p.k.sizes[n]
            if abs(z)>h+speed*DT or speed<.02:continue
            energy=.5*1000*.45*np.pi*x*y*speed**3*DT
            self.drag_J[n]=energy
            pan=np.clip(.5+d.pos[n][0]*.53,.05,.95)
            noise=self.rng.normal(size=2404)
            wavelet=np.convolve(noise,[.12,.24,.28,.24,.12],mode='valid')
            pcm+=np.sqrt([1-pan,pan])*min(.06,.7*np.sqrt(energy))*wavelet[:,None]
        if p.heat_evap>1e-9:
            noise=self.rng.normal(0,1,2401);pcm+=np.diff(noise)[:,None]*min(.11,np.sqrt(p.heat_evap)*.18)*[.61,.78]
        self.last_v={n:v[:3].copy() for n,v in d.vel.items()}
        return np.rint(np.clip(pcm,-.99,.99)*32767).astype('<i2')
class Sensor:
    pass
