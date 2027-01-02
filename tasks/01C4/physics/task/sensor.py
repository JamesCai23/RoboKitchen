class RaySound:
    def __init__(self):
        self.rng=np.random.default_rng(8442)
        self.pending=np.zeros((10000,2))
        self.listener=np.array([.123,.314,.482])
        self.span=.168
        self.impulses=0
        self.ears=np.array([[-.084,0.,0.],[.084,0.,0.]])
        self.envelope={}
        for n,wet in ((1300,False),(1300,True),(1900,True),(1900,False)):
            t=np.arange(n)/48000.
            self.envelope[n,wet]=(t,np.exp(-t*(85 if wet else 176))*(1-np.exp(-t*2951)))
    def block(self,events):
        # Each excitation uses its reported substep and propagation time.
        for sub,name,pos,F,E,f in events:
            distance=np.linalg.norm(np.array(pos)-self.listener+self.ears,axis=1)
            n=1900 if 'boil'in name else 1300
            q=self.rng.random()
            v=f*(.89+.24*q)
            wet=name in ('water','stir','open boil','covered boil')
            t,env=self.envelope[n,wet]
            body=np.sin(2*pi*v*t)+.35*np.sin(2*pi*2.41*v*t)
            texture=self.rng.standard_normal(n)
            if wet:texture=np.convolve(texture,np.ones(5)/5.,mode='same')
            gain=min(.102,.00036+.51*math.sqrt(max(0.,E))+.005*F)
            if name=='covered boil':gain*=.36
            src=gain*env*(body+.54*texture)
            for ear,r in enumerate(distance):
                j=int(sub*(2400//SUBSTEPS)+round(r*48000/343))
                self.pending[j:j+n,ear]+=src/(.34+r*1.3)
            self.impulses+=1
        audio=np.rint(np.tanh(self.pending[:2400])*32767).astype('<i2')
        self.pending[:-2400]=self.pending[2400:];self.pending[-2400:]=0
        return audio
