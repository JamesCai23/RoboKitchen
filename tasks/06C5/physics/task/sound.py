"""Continuous, state-excited stereo field. One control interval = 2,400 samples."""
from soda import *
class Sound:
    def __init__(self):
        self.rng=np.random.default_rng(641)
        self.ts=np.arange(2400)/48000
        self.residual=np.zeros(2400)
        self.previous=0.
        self.phase=0.
    def block(self,b):
        t=self.ts;rng=self.rng
        tool=b.drive.get(b.active,b.drive['loaf'])
        vel=norm(tool.v)
        pan=np.tanh((tool.x[0]-b.drive['loaf'].x[0])*3) if b.active else 0.
        impacts=sum(d.hit for d in b.drive.values())
        scrape=sqrt(max(0,b.power))*(.004 if 'knuckle' in b.contact else .023)
        flow=sqrt(b.flow)*.0012
        hiss=.008*sqrt(b.vapour)
        wind=.00063*vel
        a=rng.normal(size=2400)
        # broad contact noise filtered for grain, fluid, cutting and steel
        grain=np.convolve(a,np.array([.34,.27,.22,.11,.06]),mode='same')
        if b.tap and b.tick-1==b.tap['tick']:
            scrape=scrape*(t>=b.tap['sub']*.005)
        s=(flow+hiss+wind)*grain+scrape*(a-.65*grain)
        s+=.012*sqrt(max(0,b.fracture*160))*np.diff(a,prepend=self.previous)
        self.previous=a[-1]
        if impacts>.001:
            sub=b.drive['loaf'].hit_sub
            tau=t-(sub or 0)*.005
            s+=(tau>=0)*min(.26,impacts*.86)*np.exp(-tau*164)*(S(2*pi*tau*(780 if b.onrack else 352))+.26*a)
        # Burner circulation while drawing heat
        draw=unit((21+179*unit(b.dial/71)-b.heat.air)/40)
        self.phase+=2*pi*.05*85
        s+=draw*(.0022*S(t*2*pi*85+self.phase)+grain*.0015)
        if b.tap:
            z=(b.tick-1-b.tap['tick'])*.05+t-b.tap['sub']*.005
            if z[0]<.65:
                mass=unit(b.mass/1100)
                omega=b.tap['Hz']*2*pi
                x=np.maximum(z,0)
                ring=np.exp(-x*omega/(2*b.tap['Q']))
                s+=(z>=0)*min(.38,b.tap['impulse_Ns']*5.)*(ring*(S(omega*x)+.4*S(omega*1.68*x)+.23*S(omega*2.84*x))*mass+a*.31*np.exp(-x*890))
        stereo=np.column_stack([s*(1-pan*.37),s*(1+pan*.37)])
        # Independent microphone self-noise
        stereo+=rng.normal(0,.000058,stereo.shape)
        return np.rint(np.tanh(stereo)*32767).astype('<i2')
S=np.sin
