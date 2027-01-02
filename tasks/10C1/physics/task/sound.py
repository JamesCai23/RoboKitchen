import numpy as np
from math import pi
class Sound:
    """Energy driven contact resonators, stochastic bubble collapses, air/wet motor load."""
    def __init__(self):
        self.rng=np.random.default_rng(1001)
        self.t=np.arange(2400)/48000
        self.tail=0.;self.phase=0.;self.ring=0.;self.prev=np.zeros(2)
    def sample(self,s):
        t=self.t;rand=self.rng
        impact,drag,flow,rpm,load,boil,motion=s.audio
        metal='lid' in s.active or 'ladle' in s.active
        f=1300 if metal else 485
        self.ring+=min(.56,impact*.012)
        contact=self.ring*np.exp(-t*(26 if metal else 75))*(np.sin(2*pi*f*t)+.46*np.sin(2*pi*2.35*f*t))
        self.ring*=np.exp(-.05*(26 if metal else 75))
        buzz=rpm*(192+41*(1-load));a=self.phase+2*pi*t*buzz
        self.phase=(self.phase+2*pi*.05*buzz)%(2*pi)
        motor=rpm*(.134*np.sin(a)+.062*np.sin(3*a)+.039*np.sin(6*a))*(1-.25*load)
        b=np.zeros(len(t))
        for _ in range(rand.poisson(4.8*boil+.08*flow+.7*load)):
            u=np.maximum(0,t-rand.uniform(0,.04));r=rand.uniform(433,1760)
            b+=.072*np.sin(2*pi*r*(u+3*u*u))*np.exp(-u*rand.uniform(190,480))
        n=rand.standard_normal(len(t));low=(n+np.roll(n,1)+np.roll(n,2)+np.roll(n,3))*.25
        splash=low*(.023*np.sqrt(flow)+.023*boil+.038*rpm*load+.033*s.rinse)
        scrape=(.007*motion+.032*np.sqrt(drag))*(.46*n+low)
        x=s.pot[0] if not s.active else np.mean([(s.d[k] if isinstance(k,str) else s.carriers[k]).p[0] for k in s.active])
        pan=np.clip((x-1.55)*.69,-.62,.62)
        pcm=np.column_stack([(contact+motor+splash+scrape)*np.sqrt(1+side*pan)+b*np.sqrt(1+.12*side) for side in (-1,1)])
        # A quiet, unexcited interval has zero acoustic output.
        return np.rint(32767*np.tanh(.75*pcm)).astype('<i2')
