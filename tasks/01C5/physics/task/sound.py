"""48 kHz contact synthesis. Dry friction, motor and steam are separate sources."""
from .mill import *

class Sound:
    def __init__(self):
        self.phase=0.;self.tail=0.
        self.t=np.arange(2400)/48000.
        self.pop=np.zeros((4,47))
        self.last=np.zeros(4)
        self.power=np.zeros(2)

    def fry(self,m):
        mix=np.zeros((2400,2))
        # Near-field pair on the turner, with 25 mm finite source radius.
        ears=m.spade+np.array([[-.031,.006,.045],[.031,.006,.045]])@turner.frame(m.handle_angle,m.pitch)
        for g,water in enumerate(m.vapour.sum(1)):
            if water<=0 and not self.pop[g].any():continue
            r=np.random.default_rng([seed,8,m.tick,g])
            noise=r.standard_normal(2400)
            hiss=np.diff(noise,prepend=self.last[g])
            self.last[g]=noise[-1]
            strikes=r.random(len(noise))<min(.075,water*.78)
            decay=np.arange(48)
            kernel=np.exp(-decay/10.)*np.cos(decay*(.38+.075*g))
            pops=np.convolve(noise*strikes,kernel)*min(.14,1.5*sqrt(water))
            pops[:47]+=self.pop[g]
            self.pop[g]=pops[-47:].copy()
            near=.068/np.sqrt(((burn[g]-ears)**2).sum(1)+.025**2)
            mix+=(.23*sqrt(water)*hiss+pops[:2400])[:,None]*near
        self.power=np.mean(mix**2,axis=0)
        return mix

    def render(self,m):
        t=self.t
        r=np.random.default_rng([seed,17,m.tick])
        pcm=self.fry(m)
        def add(x,s):
            u=unit(.5+x/.98)
            pcm[:,0]+=sqrt(1-u)*s
            pcm[:,1]+=sqrt(u)*s
        # Granular compression and damped oil-film displacement. Preserve
        # substep onset within the block and do not feed stationary loads.
        for event,events in enumerate((m.palm_work,m.oil_touch)):
            if not events.any():continue
            size=len(t)//m.nsub
            for g in np.flatnonzero(events.any(axis=0)):
                excitation=events[:m.nsub,g]
                gain=(np.minimum(.095,.55*np.sqrt(excitation)) if event==0 else
                      np.minimum(.065,85.*excitation))
                envelope=np.repeat(gain,size)
                noise=np.random.default_rng([seed,41+event,m.tick,int(g)]).standard_normal(len(t))
                kernel=np.hanning(13 if event==0 else 23)
                signal=np.convolve(envelope*noise,kernel/kernel.sum())[:len(t)]
                add((plates if event==0 else burn)[g,0],signal)
        if m.omega>.2:
            a=self.phase+t*m.omega
            self.phase=(self.phase+m.omega*.05)%(2*pi)
            add(mill[0],min(1.,m.omega/110)*(.047*np.sin(6*a)+.025*np.sin(13*a)+.016*np.sin(31*a)+.28*m.load*r.standard_normal(len(t))))
        # Only newly stopped motion excites the resonator. Static cutter
        # and clamp reactions can be large with no material velocity.
        onset=max(0.,m.impact-2.e-5)
        cut=m.cut_normal*min(1.,max(0.,-m.kv[2])/.08)
        k=min(.44,1.1*onset+.0025*cut)+self.tail
        self.tail=k*exp(-D*62.)
        x=m.knife[0] if m.tick<265 else (mill[0] if m.tick<645 else m.spade[0])
        if m.tick>9600:x=bread[min(3,(m.tick-9600)//170),0]
        add(x,k*np.exp(-62*t)*(np.sin(2*pi*(580 if m.tick<265 else 1380)*t)+.34*r.standard_normal(len(t))))
        if m.guide_hit or m.guide_rub:
            ring=np.sin(2*pi*2180*t)+.39*np.sin(2*pi*3410*t)
            add(m.spade[0],min(.24,1.6*m.guide_hit)*np.exp(-91*t)*ring
                +min(.045,.38*sqrt(m.guide_rub))*r.standard_normal(len(t)))
        if m.scrape>0:
            add(m.spade[0],min(.014,m.scrape*.85)*r.standard_normal(len(t)))
        for cup in m.measures:
            if cup.rub or cup.rate:
                # Sliding grains and flow across the rim. Bed impact is in m.impact.
                gain=min(.093,.36*sqrt(cup.rub)+.00032*sqrt(cup.rate))
                add(cup.p[0],gain*np.convolve(r.standard_normal(len(t)),[.26,.48,.26],mode="same"))
        if m.oil_out:
            add(m.exit[0],.0018*sqrt(m.oil_out)*r.standard_normal(len(t)))
        if m.flow or m.wick:
            add(col[0] if m.tick<140 else pan[0],(.006*sqrt(m.flow)+.003*m.wick)*r.standard_normal(len(t)))
        if m.flex_J+m.rub_J>1.e-12:
            s=np.convolve(r.standard_normal(len(t)),np.hanning(11)/3,mode='same')
            add(x,min(.071,.22*sqrt(m.flex_J)+.34*sqrt(m.rub_J))*s)
        return (np.clip(pcm,-1.,1.)*32767.).astype('<i2')
