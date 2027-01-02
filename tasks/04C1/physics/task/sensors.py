class Audio:
    """Local sound sources excited by measured contact, sheet motion and mass/heat flux."""
    def __init__(self):
        self.rng=np.random.default_rng(692)
        self.tail=np.zeros(2);self.last_v=None
        self.n=np.arange(2400);self.last_load=0.
        self.last_probe=0.
        self.last_tension=0.
        self.last_clamp=0.
        self.last_pad=0.
        self.last_stock=0.

    def sample(self,m,eye):
        t=m.t-DT+self.n/48000
        n=self.rng.standard_normal((4,2400))
        click=abs(m.load-self.last_load)
        self.last_load=m.load
        paper=abs(m.paper_bend.v)*.009+abs(m.paper_bend.torque*m.paper_bend.v)*6
        crack=sum(abs(w.torque*w.v) for w in m.wrap+m.inserts.far)*12
        wet=min(.16,1.6*m.inserts.crease_contact.sum()+.15*m.inserts.approach.sum())
        probe=abs(m.exposed_force-self.last_probe)
        self.last_probe=m.exposed_force
        tack=abs(m.inserts.draw_force.sum()-self.last_tension)
        self.last_tension=m.inserts.draw_force.sum()
        clamp=abs(m.pinch_N.sum()-self.last_clamp)
        self.last_clamp=m.pinch_N.sum()
        pad=m.pad_load.sum()
        stock=m.inserts.stock_support.sum()
        peel=abs(stock-self.last_stock)
        contact=abs(pad-self.last_pad)
        self.last_stock=stock
        self.last_pad=pad
        crease=sum(abs(w.torque*w.v) for w in m.fold)
        pliant=(.23*contact+.19*peel)*np.exp(-self.n/480.)+min(.04,crease*.82)
        jet=m.cups[m.gate].p if m.gate else PAN
        fry=min(.42,m.food.hiss*2)
        motor=m.food.microwave/600
        sources=[(m.paper.p,paper*(n[0]-np.roll(n[0],1))*.3),
                 (m.knife.p, min(.28,click*.6+m.fracture*170)*np.exp(-self.n/450)*np.sin(2*np.pi*990*t)+m.load*np.linalg.norm(m.knife.v)*.6*n[1]),
                 (PAN,fry*(.7*n[1]+.23*np.roll(n[1],3))),
                 (jet,.0017*m.food.flux*n[2]),
                 (m.cheese[m.piece or 0].p,(wet+.41*probe+1.7*tack)*n[2]*np.exp(-self.n/660.)),
                 (m.cheese[m.piece or 0].p,pliant*lfilter([.12],[1.,-.88],n[0])),
                 (OVEN,motor*(.040*np.sin(2*np.pi*120*t)+.016*np.sin(2*np.pi*720*t))),
                 (m.pos[m.piece or 0],.024*clamp*np.exp(-self.n/340)*np.sin(2*np.pi*1240*t)),
                 (m.pos[m.piece or 0],crack*n[3]*(np.abs(n[3])>1.1))]
        if self.last_v is not None:
            impact=np.maximum(0.,m.vel[:,2]-self.last_v-.055)
            for i in np.flatnonzero(impact>.001):
                sources.append((m.pos[i],min(.3,impact[i]*.32)*np.exp(-self.n/370)*np.sin(2*np.pi*557*t)))
        self.last_v=m.vel[:,2].copy()
        out=np.zeros((2400,2))
        for p,w in sources:
            distance=max(.11,np.linalg.norm(p-eye))
            pan=np.clip((p[0]-eye[0])/(distance+.05),-.9,.9)
            out+=w[:,None]*np.sqrt([(1-pan)/2,(1+pan)/2])/(1+2*distance)
        # Decaying room return across control boundaries, including genuinely quiet spans.
        for ch in range(2):
            out[:,ch],z=lfilter([.77],[1,-.23],out[:,ch],zi=[self.tail[ch]])
            self.tail[ch]=z[0]
        return (np.clip(out,-.96,.96)*32767).astype('<i2')
