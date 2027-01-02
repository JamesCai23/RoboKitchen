"""Close105 Batch.thermal, with contact-tested seat and the kitchen knob for power."""
from _rk04selected.model import np, A, R, SH, PAN, norm
def thermal(self,dt,seated,watts):
        if norm(self.p[SH,:2]-PAN[:2])<.14 and self.p[SH,2]<PAN[2]+.008 and self.wet>0:
            self.leaf_C+=(self.liquid-self.leaf_C)*dt*1.36
            self.wilt+=(1-self.wilt)*dt*max(0,self.leaf_C-43)*.034
        # Five finite volumes per half; pair fluxes cancel, boil-off carries latent heat.
        face,sp,skin,meat,core=self.T.T
        cap=np.stack((R*1020,R*3650,R*1030,np.full(6,30.),np.full(6,43.)),axis=1)
        paired=self.bond.astype(float)
        down=np.clip(np.cos(self.angle),0.,1)
        if seated:
            self.covered[0]+=dt*float(np.mean(self.inpan*down))
            self.covered[1]+=dt*float(np.mean(self.inpan*(1-down)))
        contact=self.inpan*(.95+np.arange(6)*.017)
        air=21.+self.inpan*(min(94.,21+.66*max(0.,self.pan-21))-21)*(1. if seated else .17)
        qf=(self.pan-face)*contact*down*1.35
        qs=(self.pan-skin)*contact*(1-down)*1.05
        a=(face-sp)*.71;b=(skin-sp)*.56
        g=(sp-meat)*paired*.56;h=(face-meat)*paired*.23
        k=(meat-core)*.48
        flux=np.stack((qf-a-h, a+b-g,qs-b,g+h-k,k),axis=1)
        flux+=(air[:,None]-self.T)*A([.074,.024,.088,.044,.005])
        self.lid+=dt*((min(self.pan,103)-self.lid)*float(seated)*2.35-(self.lid-21)*.55)/380
        rates=np.minimum(np.maximum(np.stack((np.maximum(face,skin)-94,meat-79),axis=1),0)*A([.00019,.00024]),np.maximum(0.,[6,3]-self.evap)/dt)
        self.evap+=rates*dt
        flux[:,0]-=rates[:,0]*2250*(face>=skin)
        flux[:,2]-=rates[:,0]*2250*(face<skin)
        flux[:,3]-=rates[:,1]*2250
        self.T+=dt*flux/cap
        self.set+=dt*(1-self.set)*np.maximum(0,core-57)*.0025
        self.soft+=dt*(1-self.soft)*np.maximum(0,sp-57)*.00042
        self.brown+=dt*(1-self.brown)*np.maximum(0,np.stack((face,skin),axis=1)-110)*.00031
        incoming=self.dispensed['vegetable_oil']-self.oil.sum()
        self.oil+=dt*contact*.0035*incoming/6
        self.power=watts
        self.energy+=dt*self.power
        bath=0.;steam=0.
        if self.wet>.01:
            bath=(self.pan-self.liquid)*11
            self.liquid+=dt*bath/(max(6,self.wet)*3.65)
            bp=99+8*self.solute/self.wet
            steam=min(max(0.,self.wet-self.solute*1.24),max(0.,self.liquid-bp)*self.wet*3.65/2250)
            self.liquid-=steam*2250/(self.wet*3.65)
            self.boil+=steam;self.wet-=steam
            thick=self.solute/self.wet
            pickup=np.minimum(self.wet/12,contact*(1-self.coat/6.1)*thick*dt*(.14+np.abs(self.w)*.32))
            pickup=np.maximum(0.,pickup)
            # Bath wets the downward side first, flow around the edge increases during a roll.
            side=.18+.64*down
            portions=np.stack([side,1-side],axis=1)*pickup[:,None]
            self.film+=portions
            self.film_solids+=portions*thick
            self.coat+=pickup;self.wet-=pickup.sum();self.solute-=pickup.sum()*thick
        if self.coat.any():
            # Surface film concentrates in the hot pan, then runs onto the plate.
            sides=self.T[:,[0,2]]
            water=np.maximum(0.,self.film-1.32*self.film_solids)
            loss=water*(1-np.exp(-np.maximum(0.,sides-83)*.00036*dt))
            self.film-=loss
            self.boil+=loss.sum()
            self.T[:,[0,2]]-=loss*2250/cap[:,[0,2]]
            drain=np.minimum(self.film,np.maximum(0.,self.film-1.1)*self.served[:,None]*dt*.39)
            self.film_solids*=1.-drain/np.maximum(1.e-8,self.film)
            self.film-=drain
            self.puddle+=drain.sum(axis=1)
            self.coat=self.film.sum(axis=1)
        self.pan+=dt*(self.power-qf.sum()-qs.sum()-bath-1.78*(self.pan-21))/(.72*890+2*self.dispensed['vegetable_oil'])
        self.hiss=steam/dt+float(rates.sum())+float(np.maximum(qf+qs,0).sum())*.00021
        self.plate+=dt*np.sum(self.served*(np.maximum(face,skin)-self.plate))*.00018
