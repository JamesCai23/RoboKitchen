"""Contact sectors in the meat frame. Heat in J, conductance W/K, mass g."""
from .model import *

class Heat:
    def thermal_reset(self):
        self.inner=np.full((8,12),AMBIENT)
        self.set_fraction=np.zeros((8,12));self.contact_time=np.zeros((8,12))
        self.food_g=self.mass[:36].copy()*1000
        self.skin_water=np.full((8,12),.019)
        self.water0=self.moisture*1000
        self.spoon_g=0.; self.cup=GRAMS.copy()
        self.stock_solid=np.array([.035,.43,1.,.24])
        # Rows are the pan and eight rolls, columns the four seasoning sources.
        self.dry=np.zeros((9,4)); self.wet=self.dry.copy();self.vapor=np.zeros(4)
        self.film_g=np.zeros((8,12));self.oiled=np.zeros(8)
        self.pool_C=AMBIENT; self.syrup=0.;self.oil_area=0.
        self.watt=0.;self.incident_J=0.;self.tack=np.zeros(8)
        self.microwave_W=0.
        self.sizzle=0.;self.turns=np.zeros(8)
        self.scale=1.;self.clock_s=0.
        self.peak=np.zeros((8,12));self.core_link=np.zeros((8,3))
        self.pressure=(.94+.14*np.sin(PHASE*3+PORK[:,None]*1.79)+.07*np.cos(PHASE*5+PORK[:,None]*4.1))
        mask=np.maximum(0,np.cos(PHASE[None,:]-np.array([[-pi/2],[.9],[2.2]])))**2
        mask/=mask.sum(1,keepdims=True)
        self.core_mask=mask
        self.insulation=1+.31*(np.cos(PHASE+.9)>.1)
        self.neighbors=(np.roll(np.arange(12),1),np.roll(np.arange(12),-1))
    def add_stock(self,i,g,C=AMBIENT):
        self.pool_C=(self.pool_C*self.sauce+C*g)/(self.sauce+g)
        self.dry[0,i]+=g*self.stock_solid[i]
        self.wet[0,i]+=g*(1-self.stock_solid[i])
        self.sauce+=g
    def integrate(self):
        # Advance in <=50 ms steps even while testing long stationary holds.
        t=self.scale*DT
        self.clock_s+=t
        for _ in range(int(np.ceil(self.scale))):
            self.material(t/int(np.ceil(self.scale)))
        self.mass[VEG]=(self.food_g[VEG]-self.peel_loss)*.001
        self.mass[:8]=(self.food_g[:8]+self.oiled+self.coat+self.grains.sum(0))*.001-self.evaporated
        self.mass[SPOON]=.022+.001*self.spoon_g
        self.mass[DISH]=.19+.001*self.water
    def material(self,h):
        p=self.p
        self.liquid.spread(self,h)
        powered=self.action.name=='microwave' and np.linalg.norm(p[DISH]-OVEN)<.024 and np.linalg.norm(p[FILM]-p[DISH]-Z*.054)<.012
        self.microwave_W=600. if powered else 0.
        if powered:self.micro_s+=h
        vegC=(self.food_g[VEG]-self.peel_loss)*3.65
        incoming=600*.81/(vegC.sum()+self.water*4.18) if powered else 0.
        self.vegetable+=h*(incoming*self.onboard-(self.vegetable-AMBIENT)*np.where(self.onboard,.0023,.00155))
        if self.water>0:
            self.liquid.water_C+=h*(incoming-.0023*(self.liquid.water_C-AMBIENT))
            exchange=h*.19*self.onboard*(self.liquid.water_C-self.vegetable)
            self.liquid.water_C-=exchange.sum()/max(1.,self.water*4.18)
            self.vegetable+=exchange/vegC
        if powered:
            vap=min(self.water,h*max(0,self.vegetable.mean()-48)*.001)
            self.water-=vap;self.steam+=vap;self.vegetable-=vap*2256/vegC.sum()
        near=(np.linalg.norm(p[:8,:2]-HOB[:2],axis=1)<.12)&(p[:8,2]<HOB[2]+.019)&(self.normal[:8]>.035)
        self.hot_s+=near*h
        if not self.pan_on and self.panC==AMBIENT and not self.attached.any():return
        # Elastic flattening controls the contact arc. Angular coordinates rotate with meat.
        load=np.clip(self.normal[:8]/.36,0.,1.12)
        band=np.maximum(0,np.cos(self.angle[:,None]+PHASE))**5*(near*load)[:,None]
        self.contact_time+=band*h
        if self.oil>0:
            self.oil_area+=(1-self.oil_area)*h*(.29+.001*self.panC)
            take=np.minimum(.29-self.oiled,h*.014*near*(1+abs(self.omega)))
            take*=min(1,self.oil/max(1e-10,take.sum()))
            self.oiled+=take;self.oil-=take.sum()
        wetting=min(1,self.sauce/13)
        q=.405*band*self.pressure*(.81+.19*self.oil_area)*(self.panC-self.temp)*(1-.85*wetting)
        soup=.15*band*wetting*(self.pool_C-self.temp)
        through=.092*(self.temp-self.inner)/self.insulation
        def lateral(T):
            return T.take(self.neighbors[0],axis=1)+T.take(self.neighbors[1],axis=1)-2*T
        # The three filling interfaces conduct to distinct faces of the inner wrap.
        mask=self.core_mask
        self.core_link=(self.inner@mask.T-self.vegetable[IDS-8])*[.275,.162,.162]*self.attached
        self.vegetable[IDS-8]+=h*self.core_link/vegC[IDS-8]
        surface=.32*(self.food_g[:8,None]-self.evaporated[:,None]*1000)*3.4/12
        core=.68*(self.food_g[:8,None]-self.evaporated[:,None]*1000)*3.4/12
        self.inner+=h*(through+.057*lateral(self.inner)-self.core_link@mask)/core
        # Finite free water, replenished by slower migration from the overlap.
        mobile=np.maximum(0,self.moisture*1000-self.skin_water.sum(1)-self.water0*.52)
        recharge=np.minimum(mobile[:,None]/12,h*np.maximum(.019-self.skin_water,0)*np.clip((self.inner-48)/32,0,1)*.036)
        self.skin_water+=recharge
        loss=np.minimum(self.skin_water,h*np.maximum(self.temp-87,0)*(.000045+.00045*band))
        self.skin_water-=loss
        self.evaporated+=loss.sum(1)*.001
        self.moisture-=loss.sum(1)*.001
        self.sizzle=float(loss.sum()/h)
        self.temp+=(h*(q+soup-through+.038*lateral(self.temp)+.009*(AMBIENT-self.temp))-2256*loss)/surface
        deep=np.minimum(np.maximum(self.inner-98,0)*core/2256,np.maximum(0,self.moisture[:,None]*1000-.4*self.water0[:,None])/12)
        self.inner-=deep*2256/core
        self.evaporated+=deep.sum(1)*.001;self.moisture-=deep.sum(1)*.001
        self.peak=np.maximum(self.peak,self.temp)
        self.set_fraction+=h*(1-self.set_fraction)*np.clip((self.temp-49)*.006,0,.35)
        dryness=np.clip(1-self.skin_water/.011,0,1)
        self.brown+=h*dryness*np.maximum(self.temp-109,0)**1.35*.000181*(1-self.brown)*(1-.8*wetting)
        self.watt=min(1350.,max(0,(193-self.panC)*34)) if self.pan_on else 0.
        if self.case=='underheated_overlap':self.watt*=.28
        self.incident_J+=h*self.watt
        flux=0.;self.boil=0.
        if self.sauce>.001:
            # Surface boiling, concentration dependent elevation and roll pickup/runoff.
            concentration=self.dry[0].sum()/self.sauce
            flux=21*wetting*(self.panC-self.pool_C)
            capacity=max(.1,self.sauce*3.7)
            self.pool_C+=h*(flux-soup.sum()-.58*wetting*(self.pool_C-AMBIENT))/capacity
            free=self.wet[0].sum()
            vapor=min(free,max(0,self.pool_C-98-10*concentration)*capacity/2256)
            transfer=self.wet[0]*(vapor/max(free,1e-10))
            self.wet[0]-=transfer;self.vapor+=transfer
            self.boil=vapor/h;self.pool_C-=vapor*2256/capacity
            self.syrup=self.dry[0].sum()/max(.0001,self.sauce-vapor)
            self.tack[:]=self.dry[1:].sum(1)/np.maximum(self.coat,.01)
            # Turn-induced entrainment. Dilute film drains back under gravity.
            speed=np.abs(self.omega)
            runoff=np.minimum(1,h*.27*(1-self.tack)**4*near)
            pick=np.minimum(np.maximum(0,2.45-self.coat),h*(.028+.86*speed)*near*wetting*(.45+self.syrup))
            pick*=min(1,.82*(self.sauce-vapor)/max(1e-10,pick.sum()))
            for x in (self.wet,self.dry):
                net=pick[:,None]*x[0]/max(.0001,self.sauce-vapor)-x[1:]*runoff[:,None]
                x[0]-=net.sum(0);x[1:]+=net
            self.film_g*=1-runoff[:,None]
            self.film_g+=pick[:,None]*band/np.maximum(1e-8,band.sum(1,keepdims=True))
            spread=np.minimum(.22,h*(.3+.36*speed))[:,None]
            self.film_g+=spread*lateral(self.film_g)
            # Evaporating coating draws energy from the same skin.
            available=self.wet[1:].sum(1)
            removed=np.minimum(available,h*np.maximum(self.temp.mean(1)-63,0)*.00066*np.minimum(1,available*3))
            vaporized=self.wet[1:]* (removed/np.maximum(1e-10,available))[:,None]
            self.vapor+=vaporized.sum(0);self.wet[1:]-=vaporized
            self.temp-=removed[:,None]*2256/(12*surface)
            self.sauce=(self.wet[0]+self.dry[0]).sum()
            self.solids=self.dry[0].sum();self.sauce_vapor=self.vapor.sum()
            self.coat=(self.wet[1:]+self.dry[1:]).sum(1)
            self.film_g*= (self.coat/np.maximum(self.film_g.sum(1),1e-10))[:,None]
        self.inside=self.inner.mean(1)
        self.panC+=h*(self.watt-2.2*(self.panC-AMBIENT)-q.sum()-flux)/455

    def ledger(self,served,contained):
        remaining=self.food_g[VEG]-self.peel_loss
        rolls=self.food_g[:8]-self.evaporated*1000+self.grains.sum(0)+self.oiled+self.coat
        batch=rolls+(remaining[IDS-8]*contained).sum(1)
        waste=self.peel_loss.sum()+self.food_g[ROOT].sum()*(self.breakpoints[0]>=.99)
        surplus=(remaining[IDS-8]*(~contained)).sum()+batch[~served].sum()+self.food_g[ROOT].sum()*(self.breakpoints[0]<.99)
        stock=self.cup.sum()+self.spoon_g+self.scatter.pending.sum()
        flying=self.liquid.air_mass()
        fresh=self.liquid.pool_g.sum()
        residues=self.sauce+self.oil+self.water+fresh+self.liquid.spill.sum()
        vapor=self.sauce_vapor+self.steam+self.evaporated.sum()*1000
        total=self.food_g.sum()+GRAMS.sum()
        return dict(total_g=total,rolls_with_cores_g=batch.tolist(),served_g=batch[served].sum(),
          peel_trim_g=waste,unserved_g=surplus,stock_spoon_g=stock,residue_g=residues,
          drain_g=self.drained,vapor_g=vapor,airborne_liquid_g=flying,local_deposit_g=fresh,
          unexplained_g=total-batch[served].sum()-waste-surplus-stock-flying-residues-self.drained-vapor,
          pan_and_rolls_by_source_g=(self.wet+self.dry).tolist(),volatile_by_source_g=self.vapor.tolist(),
          fat_film_g=self.oiled.tolist(),cup_reserve_g=self.cup.tolist(),spoon_g=self.spoon_g)
