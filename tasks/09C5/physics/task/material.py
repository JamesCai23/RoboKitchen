"""Finite-capacity oil, two-node root tissue, evaporating surface and syrup ledger. SI."""
import numpy as np
from math import pi

OIL=np.array([.243,.202,.9568])
PAN=np.array([-.244,.202,.9568])
BOWL=np.array([-.995,.17,.921])
TOWEL=np.array([-.72,.435,.917])
TRAY=np.array([.66,.147,.919])
PLATE=np.array([.805,-1.627,.941])
AMBIENT=21.
# Estimated raw root composition by mass. Shell and core are separate
# reservoirs. Residual dry matter includes the removable surface starch.
CORE_WATER=.664
SHELL_WATER=.066
LATENT=2256000. # J/kg of water at atmospheric boiling
SYRUP_DENSITY=1320. # kg/m^3 for the concentrated film

VOLUME={'oil':750.,'sugar':75.,'soy':15.,'water':30.,'sesame':30.}
DENSITY={'oil':.915,'sugar':.84,'soy':1.16,'water':1.,'sesame':.60} # g per mL

class Material:
    def __init__(self,mass,area=None):
        self.m=np.asarray(mass)
        self.skin=np.full(len(mass),AMBIENT); self.core=self.skin.copy()
        self.area=np.asarray(area) if area is not None else .0044*(self.m/.030)**(2/3)
        self.corewater=CORE_WATER*self.m
        self.migrated=np.zeros_like(self.m)
        self.core_vapor=np.zeros_like(self.m)
        self.surface_vapor=np.zeros_like(self.m)
        self.flash=np.zeros_like(self.m)
        self.peak_core=self.core.copy()
        self.oil_steam=0.
        self.shellwater=SHELL_WATER*self.m; self.free=np.zeros_like(self.m)
        self.starch=.0017*self.m; self.leached=0.;self.soak=np.zeros_like(self.m)
        self.oil=np.zeros_like(self.m);self.coat=np.zeros_like(self.m)
        self.brown=np.zeros_like(self.m);self.cook=np.zeros_like(self.m)
        self.fry1=np.zeros_like(self.m);self.fry2=np.zeros_like(self.m)
        self.crossings=np.zeros(len(mass),int);self.prev=np.zeros(len(mass),bool)
        self.issued={k:VOLUME[k]*DENSITY[k]/1000 for k in VOLUME}
        self.stock=self.issued.copy();self.inpan={k:0. for k in ['sugar','soy','water']}
        self.oilpot=0.;self.Toil=AMBIENT;self.Tpan=AMBIENT;self.Twater=16.
        self.bathwater=np.pi*.113**2*.073*1000;self.bath_level=BOWL[2]+.073;self.towelwater=0.;self.runoff=0.;self.evaporated=0.;self.syrupsteam=0.
        self.syrup=0.;self.dissolved=0.;self.syrupwater=0.;self.brix=0.
        self.power_oil=self.power_pan=0.;self.oilset=0.;self.medium=False
        self.oil_level=OIL[2];self.wet=np.zeros_like(self.m);self.steam=0.
        self.wicked=np.zeros_like(self.m)
        self.print_xy=np.zeros((len(mass),2))
        self.blotted=np.zeros_like(self.m)
        self.buoyancy=np.zeros_like(self.m)
        self.drag=np.zeros((len(mass),3))
        self.syrup_touch=np.zeros(len(mass),bool)
        self.syrup_level=PAN[2]
        self.drip=np.zeros_like(self.m)
        self.returned=np.zeros_like(self.m);self.syrup_boil=0.;self.flow=0.;self.absorbed=0.
    @property
    def film_m(self):
        return self.coat/(SYRUP_DENSITY*self.area)

    @property
    def lost_water(self):
        return (SHELL_WATER+CORE_WATER)*self.m-self.shellwater-self.corewater

    @property
    def volume(self):
        # Some pores collapse as water leaves, the remainder retain vapour.
        return self.m/1090.-.60*self.lost_water/1000.

    @staticmethod
    def heat(T,capacity,joules,water):
        excess=np.maximum(0.,(T-100.)*capacity+joules)
        vapor=np.minimum(water,excess/LATENT)
        T+=(joules-vapor*LATENT)/capacity
        return vapor

    def dose(self,k,dt):
        g=min(self.stock[k],dt*{'oil':.17,'water':.018,'sugar':.028,'soy':.013}[k])
        self.stock[k]-=g;self.flow=g/dt
        return g
    def receive(self,k,g):
        if k=='oil':self.oilpot+=g
        else:
            self.inpan[k]+=g;self.syrup+=g
            self.syrupwater+=g*{'water':1.,'soy':.70,'sugar':0.}[k]
    def step(self,pos,vel,low,high,dt,base_N,fold_N):
        area=self.area
        near=lambda v,r: np.linalg.norm(pos[:,:2]-v[:2],axis=1)<r
        # Displacement and submergence share the same control volume.
        over=near(OIL,.082)
        base=OIL[2]+self.oilpot/(915*pi*.085**2)
        level=base
        # Displacement is iterated against one current tissue volume. Neither
        # moisture nor hull pose changes until the free surfaces are solved.
        volume=self.volume
        height=high-low
        for _ in range(5):
            fill=np.clip((level-low)/height,0,1)*over
            level=base+np.dot(fill,volume)/(pi*.085**2)
        self.oil_level=level
        self.wet=fill if self.oilpot>.020 else np.zeros_like(fill)
        in_oil=self.wet>.10
        self.crossings+=in_oil & ~self.prev;self.prev=in_oil.copy()
        bowl=near(BOWL,.114)
        level=BOWL[2]+self.bathwater/(1000*pi*.113**2)
        # Outside the measured water column both the first iterate and
        # the zero-displacement fixed point must exclude every solid. Only
        # when the mobile film is also empty are all paper terms zero.
        empty_level=BOWL[2]+(self.bathwater/1000)/(pi*.113**2)
        if not self.free.any() and not (bowl & (low<max(level,empty_level))).any():
            self.bath_level=empty_level
            self.drip.fill(0.)
            bath=np.zeros_like(self.m)
        else:
            for _ in range(5):
                bath=bowl*np.clip((level-low)/height,0,1)
                level=BOWL[2]+(self.bathwater/1000+np.dot(bath,self.m)/1090)/(pi*.113**2)
            self.bath_level=level
            self.soak+=dt*(bath>.4)
            lost=self.starch*(1-np.exp(-dt*bath/153))
            self.leached+=sum(lost);self.starch-=lost
            film=np.minimum(self.bathwater/len(self.m),np.maximum(0,area*.27-self.free)*bath*min(1,2*dt))
            self.free+=film;self.bathwater-=sum(film)
            # Gravity removes mobile drops, leaving a thin capillary film. The two
            # porous sheets wick at a pressure-dependent rate up to their capacity.
            mobile=np.maximum(0.,self.free-area*.034)
            drain=mobile*(1-np.exp(-dt*(1-bath)*.12))
            self.free-=drain
            rate=.85*np.minimum(1.,base_N/(self.m*9.81))+7*np.minimum(1.,fold_N/.14)
            absorb=self.free*(-np.expm1(-dt*rate))
            absorb*=min(1.,max(0.,.032-self.towelwater)/max(1e-16,absorb.sum()))
            self.blotted+=absorb*(7*np.minimum(1.,fold_N/.14))/np.maximum(rate,1.e-12)
            self.free-=absorb
            new=(absorb>0)&(self.wicked==0.)
            self.print_xy[new]=pos[new,:2]
            self.wicked+=absorb
            self.towelwater+=absorb.sum()
            self.runoff+=drain.sum()
            self.drip=drain/dt
        self.buoyancy=volume*9.81*self.wet*915
        self.drag=-self.wet[:,None]*self.m[:,None]*np.clip(5.*vel,-1.8,1.8)
        self.power_oil=(min(1950,max(0,55*(self.oilset-self.Toil)+4.0*(self.oilset-AMBIENT)))
                        if self.oilset else 0.)
        # J/(kg K) for solids, water, oil and syrup respectively. Atmospheric
        # steam vents through the porous cortex. It consumes the sensible
        # surplus of the local node, even after the outer shell is dry.
        qo=area*305*self.wet*(self.Toil-self.skin)
        qa=area*(12*(AMBIENT-self.skin)*(1-self.wet)*(1-bath)+100*bath*(self.Twater-self.skin))
        qc=(self.skin-self.core)*self.m*23.
        capacity=(.074*self.m-(.0017*self.m-self.starch))*1600+4180*(self.free+self.shellwater)+self.oil*2000+self.coat*2900
        # Capillary replenishment of a dry crust continues on the wire.
        # Carry sensible enthalpy with that water before the flash solve.
        deficit=np.maximum(0.,.012*self.m-self.shellwater)
        wick=np.minimum(self.corewater,deficit*(-np.expm1(-dt*.012))*
                        np.minimum(1.,self.corewater/(.6*self.m)))
        self.corewater-=wick
        self.shellwater+=wick
        self.migrated+=wick
        capacity+=4180*wick
        self.skin+=4180*wick*(self.core-self.skin)/capacity
        core_capacity=.196*self.m*1600+4180*self.corewater
        interior=self.heat(self.core,core_capacity,qc*dt,self.corewater)
        self.corewater-=interior
        self.core_vapor+=interior
        self.peak_core=np.maximum(self.peak_core,self.core)
        evap=self.heat(self.skin,capacity,(qo+qa-qc)*dt,self.free+self.shellwater)
        surface=np.minimum(self.free,evap)
        self.free-=surface
        self.shellwater=np.maximum(0.,self.shellwater-(evap-surface))
        self.surface_vapor+=evap
        self.flash=(interior+evap)/dt
        self.steam=float(self.flash.sum())
        self.oil_steam=float(self.flash@self.wet)
        self.evaporated+=dt*self.steam
        self.cook+=dt*np.maximum(0,self.core-64)/1600
        self.brown+=dt*np.maximum(0,self.skin-112)*self.wet/5100
        uptake=np.maximum(0,.025*self.m-self.oil)*self.wet*dt/90
        self.oil+=uptake;self.oilpot-=sum(uptake)
        self.Toil+=dt*(self.power_oil-4*(self.Toil-AMBIENT)-sum(qo))/(650+self.oilpot*2000)
        self.fry1+=dt*((self.crossings==1)&in_oil)
        self.fry2+=dt*((self.crossings>=2)&in_oil)
        cap=self.pan_step(dt)
        over_pan=near(PAN,.101)
        if not over_pan.any():
            # The pan still boils/cools above. Both pickup and gravity
            # return require a piece over the actual 101 mm pan opening.
            self.syrup_touch.fill(False)
            return
        touching=over_pan&(low<self.syrup_level)&(high>PAN[2])&(self.syrup>1e-6)
        self.syrup_touch=touching
        # Capillary film pickup per area, followed by gravity drainage.
        pickup=SYRUP_DENSITY*area*.00043
        transfer=np.maximum(0,pickup-self.coat)*touching*(.48+4*np.linalg.norm(vel,axis=1))*dt*self.brix
        transfer*=min(1.,self.dissolved/max(1e-12,self.inpan['sugar']))
        transfer*=min(1.,self.syrup/max(1e-12,sum(transfer)))
        self.coat+=transfer;self.syrup-=sum(transfer);self.syrupwater-=sum(transfer)*(1-self.brix)
        # Drain excess glaze back into the skillet while the lifted pieces
        # pass above it. Carry both retained solids and moisture with the root.
        runoff=np.maximum(0.,self.coat-SYRUP_DENSITY*area*.00029)*over_pan*(~touching)*(-np.expm1(-dt*1.4))
        self.returned+=runoff
        self.coat-=runoff
        self.syrup+=sum(runoff)
        self.syrupwater+=sum(runoff)*(1-self.brix)
        qp=touching*area*110*(self.Tpan-self.skin)
        self.skin+=(dt*qp+transfer*2900*(self.Tpan-self.skin))/(capacity+transfer*2900)
        self.Tpan+=(-dt*sum(qp)+2900*np.dot(runoff,self.skin-self.Tpan))/cap

    def pan_step(self,dt):
        self.power_pan=1150. if self.medium else 0.
        cap=550+self.syrup*2900
        heat=(self.power_pan-3.8*(self.Tpan-AMBIENT))*dt
        solids=max(0,self.syrup-self.syrupwater)
        self.brix=solids/max(self.syrup,1e-9)
        bp=100+9*self.brix**3
        vapor=min(self.syrupwater,max(0,(self.Tpan-bp)*cap+heat)/2256000)
        self.syrupwater-=vapor;self.syrup-=vapor;self.syrupsteam+=vapor;self.syrup_boil=vapor/dt
        self.Tpan+=(heat-vapor*2256000)/cap
        self.dissolved+=min(max(0,self.inpan['sugar']-self.dissolved),
                            dt*self.syrupwater*.12*max(0,self.Tpan-21)/80)
        self.syrup_level=PAN[2]+self.syrup/(1200*np.pi*.101**2)
        return cap
