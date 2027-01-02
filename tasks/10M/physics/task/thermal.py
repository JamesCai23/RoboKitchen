"""Energy and water balances on actual contact and exposure to the oven air."""
import math
import numpy as np
from .spec import *
def saturation(t):
    return 610.94*math.exp(17.625*t/(243.04+t))/(461.5*(t+273.15))

class Oven:
    def __init__(self):
        self.T=dict(air=68.,rack=126.,liner=132.,door=53.,glass=69.,cold_stone=22.,service_stone=22.,core=82.,skin=91.,hot=97.,cold=21.,dry=22.,wet=21.5,water_film=21.5,left=22.,right=22.,left_face=22.,right_face=22.,left_hand=31.,right_hand=31.)
        self.cap=dict(air=174.,rack=1090.,liner=8200.,door=1340.,glass=1120.,cold_stone=610.,service_stone=610.,core=1650.,skin=320.,hot=126.,cold=85.,dry=300.,wet=183.026,water_film=18.974,left=168.,right=168.,left_face=65.7,right_face=65.7,left_hand=290.,right_hand=290.)
        self.plates={k:np.full((9,13),self.T[k]) for k in ('hot','cold')}
        self.vol=.166
        self.vapor=.81*saturation(self.T['air'])*self.vol
        self.water={'skin':.094,'dry':.00013,'wet':.0043}
        self.initial_water=self.vapor+sum(self.water.values());self.room_evap=0.
        self.plume_rate=0.;self.exhaust_condensed=0.;self.water_balance=0.;self.film_sensible_loss=0.
        self.rh_probe=81.;self.rack_probe=126.;self.rh=81.
        self.insulation_J={k:0. for k in ('left','right')};self.hand_J=self.insulation_J.copy()
        self.energy=0.;self.exchange=0.;self.evaporated=0.;self.flow=0.
        self.mist=[];self.rng=np.random.default_rng(SEED);self.emit=0.
        self.flux={};self.heater=0.;self.condensate=0.;self.drain=0.;self.ambient_J=0.;self.balance_J=0.
    def step(self,pos,door,dial,normal,footprints=None,dt=DT):
        T=self.T;initial=sum(T[k]*self.cap[k] for k in T);d={k:0. for k in T};q={}
        patches={k:np.zeros((9,13)) for k in self.plates}
        footprints=footprints or {}
        def contact(tray,body,g,contact_region=None):
            if g<=0:return
            grid=self.plates[tray]
            points=footprints.get((tray,contact_region or body),())
            total=sum(weight for _,_,weight in points)
            if total<=0:
                couple(body,tray,g)
                return
            watts=0.
            for iy,ix,weight in points:
                transfer=(weight/total)*g*(T[body]-grid[iy,ix])
                patches[tray][iy,ix]+=transfer
                watts+=transfer
            d[body]-=watts;d[tray]+=watts;q[body+'>'+tray]=watts
        def couple(a,b,g):
            n=g*(T[a]-T[b]);d[a]-=n;d[b]+=n;q[a+'>'+b]=n
        ap=max(0.,math.sin(math.radians(max(0.,door))))
        # Counterflow through width times effective head, SI m3/s.
        self.flow=.00015+.52*.64*.37*ap*math.sqrt(2*9.81*.23*max(0,T['air']-ROOM)/(273.15+T['air']))*.52
        amb=.42*saturation(ROOM);rho=self.vapor/self.vol
        vapor_out=self.flow*(rho-amb);self.vapor-=dt*vapor_out
        self.exchange+=dt*vapor_out
        d['air']+=self.flow*1.13*1007*(ROOM-T['air'])
        couple('liner','air',4.9);couple('rack','air',1.4);couple('liner','rack',4.0)
        couple('liner','glass',1.0*(1-.8*ap))
        couple('air','glass',.68*(1-.5*ap))
        couple('glass','door',2.65)
        d['glass']+=.89*(ROOM-T['glass']);d['door']+=1.55*(ROOM-T['door'])
        couple('core','skin',6.0);couple('hot','core',4.6);couple('hot','skin',2.1)
        self.heater=1600*min(1,max(0.,(abs(dial)-4.)/90))
        d['liner']+=self.heater;self.energy+=self.heater*dt
        d['liner']-=(T['liner']-ROOM)*1.15
        for tray in ('hot','cold'):
            x,y,z=pos[tray][:3]
            def fraction(c,r,lo,hi):
                return max(0.,min(c+r,hi)-max(c-r,lo))/(2*r)
            exposure=fraction(x,.135,1.098,1.782)*fraction(y,.097,.037,.590)*fraction(z+.017,.017,.179,.763)
            contact(tray,'rack',(.62*min(1.,normal(tray,'rack')/(MASS[tray]*9.81)) if normal(tray,'rack')>.05 else 0.))
            couple('liner',tray,exposure*.73);couple('air',tray,exposure*.82)
            d[tray]-=(1-exposure)*.75*(T[tray]-ROOM)
            if normal(tray,'stone')>.05:
                station='cold_stone' if abs(y-COLD[1])<abs(y-SERVICE[1]) else 'service_stone'
                contact(tray,station,1.25*min(1.,normal(tray,'stone')/(MASS[tray]*9.81)),'stone')
            if tray=='hot':
                dm=min(self.water['skin']/dt,1.1e-5*max(0,saturation(T['skin'])-(exposure*rho+(1-exposure)*amb)))
                self.water['skin']-=dm*dt;d['skin']-=dm*2320000
                self.vapor+=dm*dt*exposure;self.evaporated+=dm*dt
                self.room_evap+=dm*dt*(1-exposure)
                d['skin']+=(T['air']*exposure+ROOM*(1-exposure)-T['skin'])*.62
            for jaw in ('left','right'):
                force=normal(tray,jaw)
                contact(tray,jaw+'_face',.13*min(2.5,math.sqrt(force)) if force>0 else 0.,jaw)
            for pad in ('wet','dry'):
                n=normal(tray,pad)
                load_factor=min(1,n/2)
                if pad=='wet':
                    covering=min(1.,self.water['wet']/.001)
                    contact(tray,'water_film',.59*covering*load_factor,'wet')
                    contact(tray,'wet',(.75-.59*covering)*load_factor)
                else:contact(tray,pad,.26*load_factor)
        for k in ('cold_stone','service_stone'):d[k]+=(ROOM-T[k])*1.6
        couple('wet','water_film',1.1)
        for k,node in (('wet','water_film'),('dry','dry')):
            dm=min(self.water[k]/dt,max(0,saturation(T[node])-amb)*(.000016 if k=='wet' else .000001))
            d[node]-=dm*2320000;self.water[k]-=dm*dt
            d[node]+=(ROOM-T[node])*(.16 if k=='wet' else .42)
            self.room_evap+=dm*dt
        d['wet']+=(ROOM-T['wet'])*.26
        for k in ('left','right'):
            couple(k+'_face',k,.082)
            couple(k,k+'_hand',.028)
            d[k+'_face']+=(ROOM-T[k+'_face'])*.046
            self.insulation_J[k]+=q[k+'_face>'+k]*dt
            self.hand_J[k]+=q[k+'>'+k+'_hand']*dt
        for k,grid in self.plates.items():
            # Insulated perimeter, explicit finite-volume conduction in the plate.
            grad_x=np.diff(grid,axis=1)*4.2e-6/(.304/13)**2
            grad_y=np.diff(grid,axis=0)*4.2e-6/(.194/9)**2
            grid[:,:-1]+=dt*grad_x;grid[:,1:]-=dt*grad_x
            grid[:-1,:]+=dt*grad_y;grid[1:,:]-=dt*grad_y
            grid+=dt*(patches[k]*grid.size+d[k]-patches[k].sum())/self.cap[k]
        for k in T:T[k]+=dt*d[k]/self.cap[k]
        # Condensate formed by cooling gives latent heat back to the gas.
        excess=max(0.,self.vapor-self.vol*saturation(T['air']))
        droplet=excess*(-math.expm1(-dt/.35))
        self.vapor-=droplet;self.condensate+=droplet
        T['air']+=droplet*2320000/self.cap['air']
        # A gram-scale interfacial skin remains as the free water evaporates.
        new_film_cap=1.+4180*self.water['wet']
        sensible=(self.cap['water_film']-new_film_cap)*T['water_film']
        self.film_sensible_loss+=sensible;self.cap['water_film']=new_film_cap
        self.balance_J+=sum(T[k]*self.cap[k] for k in T)-initial-dt*sum(d.values())-droplet*2320000+sensible
        self.rh=100*self.vapor/(self.vol*saturation(T['air']))
        self.rh_probe+=(min(100.,self.rh)-self.rh_probe)*(-math.expm1(-dt/16.))
        self.rack_probe+=(T['rack']-self.rack_probe)*(-math.expm1(-dt/.65))
        self.flux=q
        # Outflow mixes with colder kitchen air; only supersaturated exhaust seeds fog.
        mix=.38
        mixed_density=mix*rho+(1-mix)*amb
        mixed_T=mix*T['air']+(1-mix)*ROOM
        plume_T=mixed_T
        # Solve sensible heating by latent release in one cubic metre of exhaust.
        # This parcel has already crossed the oven boundary in vapor_out.
        heat_capacity=1.13*1007.
        if mixed_density>saturation(mixed_T):
            for _ in range(3):
                sat=saturation(plume_T)
                dsat=sat*(17.625*243.04/(243.04+plume_T)**2-1./(273.15+plume_T))
                residual=heat_capacity*(plume_T-mixed_T)-2320000.*(mixed_density-sat)
                plume_T-=residual/(heat_capacity+2320000.*dsat)
        cond=self.flow*max(0.,mixed_density-saturation(plume_T))
        self.plume_rate=cond;self.exhaust_condensed+=dt*cond
        self.water_balance=self.vapor+sum(self.water.values())+self.exchange+self.condensate+self.room_evap-self.initial_water
        # A visible parcel represents a cloud of droplets totalling 1.25 mg at emission.
        self.emit+=dt*cond*8.e5
        for _ in range(int(self.emit)):
            self.mist.append([1.44+self.rng.uniform(-.26,.26),-.022-ap*.15,.745-.09*ap,0.,.006,self.rng.uniform(-.025,.025),plume_T])
        self.emit%=1
        for p in self.mist:
            p[0]+=p[5]*dt;p[1]-=dt*(.05+.10*ap);p[2]+=dt*(.13+.04*p[3]);p[3]+=dt;p[4]=.006+.017*p[3]
            p[6]+=(ROOM-p[6])*(-math.expm1(-dt/.42))
        self.mist=[p for p in self.mist if p[3]<.85]
