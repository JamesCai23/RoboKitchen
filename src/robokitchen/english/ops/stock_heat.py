"""Finite heat capacities of soup, wash bath, cut vegetables and tableware.

Approximate water density 1 g/mL. A separate thermal lump for each broth
reservoir transports enthalpy with the parcels actually exchanged. This is
not a calibrated food or splashing solver.
"""
from math import exp
from .common import hit

class StockHeat:
    cp=4.18
    def __init__(self,stock_ml,foods,mass_kg,bowls,pot,ladle,wash,rest,cloth):
        self.foods,self.bowls,self.pot,self.ladle,self.wash=foods,bowls,pot,ladle,wash
        self.temp={cloth:22.,**dict.fromkeys(foods,72.),**dict.fromkeys(bowls,21.),pot:74.,wash:22.,rest:22.,ladle:22.}
        self.cap={cloth:160.,**dict(zip(foods,[float(m)*3740. for m in mass_kg])),
             **dict.fromkeys(bowls,250.),pot:1375.,wash:1520.*self.cp+265.,rest:182.,ladle:129.}
        self.vol={pot:stock_ml,ladle:0.,**dict.fromkeys(bowls,0.)}
        self.liquid=self.vol.copy()
        self.liquid[pot]=74.
        self.spill=self.lost=self.ambient=0.
        self.initial=self.energy()
    def energy(self):
        return sum(self.temp[n]*c for n,c in self.cap.items())+self.cp*sum(self.liquid[n]*v for n,v in self.vol.items())
    def transfer(self,src,dest,v):
        if v<1.e-10:return
        if v>self.vol[src]+1.e-6:raise ValueError('liquid enthalpy source overdraft')
        self.vol[src]=max(0.,self.vol[src]-v)
        if dest is None:
            self.lost+=v*self.cp*self.liquid[src]
            self.spill+=v
        else:
            self.liquid[dest]=(self.vol[dest]*self.liquid[dest]+v*self.liquid[src])/(self.vol[dest]+v)
            self.vol[dest]+=v
    def step(self,row,f,dt,immersed,washing):
        P,L=self.pot,self.ladle
        out=f['pour_ml']
        lose=max(0.,f['spill']-self.spill)
        self.transfer(L,None,lose)
        self.transfer(L,f['receiver'] or P,out-lose)
        self.transfer(P,L,f['cup']-self.vol[L])
        for n,v in {L:f['cup'],P:f['pot'],**f['bowls']}.items():
            if abs(self.vol[n]-v)>1.e-5:raise ValueError('material and thermal inventories diverged')
        def exchange(a,b,G,fluid=False):
            c=self.cap[a]
            d=self.vol[b]*self.cp if fluid else self.cap[b]
            if d<.001:return
            source=self.liquid if fluid else self.temp
            inv=1./c+1./d
            q=(source[b]-self.temp[a])*(1.-exp(-G*inv*dt))/inv
            self.temp[a]+=q/c
            source[b]-=q/d
        for n in self.foods:
            for obj in (P,L,*self.bowls):
                if hit(row,n,obj):
                    exchange(n,obj,.61)
                    if 'immersed' not in f and obj!=L:exchange(n,obj,1.14,True)
            reservoir=f.get('immersed',{}).get(n)
            if reservoir:
                # Heat exchange scales with the actually submerged fraction.
                full_ml=4.071504079 if n.startswith('Carrot') else 5.508
                fraction=min(1.,f['buoyancy_N'][n]/(.00981*full_ml))
                exchange(n,reservoir,1.14*fraction**(2./3.),True)
        for n in self.vol:
            exchange(n,n,12. if n==L else 16. if n!=P else 54.,True)
        if immersed:exchange(L,P,31.,True)
        if washing:exchange(L,self.wash,43.)
        for n,c in self.cap.items():
            q=(self.temp[n]-22.)*c*(1.-exp(-dt/(1400. if n==self.wash else 310.)))
            self.temp[n]-=q/c
            self.ambient+=q
        row['temperature_C'].update(self.temp)
        paths={P:'ReviewFlow/SoupSurface',L:'ReviewFlow/cup',**{b:'Broth_'+b for b in self.bowls}}
        for n,ml in self.vol.items():
            if ml>.05:row['temperature_C'][paths[n]]=self.liquid[n]
        row['temperature_C']['Broth_'+self.wash]=self.temp[self.wash]
        if out and f['receiver']:row['temperature_C']['ReviewFlow/jet']=self.liquid[L]
        row['heat']=dict(liquid_C={n:v for n,v in self.liquid.items() if self.vol[n]>.05},
                      initial_J=self.initial,stored_J=self.energy(),ambient_J=self.ambient,spilled_J=self.lost,
                      error_J=self.initial-self.energy()-self.ambient-self.lost)
