"""Acoustic estimate of evaporation at measured hot ceramic-to-muscle contacts.

The material solver has already charged all evaporation and latent energy.
Packetization below subdivides that same loss for the sound source. It does
not remove water, change the temperature or inject a rigid-body force.
"""
import math
import numpy as np
from dataclasses import dataclass
from .physics import Contact

@dataclass(frozen=True)
class Burst(Contact):
    cell:tuple=()
    bubble_radius_m:float=0.
    vapor_kg:float=0.
    latent_J:float=0.

class Boiling:
    latent=2260000. # J/kg
    rho=.60 # steam density near 100 C at near-atmospheric pressure, kg/m3
    def __init__(self,kitchen):
        self.remainder={}
        self.packet={}
        self.sites={}
        self.radius={}
        self.exposed=0.
        self.voiced=0.
        self.silent=0.
        self.work=0.
        self.count=0
        for f in kitchen.fish:
            # A basal control patch vents a cluster of submillimetre
            # bubbles. Estimate local void volume from the patch area and
            # thickness. Lipid content modulates surface tension and size.
            lipid=np.clip(f.fatfrac[:,:,0],0.,1.)
            self.packet[f.key]=self.rho*f.base_area*f.dz[:,:,0]*(.66+1.6*lipid)
            self.radius[f.key]=np.minimum(.38*f.dz[:,:,0],.00043+.00066*lipid)
            self.remainder[f.key]=np.zeros_like(f.base_area)
            pts=f.center[:,:,0,:].copy()
            pts[:,:,2]=0.
            self.sites[f.key]=pts

    def step(self,h,loads,dt):
        for f,load in zip(h.kitchen.fish,loads):
            key=f.key
            fresh=f.contact_vapor
            ledger=self.remainder[key]
            if fresh is None or load<=0.:
                if np.any(ledger):
                    self.silent+=float(ledger.sum())
                    ledger.fill(0.)
                continue
            # Account for the vented remainder silently when nucleation ceases.
            ended=(fresh<=0.)&(ledger>0.)
            if np.any(ended):
                self.silent+=float(ledger[ended].sum())
                ledger[ended]=0.
            self.exposed+=float(fresh.sum())
            ledger+=fresh
            packet=self.packet[key]
            for ii,jj in zip(*np.nonzero(ledger>=packet)):
                i,j=int(ii),int(jj)
                unit=float(packet[i,j])
                radius=float(self.radius[key][i,j])
                tension=.045-.013*min(1.,float(f.fatfrac[i,j,0]))
                pressure=2*tension/radius
                force=math.pi*radius**2*pressure
                capillary_s=math.sqrt(1000.*radius**3/tension)
                # Pressure-volume work of the vented cluster is bounded
                # by its measured share of the original latent-energy sink.
                work=min(pressure*unit/self.rho,self.latent*unit)
                centre=self.sites[key][i,j]*(1.-f.set[i,j,0]*np.array([.031,.022,0.]))
                while ledger[i,j]>=unit:
                    ledger[i,j]-=unit
                    at=h.d.time-dt*ledger[i,j]/fresh[i,j]
                    burst=Burst(('steam',key),tuple(centre),force,0.,0.,force*capillary_s,work,
                                cell=(i,j,0),bubble_radius_m=radius,vapor_kg=unit,latent_J=self.latent*unit)
                    h.collect(burst,key,at=at)
                    self.voiced+=unit
                    self.work+=work
                    self.count+=1
        remainder=self.exposed-self.voiced-self.silent
        if remainder< -1.e-11 or self.work>self.latent*self.exposed:
            raise ArithmeticError('contact vapor acoustic accounting')
        return dict(eligible_kg=self.exposed,voiced_kg=self.voiced,
                    remainder_kg=remainder,silent_kg=self.silent,
                    expansion_J=self.work,clusters=self.count)
