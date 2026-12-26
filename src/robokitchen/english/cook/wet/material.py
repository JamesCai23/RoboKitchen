"""Conservative local exchanges, driven by observed stirring, support and heat flux."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from robokitchen.english.cook.material import heat

N = 38
MASS = np.array([110.,90.,8.,.4])
R = .0081
FOOD = ['ENWet%02d'%i for i in range(N)]+['ENButter']
CUP,SPOON,PAN,PLATE = 'ENMix','ENSpoon','skillet','bowl'
LOT = ['01C1.L%02d'%i for i in range(1,5)]


def composition():
    # Two egg contents, cream and the salt pinch present before the first stroke.
    fractions = np.zeros((N+1,4))
    m = (MASS[0]+MASS[1]+MASS[3])/N
    fractions[:N,0] = np.clip(MASS[0]-m*np.arange(N),0.,m)
    fractions[N-1,3] = MASS[3]
    fractions[:N,1] = m-fractions[:N].sum(1)
    fractions[N,2] = MASS[2]
    return fractions


def support(row):
    edges = {name:set() for name in FOOD}
    for pair,imp in row['contacts_Ns'].items():
        if imp<=1.e-9:
            continue
        a,b = pair.split('/')
        if a in edges:
            edges[a].add(b)
        if b in edges:
            edges[b].add(a)
    def chain(name):
        s = {name}
        while True:
            expanded = s|{j for j in edges if edges[j]&s}
            if expanded==s:
                return np.array([n in s for n in FOOD])
            s = expanded
    return edges,chain(PAN),chain(PLATE),chain(CUP)


def transfer(state,x,v,spoon,dt):
    """Local symmetric eddy diffusivity. Only nearby moving material exchanges composition."""
    ij = cKDTree(x).query_pairs(.028,output_type='ndarray')
    if not len(ij):
        return
    i,j = ij.T
    dist = np.linalg.norm(x[i]-x[j],axis=1)
    relative = np.linalg.norm(v[i]-v[j],axis=1)
    rates = np.exp(-((dist-.015)/.009)**2)*(.04+np.minimum(6.,relative*62.)+2.*(spoon[i]|spoon[j]))
    coeff = dt*rates
    degree = np.bincount(np.r_[i,j],weights=np.r_[coeff,coeff],minlength=len(x))
    coeff /= np.maximum(1.,np.maximum(degree[i],degree[j])*1.38)
    flux = coeff[:,None]*(state[j]-state[i])
    np.add.at(state,i,flux)
    np.add.at(state,j,-flux)


class Material:
    def __init__(self,strict=False):
        self.strict = strict
        self.last_local = None
        self.lots = composition()
        self.last = None
        self.vapor = np.zeros((N+1,4))
        self.bowl_C = 22.
        self.temp = np.full(N,22.)
        self.coag = np.zeros(N)
        self.brown = np.zeros(N)
        self.plate = np.zeros(N+1,bool)
        self.pan = self.plate.copy()
        self.in_cup = self.pan.copy()

    def step(self,parts,row):
        x = np.array([p['xyz'] for p in row['pieces']])
        dt = .05
        v = (x-self.last)/dt if self.last is not None else np.zeros_like(x)
        self.last = x
        edges,on,pl,inside = support(row)
        c = np.array(row['pan_xyz'])
        self.pan = on & (np.linalg.norm((x-c)[:,:2],axis=1)<.134)&(np.abs(x[:,2]-c[2])<.09)
        self.plate = pl & (np.linalg.norm((x-row['plate_xyz'])[:,:2],axis=1)<.166)
        self.in_cup = inside
        impulse = np.array([row['contacts_Ns'].get('/'.join(sorted((n,SPOON))),0.) for n in FOOD[:N]])
        speed = np.linalg.norm(v,axis=1)
        mix = float(speed[:-1][self.in_cup[:-1]].mean()) if self.in_cup[:-1].any() else 0.
        if self.strict:
            from scipy.spatial.transform import Rotation
            cup = row['tools'][CUP]
            # Reject rigid translation or rotation of the entire vessel.
            local = (x[:-1]-cup['xyz_m'])@Rotation.from_quat(cup['quat']).as_matrix()
            flow = np.zeros_like(local) if self.last_local is None else (local-self.last_local)/dt
            self.last_local = local
            wet = self.in_cup[:-1]
            mix = float(np.linalg.norm(flow[wet],axis=1).mean()) if wet.any() and impulse.sum()>0 else 0.
            advect(self.lots[:N],local,flow,impulse>0,wet,dt)
        else:
            transfer(self.lots[:N],x[:-1],v[:-1],impulse>0,dt)
        frac = self.lots[:N,0]/self.lots[:N].sum(1)
        cv = float(frac.std()/frac.mean())
        joules = np.zeros(N+1)
        # Measured impulses establish actual metal contacts. Interior layers
        # only receive conduction across near-neighbours, never a timer.
        touched = np.array([PAN in edges[n] for n in FOOD[:N]])
        metal = np.array([p.get('input_C') or 22. for p in row['pieces'][:N]])
        heatcap = self.lots[:N].sum(1)*3.47
        joules[:-1] = touched * .39 * (metal-self.temp) * dt
        link = np.zeros(N)
        pairs = cKDTree(x[:-1]).query_pairs(.022,output_type='ndarray')
        if len(pairs):
            i,j = pairs.T
            flow = .34*dt*(self.temp[j]-self.temp[i])
            np.add.at(link,i,flow)
            np.add.at(link,j,-flow)
        if self.strict:
            # Steel serving bowl (0.530 kg, cp 500 J/kg/K). Heat is only
            # removed at measured bowl contacts and credited to the receiver.
            contact = np.array([PLATE in edges[n] for n in FOOD[:N]])
            to_bowl = .39*contact*(self.temp-self.bowl_C)*dt
            self.bowl_C += to_bowl.sum()/265.
            link -= to_bowl
            row['bowl_C'] = self.bowl_C
            row['bowl_input_J'] = float(to_bowl.sum())
        self.temp += (joules[:-1]+link-(self.temp-22)*.005*dt)/heatcap
        loss = np.minimum(np.maximum(self.temp-99.,0.)*heatcap/2257.,np.maximum(0.,self.lots[:-1,1]*.4-self.vapor[:-1,1]))
        self.temp -= loss*2257./heatcap
        self.vapor[:-1,1] += loss
        self.coag += (1-self.coag)*(-np.expm1(-np.maximum(0,self.temp-56)*.0052*dt))
        self.brown += (1-self.brown)*(-np.expm1(-np.maximum(0,self.temp-118)*.002*dt))
        for i,p in enumerate(parts[:-1]):
            p.C = p.core = float(self.temp[i])
            p.set_frac = float(self.coag[i])
            p.brown = float(self.brown[i])
            p.vapor = float(self.vapor[i].sum())
            p.mix = float(max(0,1-cv))
            p.received += joules[i]
        butter = parts[-1]
        joules[-1] = heat(butter,row['pieces'][-1].get('input_C') if PAN in edges[FOOD[-1]] else None)
        # Vertical displacement above the initial bottom-contact centre, restricted
        # to parcels actually touched by the spoon, within the skillet footprint.
        active = (impulse>0)&(np.linalg.norm(x[:N,:2]-c[:2],axis=1)<.132)
        lift = float(max(0.,(x[:N,2]-c[2]-R)[active].max(initial=0.)*1000))
        row['food_signals'] = dict(mix_speed_m_s=mix,egg_composition_cv=cv,pan_C=row['pan_C'],
            butter_liquid_frac=float(butter.set_frac),butter_brown_frac=float(butter.brown),
            egg_pan_frac=float(self.pan[:-1].mean()),spoon_contact_N=float(impulse.sum()/dt),
            egg_lift_mm=lift,active_power_W=row['power_W'],egg_mean_C=float(self.temp.mean()),
            egg_set_frac=float(self.coag.mean()),egg_brown_frac=float(self.brown.mean()),
            egg_plate_frac=float(self.plate[:-1].mean()),unheld_fraction=float(np.mean([p['peak_N']==0 for p in row['pieces']])),
            support_fraction=float(self.plate.mean()),max_speed_m_s=float(speed.max()))
        row['lot_g'] = self.lots
        row['heat_J'] = float(joules.sum())
        return joules

    def outputs(self):
        remaining = self.lots-self.vapor
        served = remaining[self.plate].sum(0)
        retained = remaining[(self.pan|self.in_cup)&~self.plate].sum(0)
        lost = remaining[~(self.pan|self.in_cup|self.plate)].sum(0)
        return [dict(id=k,served_g=float(served[i]),retained_g=float(retained[i]),
                     waste_g=float(lost[i]),evaporated_g=float(self.vapor[:,i].sum())) for i,k in enumerate(LOT)]


def advect(state,x,v,contact,wet,dt):
    # Exchange is proportional to resolved parcel shear, zero at rest. Equal
    # mass packets transfer reciprocal species amounts, preserving all lots.
    if not contact.any():
        return
    i,j = cKDTree(x).query_pairs(.031,output_type='ndarray').T
    moving = wet[i]&wet[j]
    i,j = i[moving],j[moving]
    dv = np.linalg.norm(v[i]-v[j],axis=1)
    gap = np.maximum(.008,np.linalg.norm(x[i]-x[j],axis=1))
    coeff = np.clip((dv-.003)*dt/gap,0.,.32)
    degree = np.bincount(np.r_[i,j],weights=np.r_[coeff,coeff],minlength=len(state))
    coeff /= np.maximum(1.,np.maximum(degree[i],degree[j])*1.42)
    flux = coeff[:,None]*(state[j]-state[i])
    np.add.at(state,i,flux)
    np.add.at(state,j,-flux)
