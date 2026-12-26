"""Contact-driven curry coating and dilution, independent of action names.

These are conservative, dimensionless surface tracer inventories. They record
exposure to the original paste and finishing dairy, not a mass of extra food.
The coarse carrier masses and heat capacities remain in the food ledger.
"""
import numpy as np
from scipy.spatial.transform import Rotation

KEYS={'10C3':('sweet_potato','vegan_red_curry_paste','coconut_milk','spinach'),
      '06C1':('chicken_thigh','tikka_paste','chopped_tomatoes','greek_yogurt')}


def local_positions(row,pan):
    frame=row['tools'][pan]
    rotation=Rotation.from_quat(frame['quat']).as_matrix()
    x=np.array([p['xyz'] for p in row['pieces']])
    # Only material motion in the vessel frame should count as mixing.
    return (x-frame['xyz_m'])@rotation


class Coating:
    def __init__(self,obs,parts):
        self.key=obs.key
        def group(label):
            return obs.w[:,obs.keys.index(label)]>0
        self.main,self.paste,self.liquid,self.late=map(group,KEYS[self.key])
        self.cell={p.name:i for i,p in enumerate(parts)}
        self.capacity=np.array([p.grams for p in parts],float)**(2./3.)
        self.load=np.stack([self.paste,self.liquid,self.late],axis=1)*self.capacity[:,None]
        self.initial=self.load.sum(0)
        self.previous=None
        self.pressure_s=np.zeros(len(parts))
        self.before=np.zeros(len(parts))
        self.diluted=False
        self.work=0.
        self.turns=0
        self.exposure_s=0.
        self.maximum_error=0.
        self.golden=np.zeros(len(parts))
        self.onion=group('onion')

    def step(self,row,pan,in_pan,temperature,dt):
        xyz=local_positions(row,pan)
        relative=xyz-self.previous if self.previous is not None else np.zeros_like(xyz)
        self.previous=xyz
        self.diluted|=bool(np.any(in_pan&self.liquid))
        self.golden+=dt*np.maximum(0.,temperature-105.)*self.onion*in_pan
        links=[]
        touched=[]
        for pair,impulse in row['contacts_Ns'].items():
            if impulse<=1.e-8:continue
            a,b=pair.split('/')
            i,j=self.cell.get(a),self.cell.get(b)
            if i is not None and j is not None:
                if in_pan[i] and in_pan[j]:links.append((i,j))
            elif 'ENPaddle' in (a,b):
                n=i if i is not None else j
                if n is not None and in_pan[n] and impulse>.000025:
                    touched.append((n,impulse))
        moved=False
        if dt and touched:
            # Work proxy in joules, a scalar upper bound using the motion
            # of the loaded material. No work for a stationary spoon contact.
            work=sum(float(np.linalg.norm(relative[n]))*impulse/dt for n,impulse in touched)
            self.work+=work
            moved=work>1.e-6 and max(np.linalg.norm(relative[n]) for n,_ in touched)>.00016
        if moved and links:
            i,j=np.array(links,dtype=int).T
            travel=np.linalg.norm(relative[i]-relative[j],axis=1)
            # Conservative pair fluxes, bounded by per-site capacity even
            # when a cell has many simultaneous impulse contacts.
            s=np.clip((travel-.000045)/.003,0.,1.)
            if s.any():
                self.turns+=1
                self.exposure_s+=dt
                rate=np.minimum(self.capacity[i],self.capacity[j])*s*min(.48,dt*7.)
                budget=np.bincount(np.r_[i,j],weights=np.r_[rate,rate],minlength=len(in_pan))
                scale=np.minimum(1.,.48*self.capacity/np.maximum(budget,1.e-12))
                rate*=np.minimum(scale[i],scale[j])
                c=self.load/self.capacity[:,None]
                flux=rate[:,None]*(c[j]-c[i])
                np.add.at(self.load,i,flux)
                np.add.at(self.load,j,-flux)
                if not self.diluted:
                    positive=np.bincount(np.r_[i,j],weights=np.r_[s,s],minlength=len(in_pan))>0.
                    concentration=self.load[:,0]/self.capacity
                    self.pressure_s+=dt*(positive&self.main&(concentration>.012))
                    self.before=np.maximum(self.before,concentration*self.main)
        err=float(np.max(np.abs(self.load.sum(0)-self.initial)))
        self.maximum_error=max(err,self.maximum_error)
        if err>1.e-8 or self.load.min()<-1.e-9 or np.any(self.load.sum(1)>self.capacity+1.e-8):
            raise ValueError('non-conservative curry film')
        entered=self.main&in_pan
        coated=(self.pressure_s>=.10)&(self.before>.012)
        return dict(paste_coated_frac=float(np.sum(coated&self.main)/np.sum(self.main)),
                    paste_coated_in_pan=int(np.sum(coated&entered)),
                    loaded_shear_s=self.exposure_s,loaded_shear_bound_J=self.work,
                    onion_golden_frac=float(np.mean(-np.expm1(-self.golden[self.onion]/3800.))),
                    paste_on_chunk_share=float(self.load[self.main,0].sum()/self.initial[0]),
                    paste_in_liquid_share=float(self.load[self.liquid,0].sum()/self.initial[0]),
                    film_error=err)

    def record(self):
        return dict(tracers=self.load/self.initial,press_s=self.pressure_s[self.main],
                    before_dilution_peak=self.before[self.main],diluted=self.diluted)

    def apply_color(self,parts):
        conc=self.load/self.capacity[:,None]
        # Transfer red curry pigment into a light sauce and over each
        # exposed cut. No colour travels across empty space.
        for i,p in enumerate(parts):
            red,liquid,late=conc[i]
            p.curry_tint=0.
            p.tint_rgb=np.array(p.rgb,dtype=float)
            if self.main[i]:
                p.curry_tint=float(-np.expm1(-9.*red))
            elif self.onion[i]:
                brown=1.-np.exp(-self.golden[i]/3800.)
                p.tint_rgb=(1.-brown)*np.array([.958,.909,.747])+brown*np.array([.674,.358,.084])
            if not (self.main[i] or self.paste[i] or self.late[i]):
                w=-np.expm1(-10.*red)
                p.tint_rgb=p.tint_rgb*(1.-w)+np.array([.931,.455,.087])*w
            if self.key=='06C1' and self.liquid[i]:
                yogurt=-np.expm1(-5.*late)
                p.tint_rgb=p.tint_rgb*(1.-yogurt)+np.array([.99,.784,.524])*yogurt
