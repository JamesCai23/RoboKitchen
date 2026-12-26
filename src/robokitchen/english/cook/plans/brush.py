"""Finite glaze transferred by a physical tool in food-relative coordinates."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from . import salmon

# Rest position, usable glaze mass, ingredient, half-width and half-length.
LOADS = {
    '06C2':([-.532,-1.723,.942],32.,'glazing_egg',.032,.032),
    '05C4':([-.535,-1.62,.926],30.,'egg_yolk',.083,.055),
    '07C5':([-1.615,.270,.942],54.,'vegetable_oil',.042,.029),
    '10C5':([.458,.341,.926],39.,'brine',.152,.103),
    '10C2':([.504,.068,.930],20.,'egg',.025,.025),
}


class Brush:
    def __init__(self,spec):
        self.key = spec['id']
        self.start,self.stock,self.kind,self.w,self.d = LOADS[self.key]
        xx,yy = np.meshgrid(np.linspace(-.9,.9,15),np.linspace(-.9,.9,15))
        self.active = np.ones(xx.shape,bool) if self.kind=='brine' else xx**2+yy**2<=1.
        self.points = np.c_[xx[self.active]*self.w,yy[self.active]*self.d]
        count=1 if self.kind=='brine' else spec['portions']
        self.covered = np.zeros((count,len(self.points)),bool)
        self.prev = [None]*count
        self.peak = np.zeros(count)

    def sample(self,row,parts):
        tool = row['tools'][salmon.BRUSH]
        fmax = 0.
        for i,(p,v) in enumerate(zip(parts,row['pieces'],strict=True)):
            pair = '/'.join(sorted([p['name'],salmon.BRUSH]))
            history = self.prev[i]
            self.prev[i] = None
            if pair not in row['contacts']:
                continue
            impulse,pos = row['contacts'][pair]
            if pos is None or impulse<=.0007:
                continue
            mat = Rotation.from_quat(v['quat']).as_matrix()
            tip = mat.T@(np.asarray(tool['xyz_m'])-v['xyz'])
            hit = mat.T@(np.asarray(pos)-v['xyz'])
            orientation = mat.T@Rotation.from_quat(tool['quat']).as_matrix()
            if orientation[2,2]<.6 or hit[2]<.003 or np.linalg.norm(tip-hit)>.020:
                continue
            self.prev[i] = tip
            force = impulse/.05
            self.peak[i] = max(self.peak[i],force)
            fmax = max(fmax,force)
            if history is None:
                continue
            # Relative tangential travel and load are both required. A
            # stationary or free-air brush transfers nothing.
            travel = np.linalg.norm((tip-history)[:2])
            if travel<.00018:
                continue
            err = (self.points-tip[:2])@orientation[:2,:2]
            touch = (np.abs(err[:,0])<=.015)&(np.abs(err[:,1])<=.006)
            self.covered[i] |= touch
        share = self.covered.mean(axis=1)
        result = dict(brush_contact_N=float(fmax),coverage_min_frac=float(share.min()),
                      brush_retained_g=float(self.stock*(1.-share.mean())),
                      brush_deposited_g=float(self.stock*share.mean()))
        if self.kind in ('egg','glazing_egg'):
            result['glazed_count'] = int(sum(share>=.50))
        elif self.kind=='brine':
            result['oil_brine_ml']=float(37.5*share.mean())
        elif self.kind=='egg_yolk':
            result['glaze_coverage_frac'] = float(share.min())
        return result

    def append_lots(self,info,card,served):
        if self.kind=='brine':
            covered=float(self.covered.mean())
            # The 27 g in the dough and the 20 g in the dressing share a lot.
            oil=next(q for q in info['inputs'] if q['kind']=='olive_oil')
            oil['mass_g']+=20.
            oil['quantity']+=1.5
            out=next(q for q in info['outputs'] if q['id']==oil['id'])
            out['served_g']+=20.*covered if served else 0.
            out['retained_g']+=20.*(1.-covered if served else 1.)
            for kind,mass in [('topping_water',15.),('flaky_sea_salt',4.)]:
                tag=next(q for q in card['lots'] if q['kind']==kind and not q['derived'])
                plated=mass*covered if served else 0.
                info['inputs'].append(dict(tag,mass_g=mass))
                info['outputs'].append(dict(id=tag['id'],served_g=plated,
                    retained_g=mass-plated,evaporated_g=0.,waste_g=0.))
            info.update(brush_reservoir_g=self.stock,brush_covered_frac=self.covered.mean(axis=1),
                        brush_peak_N=self.peak)
            return
        tag = next(lot for lot in card['lots'] if not lot['derived'] and lot['kind']==self.kind)
        # Only the applied fraction may reach service. Retain brush inventory.
        total = {'glazing_egg':55.,'egg':55.,'egg_yolk':36.,'vegetable_oil':54.}[self.kind]
        plated = float(self.covered.mean())*self.stock if served else 0.
        info['inputs'].append(dict(tag,mass_g=total))
        info['outputs'].append(dict(id=tag['id'],served_g=plated,retained_g=total-plated,
                                    evaporated_g=0.,waste_g=0.))
        info['brush_reservoir_g'] = self.stock
        info['brush_covered_frac'] = self.covered.mean(axis=1)
        info['brush_peak_N'] = self.peak

    def colour(self,p,index,colour):
        from scipy.spatial import cKDTree
        if not self.covered[index].any():
            return colour
        _,idx = cKDTree(self.points).query(p.xyz[:,:2])
        wet = self.covered[index,idx] & (p.xyz[:,2]>.005)
        result = colour.copy()
        if self.kind=='brine':
            result[wet] *= [.998,.88,.66]
            salt = np.random.default_rng(105).random(len(wet))<.009
            result[wet&salt] = [.95,.91,.86]
        else:
            result[wet] *= [.998,.84,.56]
        return result

    def run(self,t):
        from ..wet.utensil import Guide
        g = Guide(t,salmon.BRUSH,salmon.TOOLS[salmon.BRUSH][0],[0.,0.,.078],[.016,.014,.073],4.2)
        original,rot = g.pos.copy(),g.rot.copy()
        g.go(t,'lift_brush',original+[0.,0.,.197])
        g.go(t,'orient_brush',original+[0.,0.,.224],np.eye(3))
        strokes = {'06C2':[-.010,.010],'10C5':np.linspace(-.137,.137,11),'10C2':[0.],'05C4':np.linspace(-.065,.065,6),'07C5':[-.019,.006,.024]}[self.key]
        for p in t.plan.parts:
            for x in strokes:
                c,r = t.k.read(p.name)
                height = p.height*.5
                if self.key=='07C5':
                    height = p.height*(.555*math.sqrt(1.-(x/self.w)**2)-.055)
                y = .71*self.d*math.sqrt(1.-(x/self.w)**2)
                if self.kind=='brine':
                    y=.094
                depth=.006 if self.key=='06C2' else .012
                target = c+r@np.array([x,-y,height-depth])
                g.go(t,'aim_brush',target+[0.,0.,.095])
                g.go(t,'lower_brush',target,duration=.7)
                g.go(t,'spread_glaze',target+2.*y*r[:,1],duration=max(1.,2.*y/.05))
                g.go(t,'withdraw_brush',target+2.*y*r[:,1]+[0.,0.,.095])
        g.go(t,'return_brush',original+[0.,0.,.224])
        g.go(t,'orient_brush',original+[0.,0.,.197],rot)
        g.go(t,'stow_brush',original)
        t.wait(.7,'settle_brush')
