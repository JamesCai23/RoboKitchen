"""Reconstruct loaded pastry strokes and per-lid pressure in the substrate frame."""
import math
from .physical import hit, local
from .salad import _axis

# Stock on the brush, entire ingredient allotment, film half-extents in metres.
LOADS = {
    '05C4': (30.,36.,.083,.055), '06C2': (32.,55.,.032,.032),
    '07C5': (54.,54.,.042,.029), '10C2': (20.,55.,.025,.025), '10C5': (39.,39.,.152,.103),
}
BRUSH='ENBastingBrush'
FORK='ENTastingFork'


def _at(row,name,piece,tool,minimum):
    j,point=row['contacts'].get('/'.join(sorted((name,tool))),(0.,None))
    if point is None or j<minimum:
        return None
    tool=row['tools'][tool]
    q=piece['quat']
    if not math.isclose(math.hypot(*tool['quat']),1,abs_tol=1.e-5):
        raise ValueError('invalid pastry tool orientation')
    a=local(tool['xyz_m'],piece['xyz'],q)
    b=local(point,piece['xyz'],q)
    x=local(_axis(tool['quat'],0),(0.,0.,0.),q)
    z=local(_axis(tool['quat'],2),(0.,0.,0.),q)
    y=(z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0])
    return j,a,b,x,y,z


class Glaze:
    def __init__(self,meta):
        self.key=meta['key']
        self.stock,self.separate,w,d=LOADS[self.key]
        self.names=[p['name'] for p in meta['parts']]
        self.n=len(self.names)
        if self.stock!=meta['brush_reservoir_g'] or not self.n or meta['dt_s']!=.05:
            raise ValueError('wrong brush charge or sample clock')
        lattice=[.9*j/7 for j in range(-7,8)]
        self.points=[(x*w,y*d) for y in lattice for x in lattice
                     if self.key=='10C5' or x*x+y*y<=1.]
        self.marked=[set() for _ in self.names]
        self.previous=[None]*self.n
        self.peak=[0.]*self.n
        self.covered=[0.]*self.n
        self.loaded=False
        self.pie=bool(meta.get('pie_lids'))
        if self.pie:
            if self.key!='06C2' or self.n!=16 or meta['pie_lids']['version']!='pie-lid-1':
                raise ValueError('unknown pastry pressure fixture')
            self.rims=[[0.]*4 for _ in self.names]
            self.vents=[0.]*self.n

    def _brush(self,row,index):
        history=self.previous[index]
        self.previous[index]=None
        contact=_at(row,self.names[index],row['pieces'][index],BRUSH,.0007)
        if not contact:
            return 0.
        j,a,b,x,y,z=contact
        if j<=.0007 or z[2]<.6 or b[2]<.003 or math.dist(a,b)>.020:
            return 0.
        self.previous[index]=a
        self.peak[index]=max(self.peak[index],j/.05)
        if history and math.dist(a[:2],history[:2])>=.00018:
            for i,(u,v) in enumerate(self.points):
                dx,dy=u-a[0],v-a[1]
                if abs(dx*x[0]+dy*x[1])<=.015 and abs(dx*y[0]+dy*y[1])<=.006:
                    self.marked[index].add(i)
            self.covered[index]=len(self.marked[index])/len(self.points)
        return j/.05

    def _fork(self,row,index):
        name=self.names[index]
        if hit(row,name,'ENMix')<=1.e-9:
            return 0.
        contact=_at(row,name,row['pieces'][index],FORK,.005)
        if not contact:
            return 0.
        j,a,b,x,_,z=contact
        if z[2]<.88 or b[2]<.005 or math.dist(a,b)>.015:
            return 0.
        load=min(.032,j)-.004
        r=math.hypot(*a[:2])
        if .019<r<.030 and .018<math.hypot(*b[:2])<.033:
            k=round(math.atan2(a[1],a[0])*2/math.pi)%4
            u,v=((1,0),(0,1),(-1,0),(0,-1))[k]
            if u*a[0]+v*a[1]>.9*r and abs(u*x[0]+v*x[1])<.40:
                self.rims[index][k]+=load
        elif r<.005 and min(self.rims[index])>=.025 and self.covered[index]>=.50:
            self.vents[index]+=load
        return j/.05

    def step(self,row,on_rack):
        self.loaded|=on_rack
        force=pressure=0.
        if not self.loaded and row['time_s']>0:
            for i in range(self.n):
                force=max(force,self._brush(row,i))
                if self.pie:
                    pressure=max(pressure,self._fork(row,i))
        applied=self.stock*sum(self.covered)/self.n
        measured=dict(brush_contact_N=force,coverage_min_frac=min(self.covered),
                      brush_retained_g=self.stock-applied,brush_deposited_g=applied)
        if self.key in ('06C2','10C2'):
            measured['glazed_count']=sum(x>=.50 for x in self.covered)
        elif self.key=='10C5':
            measured['oil_brine_ml']=37.5*applied/self.stock
        elif self.key=='05C4':
            measured['glaze_coverage_frac']=min(self.covered)
        if self.pie:
            measured.update(crimp_force_N=pressure,
                            sealed_lid_count=sum(min(r)>=.025 for r in self.rims),
                            vented_count=sum(x>=.030 for x in self.vents))
        return measured

    def finish(self,meta,info,errors):
        if (math.dist(meta['brush_covered_frac'],self.covered)>1.e-6 or
                math.dist(meta['brush_peak_N'],self.peak)>1.e-5):
            errors.append('unsupported brush outcome')
        info.update(brush_coverage_frac=self.covered,brush_peak_N=self.peak,
                    brush_charge_g=self.stock,entire_glaze_lot_g=self.separate)
        if self.pie:
            d=meta['pie_lids']
            if (len(d['rim_Ns'])!=16 or any(math.dist(r,v)>1.e-6 for r,v in zip(self.rims,d['rim_Ns']))
                    or math.dist(self.vents,d['vent_Ns'])>1.e-6 or d['tool']!=FORK):
                errors.append('unsupported lid pressure')
            done=all(min(r)>=.025 for r in self.rims) and min(self.vents)>=.030
            if self.loaded and d['formed_before_baking'] is not done:
                errors.append('wrong pastry preparation sequence')
            info.update(rim_Ns=self.rims,vent_Ns=self.vents,lids_formed_before_load=done and self.loaded,
                        lid_scope='pressure footprint on a rigid lid, airtightness and cut depth unmeasured')
