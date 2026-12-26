"""04C3. The room's free casserole lid, liquor, stock and loaded stirring.

The lid is never constrained to the pot. Coverage and weight transfer are
separate measurements. The thermal closure represents reduced net evaporation
in the covered vessel, not a resolved vapour or pressure simulation.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .wet.utensil import Guide

LID='CasseroleLid'
PAN='Casserole'
SPOON='ENPaddle'
TOOLS=[LID,PAN]
RIM=.105
LID_RADIUS=.112
MOUTH=.099
LID_KG=.411
NOMINAL_S=5400.
STIR_SPAN=1080.


def pair(row,a,b):
    return float(row['contacts_Ns'].get('/'.join(sorted((a,b))),0.))


def geometry(row):
    """Free lid load in N, projected area fraction and supported coverage."""
    from .couscous.model import cover_area
    obj=row['tools']
    pan,lid=obj[PAN],obj[LID]
    orient=Rotation.from_quat(pan['quat']).as_matrix()
    normal=Rotation.from_quat(lid['quat']).as_matrix()[:,2]
    rel=orient.T@(np.asarray(lid['xyz_m'])-pan['xyz_m'])
    cosine=float(normal@orient[:,2])
    load=pair(row,LID,PAN)/.05
    coverage=float(cover_area(math.hypot(*rel[:2]),LID_RADIUS,MOUTH)*abs(cosine))
    # A nearby hovering disk still blocks open reduction but earns no simmer.
    cover=float(np.clip(coverage,0.,1.)) if RIM-.004<=rel[2]<=RIM+.08 else 0.
    seated=(load>.4 and abs(rel[2]-RIM)<.0035 and cosine>.992 and orient[2,2]>.985
            and (row.get('fixture') or {}).get('body') not in (LID,PAN))
    return load,cover,cover if seated else 0.


def convection(temp,inside,grams,dt):
    """Conservative convective coupling within the liquid-supported portion."""
    mass=grams*inside
    if not mass.any():return np.zeros_like(temp)
    mean=float(temp@mass/mass.sum())
    return (mean-temp)*mass*3.6*(-math.expm1(-dt/34.))


class Pot:
    def __init__(self,course):
        obs=course.observations
        self.weights={name:obs.w[:,i].copy() for i,name in enumerate(obs.keys)}
        liquor=np.array([p.group=='bean liquor' for p in course.parts])
        self.weights['bean_liquor']=self.weights['canned_kidney_beans']*liquor
        self.initial=np.asarray([p.grams for p in course.parts])
        self.names=[p.name for p in course.parts]
        self.covered=self.overdue=self.hottest=self.reduction=0.
        self.continuous=self.active=self.stirred=0.
        self.previous=None
        self.last=None
        self.cycles=0
        self.was_covered=False
        self.tender=np.zeros(len(course.parts))
        self.boiled=False

    def read(self,row,parts,inside,served,dt,geo):
        t=float(row['time_s'])
        load,cover,seated=geo
        remaining=1.-np.asarray([p.vapor for p in parts])/self.initial
        def frac(kind,mask=inside):
            weights=self.weights[kind]
            return float(weights@(mask*remaining)/weights.sum())
        stock=frac('vegetable_stock')
        brine=frac('bean_liquor')
        liquid=self.weights['vegetable_stock']+self.weights['chopped_tomatoes']
        wet=inside*remaining*liquid
        temp=np.array([p.C for p in parts])
        core=np.array([p.core for p in parts])
        sauce=float(temp@wet/wet.sum()) if wet.sum()>0 else 22.
        lime=frac('lime')
        spoon=np.asarray(row['tools'][SPOON]['xyz_m'])-row['tools'][PAN]['xyz_m']
        speed=np.linalg.norm(spoon-self.previous)/dt if dt and self.previous is not None else 0.
        self.previous=spoon
        force=sum(pair(row,SPOON,self.names[i]) for i in np.flatnonzero(inside))/.05
        moving=bool(.012<speed<.75 and force>.035 and np.linalg.norm(spoon[:2])<MOUTH
                    and 0.<spoon[2]<RIM and cover<.10)
        loaded=min(frac('puy_lentils'),frac('red_lentils'),brine)>=.85 and stock>=.72 and lime<=.02
        if loaded:
            self.hottest=max(self.hottest,sauce)
            self.boiled |= sauce>=95.
        hot=loaded and self.boiled and 88.<=sauce<=102. and row['pan_C']>=88.
        good=hot and seated>=.95
        if good:
            if self.last is None:self.last=t-dt
            self.covered+=dt
        if seated>=.95 and not self.was_covered:
            self.cycles+=1
        self.was_covered=seated>=.95
        if inside.any() and stock>.55:
            self.tender+=dt*inside*np.clip((core-75.)/16.,0.,1.)
        if self.last is not None and self.covered<NOMINAL_S-.01:
            self.overdue=max(self.overdue,t-self.last)
            self.active=self.active+dt if moving else 0.
            if self.active>=.10:
                self.last=t
                self.stirred+=dt
        if self.covered>=5300. and cover<=.10 and sauce>=80. and lime<=.02:
            self.continuous+=dt
            self.reduction=max(self.reduction,self.continuous)
        else:self.continuous=0.
        dose=self.weights['puy_lentils']+self.weights['red_lentils']
        soft=float(dose@((inside|served)*(-np.expm1(-self.tender/1500.)))/dose.sum())
        return dict(lid_contact_N=load,lid_cover_frac=cover,lid_seated_frac=seated,
                covered_simmer_s=self.covered,longest_stir_gap_s=self.overdue,bean_brine_pan_frac=brine,
                sauce_C=sauce,lime_pan_frac=lime,lime_pan_or_served_frac=frac('lime',inside|served),
                lentil_soft_frac=soft,carrot_pan_frac=frac('carrot'),stock_pan_frac=stock,
                hot_lid_s=float(good)*dt,loaded_paddle_N=force,loaded_stir_s=self.stirred,
                sauce_near_boil=float(self.boiled),uncovered_reduction_s=self.reduction)

    def record(self):
        return dict(covered_simmer_s=self.covered,peak_liquid_C=self.hottest,
                    longest_stir_gap_s=self.overdue,loaded_stir_s=self.stirred,
                    uncovered_reduction_s=self.reduction,seatings=self.cycles,
                    vessel=PAN,lid=LID,rim_m=RIM,radius_m=LID_RADIUS,open_radius_m=MOUTH,
                    brine='The measured liquor is a separate fraction of the 400 g canned lot.',
                    approximation='Empirical heat-dependent lentil softening and reduced net evaporation.')


def move(t,course,close):
    g=Guide(t,LID,LID_KG,[0.,0.,.015],[.082,.082,.03],13.)
    g.stiff=True
    phase='seat_lid' if close else 'park_lid'
    dest=t.pos(PAN)+[0.,0.,RIM+.0013] if close else course.lid_start+[0.,0.,.0008]
    # Lift clear of standing jugs before traversing this side of the counter.
    for waypoint in ([*g.pos[:2],1.217],[*dest[:2],1.217],dest+[0.,0.,.019],dest):
        g.go(t,phase,waypoint,np.eye(3),speed=.35)
    t.wait(1.,'release_lid')


def simmer(t,course,short=False):
    """All branches cover, uncover, use the paddle, reduce and finish."""
    state=course.chilli
    data=lambda:t.row['food_signals']
    if not short:
        for _ in range(20*530):
            if state.boiled:break
            t.target=min(154.,117.+.85*(100.-data()['sauce_C']))
            t.tick('bring_to_boil')
        t.capture('boil_check')
    for j in range(1 if short else 5):
        move(t,course,True)
        if data()['lid_seated_frac']<.95:
            move(t,course,False)
            move(t,course,True)
        t.capture(f'covered{j}')
        if short:
            t.wait(5.,'lid_hold')
        else:
            start=state.covered
            for step in range(20*1140):
                if state.covered-start>=STIR_SPAN-.001:break
                if step>=20*45 and (not state.boiled or state.covered-start<1.):break
                t.target=float(np.clip(102.+1.2*(93.-data()['sauce_C']),96.,140.))
                t.tick('covered_simmer')
        move(t,course,False)
        t.capture(f'uncovered{j}')
        if data()['lid_cover_frac']>.10:
            raise RuntimeError('Lid obstructs stirring after attempted return')
        course.stir(t,3. if short else 9.)
        t.capture(f'stirred{j}')
        if not short and state.covered-start<1.:break
    if not short and state.covered>=5300.:
        t.target=113.
        for n in range(3):
            t.wait(295.,'open_reduction')
            if n<2:course.stir(t,7.)
    else:
        t.wait(5.,'open_reduction')
    t.capture('reduced')
