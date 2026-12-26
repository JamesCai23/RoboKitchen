"""07C4 contact-based heat balance, covered hydration and breakable vegetable assessment."""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
from pathlib import Path
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from robokitchen.english.cook.bodies import Part

RULE = _recipe_rules()['07C4']
KEYS = ('grain','stock','onion','pepper','cucumber','feta','pesto','nuts')
GRAMS = (100.,200.,26.,104.,128.,50.,30.,18.)
COUNTS = (10,16,16,8,16,10,4,14)
COLORS = ((.96,.836,.56),(.99,.776,.313),(.529,.77,.234),(.945,.211,.047),
          (.686,.849,.406),(.972,.962,.855),(.284,.418,.083),(.87,.732,.49))
POT,BOWL,COVER,CHOP,FORK,BOARD = 'Saucier','ENDish','ENLid','ENBlade','ENFork','ENCuttingTray'
VIALS = {'grain':'ENMix','feta':'ENCheese','pesto':'ENPesto','nuts':'ENNuts'}
TOOLS = [POT,BOWL,COVER,CHOP,FORK,BOARD,*VIALS.values()]
GROUP = np.repeat(KEYS,COUNTS)
MASK = {k:GROUP==k for k in KEYS}
GR = MASK['grain']
ST = MASK['stock']
NAME = [f'EN{k.title()}{i:02}' for k,n in zip(KEYS,COUNTS) for i in range(n)]
W = np.repeat(np.array(GRAMS)/COUNTS,COUNTS)
# The recipe uses two stems, a split half cucumber and one cored pepper.
CUTS = {k:np.flatnonzero(MASK[k]).reshape(-1,8) for k in ('onion','pepper','cucumber')}
PITCH = .015
I,J = np.concatenate([np.stack([a[:,:-1],a[:,1:]],axis=-1).reshape(-1,2) for a in CUTS.values()]).T

def new_batch():
    radii = np.repeat([.012,.0138,.007,.021,.011,.009,.012,.007],COUNTS)
    return [Part(n,w,r,2*r,col,k) for n,w,r,col,k in zip(NAME,W,radii,np.repeat(COLORS,COUNTS,axis=0),GROUP)]


def reachable(links,body):
    seen = {body}
    while True:
        n = len(seen)
        seen.update(k for k in NAME if links[k]&seen)
        if len(seen)==n:
            return np.array([k in seen for k in NAME])


def cover_area(offset,r=.124,b=.113):
    """Overlap between lid and open bowl as a fraction of bowl aperture."""
    if offset>=r+b:
        return 0.
    if offset<=abs(r-b):
        return min(1.,(r/b)**2)
    x = (offset**2+b*b-r*r)/(2*offset)
    return float(np.clip((r*r*math.acos((offset-x)/r)+b*b*math.acos(x/b)
                           -offset*math.sqrt(max(0.,b*b-x*x)))/(math.pi*b*b),0,1))


class SaladState:
    def __init__(self):
        self.xyz = None
        self.temp = np.full(len(NAME),22.)
        self.arrival = np.full(len(NAME),-1.)
        self.broken = np.zeros(len(I),bool)
        self.sliced = self.broken.copy()
        self.touched = self.broken.copy()
        self.last_blade_s = np.full(len(I),-np.inf)
        self.covered_s = 0.
        self.absorbed = np.zeros(len(NAME))
        self.bowl = np.zeros(len(NAME),bool)
        self.pot = self.bowl.copy()
        self.tool_contacts = {k:0. for k in (CHOP,FORK)}
        self.dose_J = 0.
        self.air_J = 0.
        self.pesto_fork_s = 0.

    def reduce(self,row):
        x = np.array([p['xyz'] for p in row['pieces']])
        dt = .05 if self.xyz is not None else 0.
        speed = np.linalg.norm(x-self.xyz,axis=1)/dt if dt else np.zeros(len(x))
        self.xyz=x
        tools = row['tools']
        def at(k):
            return np.array(tools[k]['xyz_m'])
        def mat(k):
            return Rotation.from_quat(tools[k]['quat']).as_matrix()
        links = {k:set() for k in NAME}
        pulse = {}
        for pair,imp in row['contacts_Ns'].items():
            if imp<=1e-9:
                continue
            a,b = pair.split('/')
            pulse[a,b]=pulse[b,a]=imp
            if a in links: links[a].add(b)
            if b in links: links[b].add(a)
        rel = (x-at(BOWL))@mat(BOWL)
        self.bowl = reachable(links,BOWL)&(np.linalg.norm(rel[:,:2],axis=1)<.119)&(abs(rel[:,2])<.11)
        self.pot = reachable(links,POT)&(np.linalg.norm((x-at(POT))@mat(POT)[:,:2],axis=1)<.116)
        self.arrival[(self.arrival<0)&self.bowl]=row['t']
        lid = (at(COVER)-at(BOWL))@mat(BOWL)
        normal = np.dot(mat(BOWL)[:,2],mat(COVER)[:,2])
        coverage = cover_area(np.linalg.norm(lid[:2]))*max(0.,float(normal)) if (
              (COVER,BOWL) in pulse and abs(lid[2]-.078)<.01) else 0.
        coverage = min(1.,coverage)
        if coverage>=.85 and self.bowl[GR].all() and self.bowl[ST].mean()>=.9:
            self.covered_s+=dt
        # Conduction only at actual metal contacts. Neighbours share conservative flux.
        heatcap = W*np.where(GR,1.65,np.where(ST,4.18,3.45))
        touch = np.array([POT in links[n] for n in NAME])
        dose = touch*ST*(row['pan_C']-self.temp)*1.23*dt
        self.dose_J += dose.sum()
        i,j = cKDTree(x).query_pairs(.041,output_type='ndarray').T
        connected = (self.bowl[i]&self.bowl[j])|(self.pot[i]&self.pot[j])
        i,j = i[connected],j[connected]
        flux = .65*dt*(self.temp[j]-self.temp[i])
        internal = np.zeros_like(dose)
        np.add.at(internal,i,flux)
        np.add.at(internal,j,-flux)
        air = dt*(self.temp-22)*.019*(1.-self.bowl*coverage*.72)
        self.air_J+=air.sum()
        self.temp += (dose+internal-air)/heatcap
        # First-order water uptake at contact with a connected grain bed.
        # Warmer stock accelerates absorption. No time-in-phase credit.
        wet = self.bowl&ST
        fraction = self.bowl[GR].mean()
        rate = .0068*np.clip((self.temp[wet]-29.)/22,0.,1.8)*fraction
        self.absorbed[wet] += (W[wet]-self.absorbed[wet])*(-np.expm1(-rate*dt))
        # Use the measured distortion of paired seam anchors, not an action
        # name or a blade target, to distinguish a fracture from a translation.
        r = Rotation.from_quat([p['quat'] for p in row['pieces']]).as_matrix()
        opening = np.linalg.norm(x[I]-x[J]+(r[I,:,0]+r[J,:,0])*PITCH/2,axis=1)
        blade = (at(CHOP)-at(BOARD))@mat(BOARD)
        midpoint = ((x[I]+x[J])*.5-at(BOARD))@mat(BOARD)
        cut = np.array([CHOP in links[n] for n in NAME])
        # Do not credit a later fracture caused by tipping or serving. Allow
        # at most two sensor intervals after a measured tool impulse, with
        # blade and seam still co-located on the actual board.
        under=(abs(midpoint[:,0]-blade[0])<.010)&(abs(midpoint[:,1]-blade[1])<.073)
        under &= (abs(blade[2])<.030)&(abs(midpoint[:,2])<.027)
        hit=(~self.broken)&(cut[I]|cut[J])&under
        self.touched |= hit
        self.last_blade_s[hit]=row['t']
        fracture=(~self.broken)&(opening>.0025)
        self.sliced |= fracture&under&((row['t']-self.last_blade_s)<=.100001)
        self.broken |= fracture
        cut_counts = {}
        for k,arrays in CUTS.items():
            total=0
            for group in arrays:
                opened = self.sliced[np.isin(I,group)]
                ends = np.r_[True,opened]&np.r_[opened,True]
                total += int(np.sum(ends&self.bowl[group]))
            cut_counts[k] = total
        for tool in self.tool_contacts:
            self.tool_contacts[tool] += sum(pulse.get((tool,n),0.) for n in NAME)
        force = sum(pulse.get((FORK,n),0.) for n,ok in zip(NAME,self.bowl) if ok)/.05
        if force>.05 and (self.bowl&MASK['pesto']).any():
            self.pesto_fork_s += dt
        base = self.bowl&(GR|ST)
        top = float(np.percentile(rel[base,2],60)) if base.any() else .1
        stock_ml = float(W[wet].sum()) if fraction>.8 else 0.
        self.signals = dict(active_power_W=row['power_W'],stock_C=float(self.temp[wet if wet.any() else ST].mean()),
            stock_in_grain_ml=stock_ml,grain_bowl_frac=float(fraction),lid_cover_frac=coverage,
            free_stock_ml=float((W[wet]-self.absorbed[wet]).sum()),
            grain_hydrated_frac=float(np.clip(self.absorbed[wet].sum()/200,0.,1.)),
            fork_contact_N=force,cucumber_cube_count=cut_counts['cucumber'],onion_ring_count=cut_counts['onion'],
            pepper_slice_count=cut_counts['pepper'],feta_crumb_count=int(self.bowl[MASK['feta']].sum()),
            pine_nut_top_frac=float((self.bowl&(rel[:,2]>top))[MASK['nuts']].mean()),
            support_fraction=float(self.bowl.mean()),max_speed_m_s=float(speed.max()),
            unheld_fraction=float(np.mean([p['peak_N']==0. for p in row['pieces']])))
        return float(dose.sum())

    def allocation(self):
        return [dict(id=l['id'],served_g=float(W[m&self.bowl].sum()),retained_g=float(W[m&self.pot&~self.bowl].sum()),
                    waste_g=float(W[m&~(self.bowl|self.pot)].sum()),evaporated_g=0.)
                for l,m in zip(RULE['lots'],MASK.values())]

    def manifest(self):
        return dict(task_id='07C4',variant='salad',recipe_url=RULE['source']['recipe_url'],
                inputs=[dict(l,mass_g=g) for l,g in zip(RULE['lots'],GRAMS)],outputs=self.allocation(),
                lot_ids=[l['id'] for l in RULE['lots']],ingredient_piece_g=dict(zip(NAME,np.column_stack(list(MASK.values()))*W[:,None])),
                peak_coverage_time_s=self.covered_s,assisted_bodies=[n for n in TOOLS if n!=BOWL],
                absorbed_g=float(self.absorbed.sum()),heat_from_saucier_J=self.dose_J,air_J=self.air_J,
                fracture_count=int(self.broken.sum()),blade_fracture_count=int(self.sliced.sum()))
