"""All effects driven by instantaneous measurements, independent of controller state."""
import math
from collections import defaultdict
import numpy as np
from .host import *
class Microphones:
    def __init__(self):
        self.random=np.random.default_rng(132)
        self.buffer=np.zeros((15500,2))
        self.prev={}
    def spatial(self,src,q,at):
        pos=np.asarray(q)
        for j,side in enumerate([-.09,.09]):
            r=np.linalg.norm(pos-[side,-.52,.54])
            start=at+int(48000*r/343.)
            self.buffer[start:start+len(src),j]+=src*(.79/r)*max(.48,1+(2*j-1)*pos[0]*.63)
    def sound(self,h):
        # modal impulse response of the support, liquid turbulence and cellular fracture
        rng=self.random
        for key,(J,T,peak,depth,p,n,start,end) in h.contacts.items():
            if 'edge' in key:continue
            change=max(0,J-self.prev.get(key,0))
            hard='knife' in key
            if p is None or change<(.017 if hard else .00024):continue
            if 'pad' in key:continue
            if h.tick==1 and not hard:continue
            freqs=([265,776,1375,3620] if 'world' in key else [349,910,2808,4800]) if hard else ([301,688,1171,2181] if 'tub' in key else [234,542,1061,2240])
            gain=min(.42,change*(.55 if hard else 290))
            t=np.arange(8400)/48000.
            wave=sum(np.sin(2*pi*f*t)*np.exp(-t*(27+19*j))/(1+.48*j) for j,f in enumerate(freqs))
            wave+=rng.normal(0,.48,len(t))*np.exp(-t*390)
            self.spatial(wave*gain,p,round(start*96))
        self.prev={k:r[0] for k,r in h.contacts.items()}
        shear=np.zeros(2400);spot=None
        for event,start,pos,power in h.events:
            if event=='shear':
                shear[start*96:(start+1)*96]=min(.32,math.sqrt(max(0,power))*.106);spot=pos
            elif event=='flow':
                n=rng.normal(size=2400);n[1:]+=.68*n[:-1]
                n*=.038*math.sqrt(power/120)
                for i in range(int(power*.035)):
                    j=rng.integers(1800);t=np.arange(580)/48000
                    n[j:j+580]+=.11*np.sin(2*pi*t*(rng.uniform(840,2850)+30000*t))*np.exp(-t*310)
                self.spatial(n,[pos[0],pos[1],h.impact_z*.001 if h.intercept else -.163],0)
            elif event=='break':
                t=np.arange(1400)/48000
                r=rng.normal(size=len(t));r[1:]+=.6*r[:-1]
                self.spatial(r*np.exp(-t*280)*math.sqrt(power)*.54,pos,start*96)
        if spot is not None:
            noise=rng.normal(size=2400)
            noise[1:]+=.8*noise[:-1]
            self.spatial(noise*shear,spot,0)
        pcm=np.rint(np.tanh(self.buffer[:2400]) * 31500).astype('<i2')
        self.buffer[:-2400]=self.buffer[2400:];self.buffer[-2400:]=0
        return pcm

@lru_cache(None)
def sizes(o):
    mm=parts()[o]
    return mm.extents
def read(h):
    zones=defaultdict(list)
    for o,contacts in h.loaded.items():
        if len(h.group(o))>1:continue
        for u in contacts:
            if u not in ('tub_a','tub_b','bin'):continue
            p,R=h.pose(o)
            q,D=(BIN,I) if u=='bin' else h.pose(u)
            y=D.T@(p+R@centre(o)-q)
            if abs(y[0])< (136 if u=='bin' else 100) and abs(y[1])<(60 if u=='bin' else 86) and 0<y[2]<32:
                zones[u].append(o)
    mass={o:body((o,))[0]*1000+h.film[o]-h.loss[o] for o in parts()}
    ends={o for o in mass if o.endswith(('tip','stem'))}
    trim=sum(mass[o] for o in ends if len(h.group(o))==1)
    waste=sum(mass[o] for o in ends if o in zones['bin'])
    on=zones['tub_a']+zones['tub_b']
    rings=[o for o in zones['tub_a'] if '_r' in o]
    sticks=[o for o in zones['tub_b'] if '_q' in o]
    P,R=h.pose('knife')
    point=P+R@V([113,0,22])-BLOCK
    depth=187-point[2] if abs(point[0])<27.5 and abs(point[1])<3 else 0.
    # During impact this is apparent weight. Check indication against the force
    # standard. Independently compare net and inventory after release.
    net=[x-(z or 0) for x,z in zip(h.loads,h.tare)]
    batch=sum(mass.values())+h.residue+h.drain+h.vapour+h.film['knife']
    widths=[float(sizes(o)[0]) for o in rings]
    obs=dict(stock_count=len(h.groups),joined_cuts=len(tuple(ordered()))-len(h.broken),wash_ml=sum(v for o,v in h.wash.items() if o in parts()),
        trim_g=trim,cut_N=h.press,tare_a_g=h.tare[0] or 0,tare_b_g=h.tare[1] or 0,lid_on_scale_g=sum(mass[o] for o in on if 'lid' in o),
        net_a_g=net[0],net_b_g=net[1],min_round_mm=min(widths,default=0.),max_round_mm=max(widths,default=0.),
        min_baton_length_mm=min((sizes(o)[0] for o in sticks),default=0.),max_baton_width_mm=max((np.linalg.norm(sizes(o)[1:]) for o in sticks),default=0.),
        scraps_on_scale_g=sum(mass[o] for o in ends if o in on),waste_captured_pct=100*waste/sum(mass[o] for o in ends),
        knife_residue_g=h.residue,block_depth_mm=max(0.,depth),balance_error_g=abs(batch-h.start_mass-h.tap),
        scale_error_g=max(abs(a-b) for a,b in zip(h.loads,h.raw)),rounds=len(set(rings)),batons=len(set(sticks)),
        mixed=len(on)-len(rings)-len(sticks)-len(ends.intersection(on)),inventory_a_g=sum(mass[o] for o in zones['tub_a']),inventory_b_g=sum(mass[o] for o in zones['tub_b']))
    return obs,zones,mass
