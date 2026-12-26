"""05C5 material ledger and appliance-stage diagnostic. No full task claim."""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
import os
import math
import json
import numpy as np

from ..bodies import Part,ring,saucer,spawn
from ..wet.geometry import cup,particle
from .mousse_state import SHELF
from .micro_site import CASE,DOOR,DIAL,PLATE,world,rotation,ANGLE,install
from .microwave import STIR,Chamber,install_paddle

RULES=_recipe_rules()['05C5']
BLOCKED=('Appliance diagnostic only. Egg foam formation, progressive folding, glass filling, '
         '7200 s refrigeration and topping have not been completed.')
# Rounded chocolate pieces, six whites, two sugar masses, four portions of
# cream and four small bundles of chocolate shavings. Origin at the vessel base.
INGREDIENTS=(
    ('ENMix',(-.235,-1.43,.916),1.34,15,10.,.014,.013,(.24,.10,.07)),
    ('ENWhites',(-.45,-1.43,.916),1.44,6,33.,.0197,.0394,(.96,.94,.81)),
    ('ENSugarCup',(-.65,-1.43,.916),.90,2,12.5,.015,.030,(.93,.82,.63)),
    ('ENCreamCup',(-.45,-1.68,.916),1.06,4,15.,.015,.030,(.99,.97,.88)),
    ('ENShavingsCup',(-.65,-1.68,.916),.80,4,2.,.009,.018,(.25,.13,.07)),
)
GLASSES=tuple('ENGlass%02d'%i for i in range(4))
TRAY=(-.232,-1.68,.916)
MASS=np.array([q[3]*q[4] for q in INGREDIENTS])


class Mousse:
    plate='ENDish'
    tools=[*(x[0] for x in INGREDIENTS),*GLASSES,plate,'leftDoor','rightDoor',CASE,DOOR,DIAL,STIR]
    blocked=BLOCKED
    limits=[BLOCKED,
            'Original toaster shell converted at reset and mounted 220 mm back in the private USD session.',
            'Virtual 680 W source from measured door, dial and bowl contact. Absorption 49%, no EM field solve.',
            'Chocolate has separate enthalpy and latent heat but each material parcel retains its rigid collision proxy.',
            'Tool assistance restricted to the cup and stirring paddle. No food commands.']

    def __init__(self,spec):
        self.spec=spec
        self.parts=[]
        self.micro=Chamber()
        self.pulses=int(os.environ.get('EN_MICRO_PULSES','2'))
        if self.pulses not in (1,2):
            raise ValueError('expected EN_MICRO_PULSES 1 or 2')
        self.failure=None
        self.carrier=None
        self.sources=[]
        self.centers=[]
        for group,(cup_name,origin,scale,n,g,r,h,rgb) in enumerate(INGREDIENTS):
            for i in range(n):
                if group==0:
                    j=i%7
                    xy=np.array([0.,0.]) if j==0 else ring(6,.031)[j-1]
                    dz=.0145*(i//7)
                else:
                    xy=ring(n,(.041 if group==1 else .027 if group==3 else .017))[i]
                    dz=0.
                self.centers.append(np.array(origin)+[*xy,dz+h/2+.001])
                self.parts.append(Part(f'ENMousse{group}_{i:02d}',g,r,h,rgb,
                                  RULES['lots'][group]['kind']))
                self.sources.append(np.eye(5)[group]*g)
        self.sources=np.asarray(self.sources)
        self.glasses=np.zeros((4,5))
        self.remaining=self.sources.sum(0)
        self.loss=np.zeros(5)
        self.vapor=np.zeros(5)
        self.assert_balance()

    def assert_balance(self):
        sums=self.remaining+self.glasses.sum(0)+self.loss+self.vapor
        if np.min(self.glasses)<0 or self.remaining.min() < 0 or not np.allclose(sums,MASS,atol=1.e-7,rtol=0):
            raise ValueError('unbalanced mousse batch')
        return sums-MASS

    def install(self,stage,k,usd_only=False):
        if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
            raise RuntimeError('session layer required')
        self.drives=install(stage,usd_only)
        install_paddle(stage,usd_only)
        for vessel,origin,scale,*_ in INGREDIENTS:
            cup(stage,vessel,origin,usd_only,scale=scale,scale_z=.88)
        saucer(stage,self.plate,TRAY,.122,.012,usd_only)
        for n,(x,y) in zip(GLASSES,ring(4,.061,np.pi/4)):
            cup(stage,n,np.asarray(TRAY)+[x,y,.006],usd_only,scale=.58,scale_z=.78)
        for i,(p,c) in enumerate(zip(self.parts,self.centers)):
            if i<15:
                spawn(stage,p,c,i+110,usd_only)
            else:
                particle(stage,p,c,usd_only)

    def measurements(self,t):
        from .raw import observed
        return dict(**observed(t),variant='mousse-microwave',task_id='05C5',blocked=self.blocked,
                    diagnostic=True,partial_failure=self.failure,pulses=self.micro.intervals,
                    actual_stirs=self.micro.stirs,virtual_source_J=self.micro.energy,
                    absorbed_J=self.micro.absorbed,assisted_bodies=['ENMix',STIR],
                    session_drives=[DOOR,DIAL],
                    recipe_url=RULES['source']['recipe_url'],
                    inputs=[dict(l,mass_g=float(m)) for l,m in zip(RULES['lots'],MASS)],
                    outputs=[dict(id=l['id'],served_g=0.,retained_g=float(m),waste_g=0.,evaporated_g=0.)
                             for l,m in zip(RULES['lots'],self.remaining)],
                    glass_lots_g=self.glasses.tolist(),material_balance_g=self.assert_balance().tolist(),
                    ingredient_piece_g=dict(zip((p.name for p in self.parts),self.sources.tolist())),
                    cold_shelf_m=SHELF)

    def paint(self,t):
        from .micro_skin import draw
        return draw(self,t)

    def view(self,t,site,tag):
        if site!='micro':
            return
        at=np.array(t.row['micro_xyz'])
        t.k.eye=at+rotation(ANGLE)@np.array([.049,-.565,.12])
        d=at-t.k.eye
        t.k.yaw=math.atan2(d[0],d[1])
        t.k.pitch=math.atan2(d[2],np.linalg.norm(d[:2]))
        t.k.fov=54.

    def respond(self,t,row):
        row['cold_C']=float(t.k.live.model.cold_C)
        row['door_fraction']=[float(t.k.live.state[n]) for n in ('leftDoor','rightDoor')]
        row['cold_xyz']=SHELF
        row['glass_lots_g']=self.glasses.tolist()
        row['micro_xyz']=world(PLATE+[0.,0.,.050]).tolist()
        g=self.carrier
        if g is not None and g.n:
            row['fixture']=dict(body=g.tray,peak_N=g.peak,force_N=(g.net/g.n).tolist(),
                                moment_Nm=(g.torque/g.n).tolist(),cap_N=g.cap)
            t.peak=max(t.peak,g.peak)
        state=self.micro
        row['micro']=state.advance(row)
        row['heat_J']=state.heat_J
        row['food_signals']={k:row['micro'][k] for k in ('chocolate_C','chocolate_liquid_frac',
                                                          'max_microwave_interval_s')}
        row['food_signals']['active_power_W']=float(row['power_W']+row['micro']['power_W'])
        for i,p in enumerate(self.parts[:15]):
            p.C=p.core=float(state.temp[i])
            p.set_frac=float(1.-state.liquid[i])
            row['pieces'][i]['melt_frac']=float(state.liquid[i])

    def run(self,t):
        from .micro_run import run
        self.failure=run(t,self.pulses)


def score(rows):
    from .micro_judge import evaluate
    return dict(success=False,blocked=BLOCKED,appliance=evaluate(rows))


def negatives(rows):
    from .micro_judge import counterexamples
    return counterexamples(rows)
