"""Contact and thermal measurements for the four preformed-food fry probes."""
from robokitchen.english.recipe_policy.review import _rules as _recipe_rules
from dataclasses import dataclass
import json
import math
import numpy as np
from .fry_oil import Oil
from .fry_brush import Wetting,HEAT
from .fry_dip import Wash,CP
from . import fry_finish,fry_pour

PAD='ENTurner'
PLATE='ENDish'
RULES=_recipe_rules()

@dataclass(frozen=True)
class Dish:
    kind:str
    pan:str
    xy:tuple
    height:float
    pad:float
    per_batch:int
    face_s:float
    dwell:float
    start:tuple
    plate:tuple
    park:tuple
    base:tuple
    oil_g:float
    water:float
    gaps:tuple

    @property
    def area(self):
        return math.prod(self.xy)*(3.94 if self.kind=='toast' else math.pi)

RECIPES={
 '01C5':Dish('falafel','skillet',(.040,.040),.018,.011,4,180.,175.,
              (-1.448,-1.415,.916),(-1.779,-1.415,.916),(-1.601,-1.276,.914),
              (.776,.647,.361),27.6,.039,('draining and drying','pulse and shape','toasted pitta, salsa and salad')),
 '02C3':Dish('fishcake','Steamer1',(.054,.054),.025,.014,1,300.,250.,
              (.610,-.485,.896),(-.620,-.471,.896),(.470,-.604,.894),
              (.912,.788,.52),48.3,.038,('tartare','poached cod and mash','forming and coating','sauce and watercress')),
 '03C2':Dish('toast','FryPan',(.0315,.0315),.064,.008,1,202.,175.,
              (-1.450,-1.395,.916),(-1.450,-1.690,.916),(-1.647,-1.388,.914),
              (.956,.802,.49),55.2,.015,('slice and trim','peanut filling and edge seal')),
 '08C3':Dish('chicken','Braiser',(.035,.069),.025,.011,2,240.,235.,
              (-.618,.130,.920),(.636,.156,.920),(-.807,.123,.918),
              (.917,.650,.549),14.,.045,('crouton bake','seasoning and knife check','dressing emulsion','slice and dress','salad assembly')),
}


def layouts(key):
    dish=RECIPES[key]
    if key=='08C3':
        start=np.array([[-.05,0.],[.05,0.]])
    else:
        pitch={'01C5':.046,'02C3':.058,'03C2':.04}[key]
        start=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*pitch
    if key=='01C5':
        pan=start/.046*.044
    elif key=='08C3':
        pan=start.copy()
    else:
        pan=np.zeros_like(start)
    return start,pan


def hit(r,a,b):
    return r['contacts_Ns'].get('/'.join(sorted((a,b))),0.)>1.e-9


def name(i):
    return 'ENFry%02d'%i


class Food:
    """Two exposed faces and an internal capacitive layer, with latent cooling."""
    def __init__(self,dish,g):
        self.dish=dish
        self.cap=[g*.13*3.26,g*.13*3.26,g*.74*3.26]
        self.m=g
        self.coating=0.
        self.egg_g=[0.,0.]
        self.spots=[]
        self.C=[22.,22.,22.]
        self.vapor=[0.,0.]
        self.pigment=[0.,0.]
        self.contact=[0.,0.]
        self.in_J=self.out_J=0.
        self.peak=22.

    def apply_oil(self,g):
        if g<self.coating:
            raise ValueError('coating loss')
        if g>self.coating:
            # The measured dose joins the upper face at ambient temperature.
            before=self.cap[1]
            self.cap[1]+=(g-self.coating)*HEAT
            self.C[1]=22.+(self.C[1]-22.)*before/self.cap[1]
            self.coating=g

    def apply_egg(self,j,g):
        if g>self.egg_g[j]:
            before=self.cap[j]
            self.cap[j]+=(g-self.egg_g[j])*CP
            self.C[j]=22.+(self.C[j]-22.)*before/self.cap[j]
            self.m+=g-self.egg_g[j]
            self.egg_g[j]=g

    def conductance(self,j):
        if self.dish.kind=='chicken':
            # No credit for an unobserved underside coating.
            g=self.coating if j==1 else 0.
            return 290.+185.*(1.-math.exp(-g/4.))
        return 290.+185.*(1.-math.exp(-self.dish.oil_g/12.))

    def advance(self,T,j,contact,dt):
        dish=self.dish
        link=.55*dish.area/(.32*dish.height)
        temp=self.C
        source=0.
        q=[0.,0.,0.]
        for i in (0,1):
            conduction=dt*link*(temp[i]-temp[2])
            q[i]-=conduction
            q[2]+=conduction
            if i==j and contact:
                conductance=self.conductance(i)
                source=dt*dish.area*conductance*(T-temp[i])
                self.in_J+=source
                q[i]+=source
                if T>=(90. if dish.kind=='falafel' else 95.):
                    self.contact[i]+=dt
            else:
                loss=dt*dish.area*24.*(temp[i]-22.)
                self.out_J+=loss
                q[i]-=loss
        for k in range(3):
            temp[k]+=q[k]/self.cap[k]
            if k==2:
                continue
            excess=max(0.,temp[k]-100.)*self.cap[k]
            dm=min(self.m*dish.water-self.vapor[k],excess/2257.)
            temp[k]-=dm*2257./self.cap[k]
            self.vapor[k]+=dm
            rate=.0045*(max(0.,temp[k]-111.)/37.)**1.4
            self.pigment[k]+=(1.-self.pigment[k])*(-math.expm1(-rate*dt))
        self.peak=max(self.peak,temp[2])
        return float(source)

    def residual(self):
        return (self.in_J-self.out_J-sum(self.vapor)*2257.-
                sum((T-22.)*k for T,k in zip(self.C,self.cap)))


class Batch:
    def __init__(self,key,grams):
        self.key=key
        self.dish=RECIPES[key]
        self.food=[Food(self.dish,g) for g in grams]
        self.oil=Oil(self.dish)
        self.pour=fry_pour.Pour() if key=='03C2' else None
        self.finish=fry_finish.Finish() if key=='03C2' else None
        self.wash=Wash() if self.key=='03C2' else None
        self.wet=Wetting() if self.key=='08C3' else None
        if self.wet is not None:
            for f,points in zip(self.food,self.wet.points):
                f.spots=points
        n=len(grams)
        self.seals=[0]*n
        self.deep=[False]*n
        self.flips=[0]*n
        self.seen=set()
        self.released=[]
        self.starts=[]
        self.last=None
        self.errors=set()
        self.shared=[0.,0.]
        self.sustained=[0.,0.]
        self.maximum=22.
        self.active=None
        self.plate_s=0.
        self.signals={}

    def advance(self,row):
        prev=self.last
        self.last=row
        dt=row['t']-prev['t'] if prev else 0.
        if (prev and abs(dt-.05)>1.e-6) or (not prev and row['t']!=0):
            raise ValueError('20 Hz samples required')
        d=self.dish
        T=row['pan_C']
        self.maximum=max(self.maximum,T)
        if not math.isfinite(T) or T>285. or T<0:
            raise ValueError('invalid pan sensor')
        active=row.get('seal_id')
        pieces=row['pieces'][1:]
        n=len(self.food)
        if len(pieces)!=n:
            raise ValueError('missing unit')
        if active is not None and self.active!=active:
            if (not hit(row,PAD,name(active)) and
                    (prev is None or not hit(prev,PAD,name(active)))):
                self.errors.add('unwitnessed_seal')
            self.seals[active]+=1
        if active is None and self.active is not None:
            self.released.append(self.active)
        self.active=active
        faces=[0,0]
        plated=0
        speed=0.
        T0=row.get('contact_C')
        this_batch=[]
        q=[]
        if self.wash is not None and self.wash.count<8:
            self.wash.advance(row,dt)
            self.errors.update(self.wash.errors)
            if active is not None:
                for face,g in enumerate(self.wash.absorbed[active].sum(axis=1)):
                    self.food[active].apply_egg(face,g)
        if self.wet is not None:
            self.wet.step(row,dt)
            if self.wet.early_heat:
                self.errors.add('heating_before_oil')
            for f,g in zip(self.food,self.wet.grams):
                f.apply_oil(g)
        if self.pour:
            self.pour.step(row,self.oil,dt)
            self.errors.update(self.pour.errors)
            if self.pour.rate and self.wash.cv>.18:
                self.errors.add('oil_before_whisk')
            if self.wash.count and not self.pour.valid():
                self.errors.add('egg_dip_before_pan_oil')
        self.oil.open(T,dt)
        for i,(p,f) in enumerate(zip(pieces,self.food)):
            j=int(p['nz']<0)
            if p['peak_N'] or any(p['force_N']):
                self.errors.add('food_actuation')
            if dt:
                v=math.dist(p['xyz'],prev['pieces'][i+1]['xyz'])/dt
                speed=max(speed,v)
                if v>1.65:
                    self.errors.add('pose_jump')
            dz=p['xyz'][2]-row['pan_xyz'][2]
            wash_stage=self.wash is not None and i not in self.seen and p['support']!='pan'
            if not wash_stage and abs(p['nz'])<.5 and dz>d.height+.025 and active==i:
                self.deep[i]=True
            if not wash_stage and p['nz']<-.90 and not self.flips[i]:
                if not self.deep[i] or f.contact[0]<d.dwell:
                    self.errors.add('early_or_unassisted_turn')
                self.flips[i]=1
            if p['nz']>.9 and self.flips[i]:
                self.errors.add('second_turn')
            contact=(p['support']=='pan' and hit(row,name(i),d.pan) and
                     abs(p['nz'])>.92 and abs(dz-d.height/2)<.005)
            if contact and self.wash is not None and not self.wash.prepared(i):
                self.errors.add('uncoated_to_pan')
            if contact and active!=i:
                faces[j]+=1
                this_batch.append(i)
                if i not in self.seen:
                    self.seen.add(i)
                    self.starts.append(row['t'])
            served=fry_finish.supported(row,i) if self.finish else (p['support']=='plate' and hit(row,name(i),PLATE))
            if (served and abs(p['nz'])>.91 and
                    math.dist(p['xyz'][:2],row['plate_xyz'][:2])<.110):
                plated+=1
            q.append(self.oil.contact(f,T if T0 is None else T0[i],j,contact,dt))
        self.oil.close(dt)
        if self.finish:
            self.finish.advance(row,self,dt)
            self.errors.update(self.finish.errors)
        if len(this_batch)>d.per_batch:
            self.errors.add('overfilled')
        for j in (0,1):
            self.sustained[j]=(self.sustained[j]+dt if
                faces[j]==d.per_batch and T>=(90. if self.key=='01C5' else 95.) else 0.)
            self.shared[j]=max(self.shared[j],self.sustained[j])
        if plated==n and speed<.02 and active is None and row['power_W']==0 and not row.get('fixture'):
            self.plate_s+=dt
        else:
            self.plate_s=0.
        brown=sum(min(f.pigment)>.10 for f in self.food)
        seconds=[v for f in self.food for v in f.contact]
        self.signals=dict(pan_C=T,active_power_W=row['power_W'],unheld_fraction=1.-float(active is not None)/n,
            support_fraction=plated/n,max_speed_m_s=speed,both_faces_browned_count=brown,
            face_a_contact_frac=faces[0]/n,face_b_contact_frac=faces[1]/n,
            face_a_min_contact_s=min(f.contact[0] for f in self.food),
            face_b_min_contact_s=min(f.contact[1] for f in self.food),
            min_face_contact_s=min(seconds),batch_count=len(self.seen)//d.per_batch,pan_peak_C=self.maximum)
        if self.key=='08C3':
            self.signals.update(chicken_face_a_count=faces[0],chicken_face_b_count=faces[1],
                                min_oil_rub_m=min(self.wet.path),meat_oil_g=sum(self.wet.grams),
                                fully_rubbed_count=sum(g>6.995 for g in self.wet.grams))
        if self.key=='03C2':
            self.signals.update(hot_oil_ml=self.pour.land,double_browned_count=brown,egg_mix_cv=self.wash.cv,
                                coated_faces_count=self.wash.count,whisk_path_m=self.wash.path,
                                paper_contact_count=self.finish.drained,drizzle_ml=sum(self.finish.drip),
                                drizzled_count=sum(v>16. for v in self.finish.drip))
        return q
