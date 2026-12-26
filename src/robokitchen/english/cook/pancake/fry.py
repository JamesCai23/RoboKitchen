"""Preformed food fry stage. Distinct physical servings, assisted tools only.

No credit is given for earlier preparation, ingredients omitted from this
stage, or subsequent assembly. All coordinates and motions are SI.
"""
import math
import os
import numpy as np
from scipy.spatial.transform import Rotation

from ..bodies import Part,saucer
from ..drive import Grip
from ..material import debit
from .kitchen import Tool,seal
from .fry_model import Batch,RECIPES,RULES,PAD,PLATE,hit,layouts,name
from . import raw,fry_skin,fry_oil,fry_brush,fry_dip,fry_finish,fry_pour


class PadGrip(Grip):
    """Two opposed pneumatic fixture loads, limited to 9 N total.

    Gravity compensation acts through the pad only. The physical fixed joint
    is contact-triggered, breakable, and explicitly removed before withdrawal.
    No commanded food pose or force is used.
    """
    def __init__(self,t):
        super().__init__(t,[0])
        self.trial=t
        self.r=t.plan.dish.pad*.98
        self.prior=self.pos[0]
        self.frame=self.rot[0]
        self.center=self.prior
        self.target=self.frame
        self.payload=0.
        self.lever=0.
        self.mass=t.plan.parts[0].grams*.001

    def __call__(self):
        p,r=self.k.read(PAD)
        inv=60.*self.k.substeps
        v=(p-self.prior)*inv
        omega=Rotation.from_matrix(r@self.frame.T).as_rotvec()*inv
        error=Rotation.from_matrix(self.target@r.T).as_rotvec()
        self.prior,self.frame=p,r
        total=self.payload+self.mass
        F=total*(575.*(self.center-p)-42.*v+[0.,0.,9.81])
        z=r[:,2]
        payload_arm=-z*self.lever
        grav=self.payload*np.array([0.,0.,-9.81])
        h=max(.0000025,self.mass*self.r**2*.25+self.payload*(.00066+self.lever**2))
        torque=(435.*error-36.*omega)*h-np.cross(payload_arm,grav)
        tangent=np.cross(z,torque)
        u=tangent/np.linalg.norm(tangent) if np.linalg.norm(tangent)>1.e-8 else r[:,0]
        offset=u*self.r
        couple=np.cross(torque,u)/self.r
        loads=np.stack((F+couple,F-couple))*.5
        norm=np.linalg.norm(loads,axis=1).sum()
        loads*=min(1.,9./max(1.e-10,norm))
        self.peak[0]=max(self.peak[0],min(9.,norm))
        self.net[0]+=loads.sum(axis=0)
        self.torque[0]+=np.cross(offset,loads[0]-loads[1])
        self.n+=1
        for pt,force in zip((p+offset,p-offset),loads):
            self.k.sim.apply_force_at_pos(self.k.sid,self.uid[0],
                self.carb.Float3(*force.tolist()),self.carb.Float3(*pt.tolist()),'Force')


class Pad(Tool):
    def __init__(self,t):
        self.t=t
        self.g=PadGrip(t)
        self.xyz=self.g.prior.copy()
        self.r=Rotation.from_matrix(self.g.frame)

    def tick(self,phase,pos,rot=None):
        self.xyz=np.asarray(pos)
        if rot is not None:
            self.r=rot
        self.g.center=self.xyz
        self.g.target=self.r.as_matrix()
        self.t.tick(phase,self.g)

    def lift(self,which):
        i=1+which
        t=self.t
        assembled=getattr(t.plan,'slab',None)
        if assembled and t.row['pieces'][i+4]['xyz'][2]>t.row['pieces'][i]['xyz'][2]:
            i+=4
        part=t.plan.parts[i]
        upper=t.pos(part.name)+[0.,0.,part.height*.5+.00175]
        self.above('seal_approach',upper,z=t.plan.transit)
        for _ in range(5):
            if hit(t.row,PAD,part.name):
                break
            self.go('seek_contact',self.xyz-[0.,0.,.0005],.18)
        if not hit(t.row,PAD,part.name):
            raise RuntimeError('missing measured pad contact '+part.name)
        seal(t,i,True)
        self.g.payload=.160 if assembled else part.grams*.001
        self.g.lever=t.plan.dish.height*.5+.0025
        self.pause('seal',.2)
        self.go('lift',np.r_[self.xyz[:2],t.plan.transit])
        if not self.t.plan.check_grasp(self.t.row):
            raise RuntimeError('broken physical seal '+part.name)

    def release(self):
        seal(self.t,self.t.plan.grasp,False)
        self.g.payload=0.
        self.g.lever=0.

    def place(self,target):
        p=self.t.plan
        self.go('carry',np.r_[target[:2],p.transit])
        self.go('touchdown',target+[0.,0.,p.dish.height+.0033])
        self.pause('touchdown',.18)
        self.release()
        self.go('withdraw',np.r_[self.xyz[:2],p.transit])

    def turn(self,idx):
        p=self.t.plan
        self.lift(idx)
        xy=p.pan_slots[idx]
        top=self.t.center()+[*xy,0.]
        self.go('turn',np.r_[top[:2],p.transit],2.8,math.pi)
        self.pause('inverted',.45)
        if not self.t.plan.check_grasp(self.t.row) or self.t.row['pieces'][idx+1]['nz']>-.95:
            raise RuntimeError('failed measured inversion')
        bottom=top+[0.,0.,.0034]
        self.go('return_to_pan',bottom)
        self.pause('settle',.21)
        self.release()
        shift=np.array([.0415,0.]) if p.key=='03C2' else (
            np.array([.077,0.]) if p.key=='02C3' else np.zeros(2))
        exit_point=self.t.center()+[*shift,.0034]
        self.go('slide_pad',exit_point,.36)
        self.go('withdraw',np.r_[exit_point[:2],p.transit])
        self.go('upright',self.xyz,1.4,0.)

    def rest(self):
        self.above('pad_home',np.array(self.t.plan.dish.park),z=self.t.plan.transit)
        self.t.wait(.35,'tool_free')


class Fry:
    plate=PLATE
    def __init__(self,spec):
        self.spec=spec
        self.key=spec['id']
        d=self.dish=RECIPES[self.key]
        self.transit={'01C5':1.19,'02C3':1.218,'03C2':1.19,'08C3':1.255}[self.key]
        self.start,self.pan_slots=layouts(self.key)
        n=spec['portions']
        if len(self.start)!=n or abs(sum(g['mass_g'] for g in spec['groups'])-spec['mass_g'])>.001:
            raise ValueError('heat-stage lot mismatch')
        self.limit=int(os.environ.get('EN_FRY_BATCHES',str(n//d.per_batch)))
        if not 1<=self.limit<=n//d.per_batch:
            raise ValueError('invalid batch limit')
        self.brushed=self.key=='08C3'
        self.dipped=self.key=='03C2'
        reserve=d.oil_g if self.brushed else 155. if self.dipped else 0.
        if self.dipped and spec['mass_g']!=859.:
            raise ValueError('toast coating allocation changed')
        grams=(spec['mass_g']-reserve)/n
        if self.brushed and (reserve!=14. or grams!=185. or n!=2):
            raise ValueError('expected two 185 g breasts and one 14 g oil allocation')
        self.parts=[Part(PAD,198.,d.pad,.005,(.22,.45,.46),'tool')]
        self.parts.extend(Part(name(i),grams,max(d.xy),d.height,d.base,d.kind) for i in range(n))
        self.tools=[PAD,PLATE,'ENMix',d.pan]+(['Lid1','ENLidRest'] if self.key=='02C3' else [])
        if self.brushed:
            self.tools.append(fry_brush.BRUSH)
        if self.dipped:
            self.tools.extend([fry_dip.BOWL,fry_dip.WHISK,fry_finish.PAPER,fry_finish.BOTTLE,fry_pour.BOTTLE])
        self.model=Batch(self.key,[grams]*n)
        self.seq=0
        self.joint=self.grasp=self.lid=None
        self.stopped=None
        self.limits=['Fry-stage probe only. Starting units are already formed. No full recipe approval.',
            'Omitted steps: '+', '.join(d.gaps)+'.',
            ('Two capillary charges wet the exposed chicken surfaces through a physical brush. '
             'Coating affects heat capacity and conductance. The rigid tool and food inertias remain fixed.'
             if self.brushed else 'Heat a dry pan and pour 60 ml from a rigid metered oil bottle. '
             'Ballistic parcels alter the film mass and heat capacity. Rigid inertias stay fixed.'
             if self.dipped else 'Metered oil starts on pan. No oil pour, dissolved uptake or resolved fluid hull.'),
            'Food has a fixed convex proxy and face-specific moisture and temperature.',
            'Fixture carries a breakable suction pad. No robot action claim.']
        if self.key=='02C3':
            self.limits.append('The native deep dry steamer is used uncovered as a frying vessel. One cake at a time.')
        if self.key=='03C2':
            self.limits.append('Pan radius 53 mm. Four compact square sandwiches, each in a separate batch.')
            self.limits.append('The plate carries an absorbent rigid paper disk. Milk leaves an inverted metered '
                               'bottle by gravity. The surface layer is retained by the bread, without splash simulation.')
            self.limits.append('Angular egg-wash model. Measured wetting and drainage alter thermal mass, '
                'with fixed rigid inertia. Unbound liquid drains by gravity. No resolved splash or shaking.')
        self.lots=RULES[self.key]['lots']
        if self.dipped and os.getenv('EN_TOAST_PREP','0')=='1':
            from .toast import setup
            setup(self)

    def install(self,stage,k,usd_only=False):
        from pxr import Usd
        if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
            raise RuntimeError('session required')
        radius=.155 if self.key=='02C3' else .13
        if not stage.GetPrimAtPath('/World/'+self.dish.pan):
            raise ValueError('wrong kitchen')
        if hasattr(self,'slab'):
            from .toast_scene import install
            install(stage,self.parts,usd_only)
        else:
            saucer(stage,'ENMix',self.dish.start,radius,.010,usd_only)
        saucer(stage,self.plate,self.dish.plate,radius,.010,usd_only)
        if self.key=='02C3':
            saucer(stage,'ENLidRest',(.625,-.155,.896),.137,.009,usd_only)
        if self.brushed:
            fry_brush.install(stage,usd_only)
        if self.dipped:
            self.wash_mesh=fry_dip.install(stage,usd_only)
            self.pour_mesh=fry_pour.install(stage,usd_only)
            self.finish_skin=fry_finish.install(stage,self.dish,usd_only)
        self.oil_mesh=fry_oil.install(stage,self.dish)
        fry_skin.tool(stage,self.parts[0],self.dish.park,usd_only)
        if hasattr(self,'slab'):
            self.finish_skin['depth']=.016
            return
        for i,p in enumerate(self.parts[1:]):
            at=np.asarray(self.dish.start)+[*self.start[i],.0008+p.height/2]
            fry_skin.food(stage,p,self.dish,i,at,usd_only)

    def check_grasp(self,row):
        if self.grasp is None:
            return True
        a=row['pieces'][0]
        j=1+(self.grasp-1)%4 if hasattr(self,'slab') else self.grasp
        if hasattr(self,'slab') and len(row['pieces'])==13:
            from .toast import combine
            b=combine(row,j-1)
        else:
            b=row['pieces'][j]
        delta=Rotation.from_quat(a['quat']).inv().apply(np.subtract(b['xyz'],a['xyz']))
        return bool(np.linalg.norm(delta+[0.,0.,self.dish.height/2+.0025])<.004)

    def respond(self,t,row):
        if hasattr(self,'slab'):
            from .toast import respond
            respond(self,t,row)
        else:
            self._respond(t,row,self.parts[1:])

    def _respond(self,t,row,units):
        if t.pan!=self.dish.pan:
            raise ValueError('unexpected pan binding')
        row['seal_id']=(self.grasp-1)%len(units) if self.grasp is not None else None
        row['seal_alignment']=self.check_grasp(row)
        g=self.lid
        a=row['pieces'][0]
        if g is not None and g.n:
            row['fixture']=dict(body='Lid1',force_N=g.net/g.n,peak_N=g.peak,
                                cap_N=g.cap,moment_Nm=g.torque/g.n)
        elif a['peak_N']:
            row['fixture']=dict(body=PAD,force_N=a['force_N'],peak_N=a['peak_N'],
                                cap_N=9.,moment_Nm=a['moment_Nm'])
        T=[]
        ids=[]
        pan=t.k.live.pans[t.pan]
        if not t.k.independent:
            ctr,r=t.k.read(t.pan)
            for item in row['pieces'][1:]:
                xy=(np.subtract(item['xyz'],ctr)@r)[:2]
                local=np.flatnonzero((((pan.xyz[:,:2]-xy)/np.asarray(self.dish.xy))**2).sum(1)<=1.)
                ids.append(local)
                T.append(float(pan.T[local].mean()) if len(local) else row['pan_C'])
            row['contact_C']=T
        qs=self.model.advance(row)
        oil=self.model.oil
        if self.dipped:
            row['wash_xyz']=t.pos(fry_dip.BOWL).tolist()
            row['egg_wash']=self.model.wash.snapshot()
            row['oil_pour']=self.model.pour.snapshot()
            row['finish']=self.model.finish.snapshot(self.model)
        if self.brushed:
            row['oil_rub']=self.model.wet.snapshot()
        row['oil']=oil.snapshot()
        if t.k.independent:
            debit(t.k,t.pan,row['oil']['metal_debit_J'])
        else:
            base=np.flatnonzero(np.linalg.norm(pan.xyz[:,:2],axis=1)<=oil.r)
            cap=pan.cap[base] if np.ndim(pan.cap) else pan.cap
            pan.T[base]-=oil.bottom_J/(len(base)*cap)
            for i,q in enumerate(oil.direct):
                if q:
                    if not len(ids[i]):
                        raise ValueError('no spatial sample')
                    cap=pan.cap[ids[i]] if np.ndim(pan.cap) else pan.cap
                    pan.T[ids[i]]-=q/(len(ids[i])*cap)
        row.update(heat_J=sum(qs),food_signals=self.model.signals)
        for item,p,f,q in zip(row['pieces'][1:],units,self.model.food,qs):
            item.update(face_C=f.C[:2],face_s=f.contact,pigment=f.pigment,heat_J=q)
            j=int(item['nz']>0)
            p.C,p.core=f.C[j],f.C[2]
            p.brown,p.vapor=f.pigment[j],sum(f.vapor)

    def audio_sources(self,t,row):
        from .acoustics import food_sources
        speed=0.
        pos=None
        if self.dipped and t.row is not None and 'egg_wash' in t.row:
            travel=row['egg_wash']['whisk_path_m']-t.row['egg_wash']['whisk_path_m']
            speed=max(0.,travel)/(row['t']-t.row['t'])
            pos=row['tools'][fry_dip.WHISK]['xyz_m']
        return food_sources(t,row,range(1,len(row['pieces'])),pan_contact=True,stir_m_s=speed,stir_xyz=pos)

    def paint(self,t):
        if hasattr(self,'slab'):
            from .toast_scene import paint
            paint(self)
        else:
            fry_skin.paint(self.parts[1:],self.model.food)
        return dict(**(fry_oil.paint(self.oil_mesh,t) if t is not None else {}),
                    **(fry_dip.paint(self.wash_mesh,self.model.wash) if self.dipped else {}),
                    **(fry_pour.paint(t,self.pour_mesh,self.model.pour) if self.dipped else {}),
                    **(fry_finish.skin(t,self.finish_skin,self.model.finish) if self.dipped else {}),
                    surface=self.dish.kind,preformed=not hasattr(self,'slab'),face_s=[q.contact.copy() for q in self.model.food])

    def measurements(self,t):
        if hasattr(self,'slab'):
            from .toast import metadata
            return dict(**raw.observed(t),**metadata(self))
        return dict(**raw.observed(t),**self._metadata())

    def _metadata(self):
        return dict(variant='fry',task_id=self.key,stage_only=True,diagnostic=True,
                    stage_mass_g=self.spec['mass_g'],preformed_groups=self.spec['groups'],
                    expected_recipe_lots=self.lots,missing_steps=self.dish.gaps,failed_stage=self.stopped,
                    recipe_url=RULES[self.key]['source']['recipe_url'],oil_model_g=self.dish.oil_g,
                    assisted_bodies=[PAD]+(['Lid1'] if self.key=='02C3' else [])+
                                    ([fry_brush.BRUSH] if self.brushed else [])+
                                    ([fry_dip.WHISK,fry_pour.BOTTLE,fry_finish.BOTTLE] if self.dipped else []),
                    oil_charge=fry_pour.L08 if self.dipped else None,
                    milk_charge=(dict(id='03C2.L09',quantity_ml=75.,mass_g=75.*fry_finish.MILK_G_ML)
                                 if self.dipped else None),
                    egg_wash=(dict(lots=fry_dip.LOTS,bowl=fry_dip.BOWL,tool=fry_dip.WHISK,
                                  retained_target_g=155.,revision='wash-v1') if self.dipped else None),
                    oil_brush=(dict(lots=fry_brush.ALLOCATION,tool=fry_brush.BRUSH,
                                    charge_g=7.,revision='pressure-v1') if self.brushed else None),
                    batch_size=self.dish.per_batch,batch_limit=self.limit)

    def remove_lid(self,t):
        from ..plans.oven import TrayGrip
        g=self.lid=TrayGrip(t,'Lid1',.23,.087)
        p=t.pos('Lid1')
        route=[p+[0.,0.,.007],p+[0.,-.078,.007],[.24,-.415,1.18],[.625,-.415,1.18],
               [.625,-.155,1.18],[.625,-.155,.897]]
        g.move(t,route,'uncover')
        self.lid=None
        t.wait(.8,'lid_off')
        if math.dist(t.pos('Lid1')[:2],t.center()[:2])<.25:
            raise RuntimeError('lid obstructs cooking')

    def run(self,t):
        try:
            self._run(t)
        except (RuntimeError,TimeoutError) as e:
            self.stopped=str(e)
            t.capture('interrupted','pan')
            raise

    def _run(self,t):
        t.wait(.8,'rest')
        if hasattr(self,'slab'):
            from .toast_motion import slice_loaf,spread,cap
            t.capture('loaf','prep')
            slice_loaf(t)
            spread(t)
            cap(t)
        else:
            t.capture('raw_breasts' if self.brushed else 'formed','prep')
        if self.brushed:
            fry_brush.apply(t)
        if self.dipped:
            fry_dip.whisk(t)
        if self.key=='02C3':
            self.remove_lid(t)
        if t.k.independent and t.k.live.model.pots[t.pan].water_g>0:
            raise RuntimeError('wet vessel cannot fry')
        setpoint=self.spec['setpoint_C']
        if raw.enabled():
            setpoint=raw.FRY_TARGET.get(self.key,setpoint)
        t.preheat(setpoint,60. if self.key=='08C3' else 0.)
        if self.dipped:
            fry_pour.dispense(t)
        d=self.dish
        for batch in range(self.limit):
            group=range(batch*d.per_batch,(batch+1)*d.per_batch)
            pad=Pad(t)
            for i in group:
                pad.lift(i)
                if self.dipped:
                    fry_dip.dip(pad,i)
                pad.place(t.center()+[*self.pan_slots[i],0.])
            pad.rest()
            t.capture(f'loaded{batch}','pan')
            def dwell(side):
                return (min(self.model.food[i].contact[side] for i in group)>=d.face_s-.25 and
                    (self.model.sustained[side]>=d.dwell+.2 if d.per_batch>1 else True))
            if raw.enabled():
                t.wait(raw.FRY_DWELL[self.key],'first')
            else:
                t.until('first',lambda:dwell(0),d.face_s+36.)
            t.capture(f'faceA{batch}','pan')
            pad=Pad(t)
            for i in group:
                pad.turn(i)
            pad.rest()
            t.capture(f'turned{batch}','pan')
            if raw.enabled():
                t.wait(raw.FRY_DWELL[self.key],'reverse')
            else:
                t.until('reverse',lambda:dwell(1),d.face_s+36.)
            t.capture(f'faceB{batch}','pan')
            if batch+1==self.limit:
                t.target=None
            pad=Pad(t)
            for i in group:
                pad.lift(i)
                if self.dipped:
                    pad.place(t.pos(fry_finish.PAPER)+[*self.start[i],fry_finish.HEIGHT/2])
                else:
                    pad.place(t.pos(PLATE)+[*self.start[i],0.])
            pad.rest()
            t.capture(f'plated{batch}','plate')
        if self.dipped and self.limit==4:
            t.until('paper_drain',lambda:self.model.finish.drained==4,12.)
            t.capture('paper_drained','plate')
            fry_finish.drizzle(t)
        t.wait(2.,'released')
        t.capture('end','plate')


def judge(meta,replay):
    if meta.get('toast_prep'):
        from .toast_audit import score
        return score(meta,replay)
    from .fry_judge import evaluate
    return evaluate(meta,replay)
