"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09C4'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot644_'+TASK
        ns=types.ModuleType(self.pkg)
        ns.__package__=self.pkg
        ns.__path__=[str(self.folder)]
        sys.modules[self.pkg]=ns
        self.tick=0
        self.pcm=self.packet=None
        self.display=-1
    def module(self,name):return importlib.import_module(self.pkg+'.'+name)
    def subset(self,name,classes,imports):
        path=self.folder/(name+'.py')
        body=ast.parse(path.read_text())
        body.body=[n for n in body.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in classes]
        if len(body.body)!=len(classes):raise RuntimeError('missing native definition '+name)
        obj=types.ModuleType(self.pkg+'.'+name)
        obj.__package__=self.pkg
        obj.__dict__.update(imports)
        exec(compile(body,str(path),'exec'),obj.__dict__)
        return obj
    def attach(self):self.host.sim.attach_stage(self.host.sid)
    def ears(self):
        p,u=self.host.base_pose()
        return p+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@u.T
    def measure(self):
        if self.host.tick!=self.tick or self.packet is None:raise RuntimeError('no synchronized measurement')
        return dict(physical=self.packet)
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}

import json,shutil
def _check(ok,why):
    if not ok:raise ValueError(why)
def _lot601(lot, left_g):
    _check(-1e-7<=left_g<=lot['total_g']+1e-7,'source outside inventory')
    if abs(left_g-lot['total_g'])<1e-8:left_g=lot['total_g']
    amount=lot['issued']
    left=float(amount*(max(0.,left_g)/lot["total_g"]))
    return dict(unit=lot['unit'],issued=amount,remaining=left,used=amount-left)


def projector(h):
    kind=h['kind']
    _check(len(kind)==204 and h['dt']==.05,'layout')
    onion=flour=covered=poach=finish=steps=0
    stir=0.
    bread=[w[8]*1000 for w in h['initial'][24:]]
    while True:
        r=yield
        t=r['t'];n=len(r['thermal'])
        steps+=n
        _check(abs(steps*.05-r['material'])<1e-6 and (1<=n<=100 if t else n==0) and abs(r['err'])<1e-7,'mass or clock error')
        present={k for k,i in zip(kind,r['tank']) if i==0}
        u=r['inpot']
        p=r['top'];lid=r['lid']
        on=r['burn'] and math.dist(p[:2],[.243,.202])<.015 and p[2]<.974
        shut=math.dist(p[:2],lid[:2])<.02 and lid[2]-p[2]<r['height']+.002
        fish={3,4,5}<=present
        shell={6,7,8}<=present
        if on:
            for bulk,base in r['thermal']:
                if 0 in present and 1 in present and u[10]>0 and base>=85 and u[2]==0:
                    if u[9]==0:onion+=1
                    elif bulk>=85:flour+=1
                if u[2]>.1 and bulk>=93:
                    if shut and 2 in present:covered+=1
                    if fish and not shell and not u[6] and u[4]>0:poach+=1
                    if fish and shell and u[6]>0:finish+=1
        # Milk must actually be in the broth as the immersed paddle
        # works, before fish, shellfish or cream. e[2] is substep work.
        paddle=r['paddle']
        if (u[4]>0 and not u[6] and not fish and not shell and r['shear']>0
            and paddle[2]<p[2]+r['level'] and math.dist(paddle[:2],p[:2])<.08):
            stir+=r['work']
        if not t:homes=r['bread']
        side=[i for i,(x,y) in enumerate(zip(r['bread'],r['bowls']))
              if .10<math.dist(x[:2],y[:2])<.16 and abs(x[2]-y[2])<.03 and r['support'][4+i]>0
              and math.dist(x,homes[i])>.15]
        ledger={}
        for j,(name,left) in enumerate(zip(h['order'],r['source'])):
            lot=h['lots'][name]
            item=_lot601(lot,left*1000)
            if j==8:
                item=dict(unit=lot['unit'],issued=len(bread),used=len(side),remaining=len(bread)-len(side))
            ledger[name.replace('_',' ')]=item
        ids=[]
        for i,food in enumerate(r['food']):
            if (r['fish_served'][i]>0 and r['potato_served'][i]>0 and food[2]>0 and food[4]>0 and food[6]>0
                and food[7]>0 and food[13]>0 and i in side and r['support'][i]>0):
                pieces=','.join(str(j) for j,v in enumerate(r['tank']) if v==i+1)
                ids.append(h['vessels'][i+1]+'/'+pieces)
        v=dict(cooked_fish_mix_g=r['fish'],cooked_bacon_g=r['bacon'],soft_onion_g=r['onion'],
               onion_bacon_s=onion/20,flour_fry_s=flour/20,covered_potato_s=covered/20,
               milk_stir_J=stir,fish_simmer_s=poach/20,shellfish_simmer_s=finish/20,
               cooked_fish_g=sum(r['fish_served']),cream_in_chowder_g=1000*sum(x[6] for x in r['food']),
               served_parsley_g=1000*sum(x[13] for x in r['food']),bread_on_side_g=sum(bread[i] for i in side),
               servings=len(ids))
        if not t:
            # Volume of cooked chowder at reset. No ingredients in the pot.
            _check(not present and sum(u)==0,'nonempty stockpot')
            v['chowder_ml']=sum(u)*1e6/1018
        support=min(r['support'])
        if r['held'] or r['air'] or r['torque']:ids=[]
        yield dict(tick=t,values=v,lots=ledger,source='speed627/task/model.py tick '+str(t),served_ids=ids,
                     min_support_N=support,assist_N=r['force'],max_speed_m_s=r['speed'])



def reading(m,ints):
    q=m.q;b=m.b;p=b[0]
    fish=(m.k>=3)&(m.k<=5)
    ledger=m.ledger()
    tank=q[:,6].astype(int)
    ready=q[:,14]>=.85
    def mass(mask):return q[mask,10].sum()*1000
    return dict(t=int(m.tick),material=m.seconds,thermal=ints,burn=m.burn,bulk=p[13],pan=m.panT,top=p[:3],
       lid=b[17,:3],height=p[9],inpot=p[32:48],level=p[28],paddle=b[16,:3],shear=b[16,53],work=m.e[2],
       tank=tank,onion=mass(ready&(m.k==0)),bacon=mass(ready&(m.k==1)),fish=mass(ready&fish),
       fish_served=[mass(ready&fish&(tank==j)) for j in range(1,5)],
       potato_served=[mass((q[:,14]>=.8)&(m.k==2)&(tank==j)) for j in range(1,5)],
       source=(ledger*(m.origin>0)).sum(0),food=ledger[1:5],bread=b[24:,:3],bowls=b[1:5,:3],
       support=b[[1,2,3,4,24,25,26,27],25],held=b[:,14].sum(),force=np.linalg.norm(b[:,20:23],axis=1).max(),
       torque=abs(b[:,23]).max(),speed=max(np.linalg.norm(b[:,4:7],axis=1).max(),np.linalg.norm(q[:,3:6],axis=1).max()),
       air=m.d[:,6].sum()+mass(tank<0)*.001,err=m.total()-m.initial,evap=m.vapour.sum(),gel=m.gel)

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host

        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        sys.modules[self.pkg].__path__=[str(tmp)]
        model=self.module('model')
        model.scene=self.refs/'runtime/scenes/kitchen_09'
        m=self.m=model.make('robot')
        self.sound=self.module('signals').Sound()
        self.proj=projector(dict(lots=json.loads((self.folder.parent/'amounts.json').read_bytes())['lots'],
                                 order=model.lots,vessels=model.vessels,kind=m.k,initial=m.origin,dt=.05))
        # Reuse the selected USD fixtures, cell transfer and geometry publication.
        # Omit camera graph, recorder and prescribed knob targets.
        path=tmp/'live.py'
        s=path.read_text()
        a=s.index('  gpu=int(');b=s.index('  spec=json.loads(',a)
        s=s[:a]+"""  import carb
  from pxr import UsdUtils,UsdGeom,UsdPhysics,Gf,Sdf,UsdShade,Vt,PhysxSchema,PhysicsSchemaTools,UsdLux
  self.carb=carb;self.Gf=Gf;self.Vt=Vt;self.geom=UsdGeom
  s=self.s=app.stage
"""+s[b:]
        s=s[:s.index('  cfg=carb.settings')]+s[s.index('  self.Sdf=Sdf'):]
        a=s.index('  for _ in range(5):self.app.update()')
        b=s.index('  self.sim=omni.physx',a)
        s=s[:a]+""" def attach(self,m,out):
  import omni.physx,omni.physics.tensors as tensors
  from pxr import UsdUtils
  s=self.s
"""+s[b:]
        s=s[:s.index('  for _ in range(8):self.dynamics(m)')]+s[s.index(' def transduce('):]
        s=s[:s.index(' def prime(')]
        ns=dict(__package__=self.pkg,__name__=self.pkg+'.cpu_live')
        exec(compile(s,str(path),'exec'),ns)
        self.graphics=ns['Scene'](m,Path(h.root),h)
        # Disable the scripted spring-to-zero. Retain passive rotational
        # resistance, the native angular range and the authored grip collider.
        drive=self.graphics.knob
        drive.GetStiffnessAttr().Set(0.)
        drive.GetDampingAttr().Set(.0003)
    def attach(self):
        self.graphics.attach(self.m,Path(self.host.root))
        assert self.graphics.sid==self.host.sid
    def start(self):
        self.ints=[]
        self.snapshot()
    def advance(self):
        from scipy.spatial.transform import Rotation
        m=self.m
        if m.b[:,14].any():raise RuntimeError('fixture command')
        loads=np.r_[m.b[:5,25],0.]
        if m.b[0,1]<-.18:loads[5],loads[0]=loads[0],0.
        self.graphics.transduce(loads)
        axis='XYZ'.index(str(P.RevoluteJoint.Get(self.host.stage,'/World/FrontRight/Mount').GetAxisAttr().Get()))
        angle=math.degrees(Rotation.from_matrix(self.host.read('FrontRight')[1]).as_rotvec()[axis])
        # Invert live.Scene.dynamics and model.Batch.thermal at this bulk temperature.
        self.angle=angle
        requested=max(0.,min(1950.,(angle-14.)/.043))
        m.burn=(requested+165.*m.b[0,13]+21*4.9)/(165.+4.9) if requested else 0.
        m.step_mech()
        self.ints=[[m.b[0,13],m.panT]]
        m.thermal()
        m.tick+=1
        self.pcm,_=self.sound.tick(m)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.m.tick
        self.snapshot()
    def snapshot(self):
        m=self.m;z=reading(m,self.ints)
        next(self.proj)
        out=self.proj.send(z)
        out['assist_N']=max(out['assist_N'],sum(self.contacts().values()))
        out.update(gas_W=m.gas,input_J=m.joules,pan_C=m.panT,cell_N=self.graphics.cell,contacts=self.contacts())
        if self.tick:out['angle_deg']=self.angle
        self.packet=plain(out)
    def target_pose(self):return self.host.read('FrontRight')[0]
    def surface(self):
        return {'/World':294.15,'/World/Chowder/metal':273.15+self.m.panT,
                '/World/Chowder/wood':273.15+self.m.b[16,13],
                '/World/Chowder/glaze':273.15+float(self.m.b[1:5,13].mean())}
    def sync_display(self):
        if self.tick!=self.display:
            g=self.graphics
            g.publish(self.m,'prep',g.fields.prepare(self.m).result())
            self.display=self.tick
    def close(self):
        self.graphics.fields.close()
        self.graphics.tensor.invalidate()
