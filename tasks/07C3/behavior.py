"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='07C3'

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

import json
from math import dist

def require(valid,msg):
    if not valid:raise ValueError(msg)
def observe(s,n,heat_n,peak,radiant):
    p=s.soup[0]
    return dict(k=s.k,n=n,t=s.seconds,heat=heat_n,power=s.watts,seal=s.sealed,bulk=s.T,
        boil=s.boil,simmer=s.simmer,skin_max=peak.max(),gold=s.gold.mean(),gold_max=s.gold.max(),
        soft=s.soft.mean(),caramel=p[2],grill_J=radiant,friction_J=s.noise[0],scrape=s.scrape,
        roux=s.roux,fat=s.fat,pan=p,stock_first=s.firststock,
        left=[c.parts.sum() for c in s.tools[:8]],loss=s.lost,block=s.block,
        dry=s.dry.sum(1),toast=s.toast.mean(1),bowls=s.soup[1:].sum(1),bases=s.base[1:],
        load=s.force[1:],support=s.support,lift=s.lift,speed=np.linalg.norm(s.bv,axis=1),
        grip=s.pressure,contact=s.contact,uptake=s.sip.sum(1),cheese=s.cheese.sum(1),
        melted=(s.melt*s.cheese).sum(1),error=max(abs(s.error())))

def projector(spec,bread,LOTS):
    now=0
    work=0.
    dense=True
    i=-1
    while True:
        a=yield
        i+=1
        n=a['n']
        require(a['k']==i and type(n) is int and (n>0 if i else n==0) and a['error']<1e-5,'invalid step or mass')
        if dense:require(n<=1,'compressed heat, use material intervals')
        now+=n
        require(abs(now/20-a['t'])<1e-6,'unaccounted heat')
        if not i:
            init=a['left']+[a['block']]
            for name,g in zip((*LOTS,'gruyere'),init):
                ref=spec[name]['issued_g']
                require(abs(g-(sum(ref) if isinstance(ref,list) else ref))<1e-7,'dose calibration '+name)
            prior=a
        h=a['heat']
        require(all(0<=y-x<=n for x,y in zip(prior['heat'],h,strict=True))
                and abs((h[2]+h[3])/20-a['simmer'])<1e-6 and h[4]<=h[2],'simmer or clock mismatch')
        work+=a['friction_J']  # resistance times tangential speed, not the normal scrape proxy
        lots={}
        for name,total,left in zip((*LOTS,'gruyere'),init,a['left']+[a['block']],strict=True):
            c=spec[name]
            u=c['quantity']
            require(-1e-8<=left<=total+1e-8,'inventory range')
            remaining=u*(min(total,max(0.,left))/total)
            lots[name.replace('_',' ')]=dict(unit=c['unit'],issued=u,remaining=remaining,used=u-remaining)
        toasted=[j for j,x in enumerate(a['toast']) if x>.35]
        used=sum(x>0 for x in a['dry'])
        lots['baguette slice']=dict(issued=len(bread),remaining=len(bread)-used,used=used,unit='count')
        p=a['pan']
        # Cook treats the pan as a mixed lot. Classify whole lot by the native
        # colour/softness endpoint. Exclude an overheated or saturated lot;
        # no fractional conversion of colour to grams.
        burnt=a['skin_max']>=150 or a['gold_max']>=.95
        golden=a['gold']>.38 and a['soft']>.92 and p[2]<720 and not burnt
        afloat=[j for j in toasted if a['support'][j]>0 and a['lift'][j]>0]
        ids=[]
        for b,mass in enumerate(a['bowls'],1):
            pieces=[j for j in afloat if a['support'][j]==b]
            if mass>0 and len(pieces)==2:
                ids.append('bowl%d/%d,%d'%(b,*pieces))
        v=dict(browned_onion_g=p[2] if a['gold']>.38 else 0.,melted_cheese_g=sum(a['melted']),
               covered_onion_s=h[0]/20,sugar_cook_s=h[1]/20,covered_simmer_s=h[4]/20,
               melted_butter_g=p[0]*a['fat'],stir_J=work,golden_onion_g=p[2] if golden else 0.,
               burnt_g=p[2] if burnt else 0.,garlic_g=p[4],roux_g=p[5]*a['roux'],
               wine_in_stock_g=p[6] if p[7]>0 else 0.,grill_energy_J=a['grill_J'],
               toasted_bread_g=sum(bread[j]-a['dry'][j] for j in toasted),
               bowls_with_two_toasts=len(ids),min_gruyere_melt_g=min(a['melted']),
               min_toast_buoyancy_N=min(a['lift']),bowls=sum(x>0 for x in a['bowls']),
               cheese_toasts=sum(a['cheese'][j]>0 for j in afloat))
        # CPU Cook.base is a fixed fixture. Measure any displacement as well
        # as all slice velocities. step_load is payload, excluding bowl tare.
        speed=max([*a['speed'],*(20*dist(x,y) for x,y in zip(a['bases'],prior['bases'],strict=True))])
        yield dict(tick=i,source='cook.py tick '+str(i),values=v,lots=lots,served_ids=ids,
                   min_support_N=min(*a['load'],*a['lift']),assist_N=max(*a['grip'],abs(a['contact'])),
                   max_speed_m_s=speed)
        prior=a

class Adapter(Station):
    steps_per_tick=3
    def install(self):
        stage=self.module('stage')
        self.stage=stage
        h=self.host
        src=(self.folder/'stage.py').read_text()
        # Keep the existing robot and kitchen in memory, apply only native
        # support construction. No authoring or saving of a second stage.
        ns=dict(vars(stage))
        block='def setup(s):\n'+src[src.index('    for key in ['):src.index('    s.GetRootLayer().Save()')]
        exec(compile(block,str(self.folder/'stage.py'),'exec'),ns)
        ns['setup'](h.stage)
        lib=self.module('cook')
        self.s=s=lib.Cook()
        heat,grill=s.heat,s.gratin
        self.peak=s.skin.copy();self.heat_n=np.zeros(7,int);self.radiant=0.
        def wrap_heat():
            before=s.simmer
            heat()
            p=s.soup[0]
            np.maximum(self.peak,s.skin,out=self.peak)
            active=s.watts>0
            onion=p[2]>0 and p[7]==0 and active
            sim=s.simmer>before
            self.heat_n[:]+=[onion and s.sealed and p[3]==0,onion and p[3]>0 and p[5]==0,
                          sim and active,sim and not active,sim and active and s.boil>0,
                          sim and active and s.watts<1000,sim and active and s.T>98]
        def wrap_grill(h):
            grill(h)
            self.radiant+=h*s.flux
        s.heat=wrap_heat;s.gratin=wrap_grill
        self.sensor=self.module('sensor')
        self.sound=self.sensor.Sound()
        self.skin=stage.Skin(h.stage)
        self.proj=projector(json.loads((self.folder.parent/'amounts.json').read_bytes())['lots'],lib.bread_g,lib.lot)
    def attach(self):
        body=self.host.stage.GetPrimAtPath('/World/FieldNear')
        P.RigidBodyAPI(body).CreateKinematicEnabledAttr(False)
        joint=P.RevoluteJoint.Get(self.host.stage,'/World/FieldNear/joint')
        if joint.GetAxisAttr().Get()!='Z' or joint.GetLowerLimitAttr().Get()!=0.:raise ValueError('wrong induction control')
        joint.CreateJointEnabledAttr(True)
        self.span=math.radians(joint.GetUpperLimitAttr().Get())
        self.range_center=self.module('cook').pot
        self.indicator=self.host.stage.GetPrimAtPath('/World/Indicator0').GetAttribute('visibility')
        self.scale=self.stage.Scales(self.host.stage)
        assert self.scale.sid==self.host.sid
    def start(self):
        self.s.base[:]=self.scale.p0
        self.zero=self.host.read('FieldNear')[1]
        self.angle=0.
        self.seated=True
        self.snapshot()
    def advance(self):
        s=self.s
        if any(c.active for c in s.tools):raise ValueError('fixture command')
        from scipy.spatial.transform import Rotation
        Q=self.host.read('FieldNear')[1]
        self.angle=float(np.clip(Rotation.from_matrix(Q@self.zero.T).as_rotvec()[2],0.,self.span))
        # Same 2100 W range as 07C2. Within the selected support's 3 mm
        # seating tolerance. An off-hob vessel must not receive energy.
        self.seated=bool(np.max(abs(s.base[0]-self.range_center))<.003)
        dead=math.radians(.5)
        s.watts=2100.*max(0.,self.angle-dead)/(self.span-dead) if self.seated else 0.
        s.advance(1)
        self.receipt=self.scale.tick(s,self.steps_per_tick)
        self.pcm=self.sound.tick(s)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.s.k==self.tick
        self.snapshot()
    def snapshot(self):
        next(self.proj)
        out=self.proj.send(plain(observe(self.s,int(self.tick>0),self.heat_n,self.peak,self.radiant)))
        out.update(contacts=self.contacts(),bases=self.s.base.copy(),heater_W=self.s.watts,input_J=self.s.energy,wall_C=self.s.wall,field_deg=math.degrees(self.angle),pot_on_hob=self.seated)
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        if self.tick:out['scales']=self.receipt
        self.packet=plain(out)
    def target_pose(self):return self.s.base[3]
    def sync_display(self):
        if self.display==self.tick:return
        self.indicator.Set('inherited' if self.s.watts>0. else 'invisible')
        mesh=list(self.sensor.fields(self.s))
        self.skin.set(mesh,self.sensor.camera('reset'),self.s.coil)
        self.temps={'/World':294.15,**{'/World/Soup/'+row[0]:273.15+float(np.mean(row[4])) for row in mesh if np.size(row[4])}}
        self.display=self.tick
    def surface(self):
        return dict(self.temps,**{'/World/ScaleBody0':self.s.wall+273.15})
    def close(self):
        self.scale.view.invalidate()
        self.module('surfaces')._workers.shutdown(wait=True)
