"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09C1'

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

import shutil,json
from pxr import PhysicsSchemaTools
def _check(valid,why):
    if not valid:raise ValueError(why)
def _lot601(lot, left_g):
    _check(-1e-7<=left_g<=lot['total_g']+1e-7,'source outside inventory')
    if abs(left_g-lot['total_g'])<1e-8:left_g=lot['total_g']
    amount=lot['issued']
    left=float(amount*(max(0.,left_g)/lot["total_g"]))
    return dict(unit=lot['unit'],issued=amount,remaining=left,used=amount-left)


def projector(h):
    # Use the actual measured supply. The older contract describes a
    # different parmesan block. Never rescale the issued grams to that block.
    calibration={}
    for name,m,rho in zip(h['order'],h['mass'],h['density']):
        unit=h['lots'][name]['unit']
        amount=m if unit=='g' else m/rho/(15 if unit=='tbsp' else 1) if unit!='count' else 1
        calibration[name]=dict(unit=unit,issued=amount,total_g=m)
    garlic=toast=simmer=draws=0
    rub=bound=stock=0.
    prev_gain=None
    steps=0
    while True:
        r=yield
        t=r['t'];n=r['n']
        steps+=n
        _check(abs(steps*.05-r['material'])<1e-6 and (1<=n<=80 if t else n==0)
               and r['err']<1e-6,'mass or clock error')
        p,*bowls=r['beds']
        gain=p[6]-stock
        if gain>1e-5:
            # Group flights from one uninterrupted pour. No author draw count.
            if prev_gain is None or t-prev_gain>5:draws+=1
            prev_gain=t
        stock=p[6]
        if draws==1:bound=max(bound,r['bound'])
        # A heated oil bed on the clad floor. Compressed intervals contain
        # no transfers, active tools or flights. Simmer counts only after
        # the remaining stock starts, per the written twenty-minute step.
        if r['watts']>0 and p[0]>0 and r['plate'][0]>=90:
            if p[3]>0 and p[4]==0:garlic+=n
            if p[4]>0 and p[5]==0:toast+=n
            if draws>=2 and p[4]>0 and r['free']>0 and r['bulk']>=90:
                _check(n==1,'unresolved submerged heating')
                simmer+=n
        if p[4]>0 and p[6]>0 and r['shear']>0:rub+=r['drag_W']*.05
        ids=['bed'+str(i+1) for i,x in enumerate(bowls) if x[4]>0 and r['support'][i]>0]
        v=dict(cooked_rice_g=p[14],softened_tomato_g=p[17],soft_onion_g=p[21],
               garlic_fry_s=garlic/20,rice_toast_s=toast/20,coated_rice_g=p[13],
               stock_additions=draws,first_absorbed_g=bound,loaded_stir_J=rub,
               rice_simmer_s=simmer/20,tender_grain_g=r['tender'],risotto_bowls=len(ids),
               parmesan_in_rice_g=sum(x[7] for x in bowls if x[4]>0),
               mascarpone_in_rice_g=sum(x[8] for x in bowls if x[4]>0),
               basil_in_rice_g=sum(x[9] for x in bowls if x[4]>0),
               min_rice_in_bowl_g=min(x[4] for x in bowls))
        ledger={k.replace('_',' '):_lot601(calibration[k],g) for k,g in zip(h['order'],r['reserve'])}
        support=min(r['support'])
        if r['held'] or r['air'] or r['torque']:ids=[]
        yield dict(tick=t,values=v,source='model.py tick '+str(t),served_ids=ids,lots=ledger,
                     min_support_N=support,max_speed_m_s=r['speed'],assist_N=r['assist'])



def sample(a,n):
    q=a.g[0];beds=a.totals()
    reserve=a.well[:11].copy()
    for u in a.tools.values():
        if u.i is not None:reserve+=u.a[:11]
    tender=(q[:,R]>0)&(q[:,C]>.56*q[:,R])&(q[:,C]<.94*q[:,R])&(q[:,J]>.9*q[:,R])
    # All stock mass beyond the entire mobile pool is necessarily bound.
    # Subtracting full potential tomato water gives the same conservative test.
    bound=np.maximum(0,np.minimum(q[:,V],q[:,W]-.39*q[:,T]-.31*q[:,L]))
    return dict(t=a.tick,n=n,material=a.therm,beds=beds,free=a.d[0,:,5].sum(),bound=bound.sum(),tender=q[tender,R].sum(),
        plate=a.plate[0],bulk=temp(beds[0]),watts=a.power,shear=a.shear,drag_W=a.rub,press=a.press,reserve=reserve,
        loads=a.loads(),support=np.sum(a.d[1:,:,1],axis=1)*widths[1:]**2,speed=np.linalg.norm(a.d[1:,:,2:4],axis=2).max(),
        assist=max(np.linalg.norm(u.force[:3]) for u in a.tools.values()),torque=max(abs(u.force[3]) for u in a.tools.values()),
        held=sum(u.goal is not None for u in a.tools.values()),air=len(a.air),waste=a.waste[:11],vap=a.vap,err=abs(a.balance()).max())

class HeatKey:
    """Visible, fixed pressure key. Only a finger's face-normal impulse can toggle it."""
    def __init__(self,host,name,centre,axis=2):
        from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X, Gf, PhysicsSchemaTools as S
        self.h=host;self.name=name;self.axis=axis
        self.active=False;self.latched=False;self.free=0;self.presses=0;self.peak=0.
        self.centre=np.array(centre,dtype=float)
        path='/World/'+name
        self.key=S.sdfPathToInt(path)
        self.fingers={S.sdfPathToInt('/World/robot_'+s+'_link'+n) for s in ('fl','fr') for n in ('7','8')}
        p=G.Xform.Define(host.stage,path)
        p.AddTranslateOp().Set(Gf.Vec3d(*map(float,centre)))
        rigid=P.RigidBodyAPI.Apply(p.GetPrim());rigid.CreateKinematicEnabledAttr(True)
        X.PhysxContactReportAPI.Apply(p.GetPrim()).CreateThresholdAttr(0.)
        def shape(label,r,h,x,col):
            a=G.Cylinder.Define(host.stage,path+'/'+label)
            a.CreateRadiusAttr(r);a.CreateHeightAttr(h)
            a.CreateAxisAttr('XYZ'[axis])
            offset=[0.,0.,0.];offset[axis]=-x
            a.AddTranslateOp().Set(Gf.Vec3d(*offset))
            a.CreateDisplayColorAttr([col])
            return a
        shape('Bezel',.014,.003,.002,(.085,.082,.082))
        cap=shape('Key',.011,.004,0.,(.04,.13,.17))
        P.CollisionAPI.Apply(cap.GetPrim())
        X.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(.0005)
        self.light=cap.GetDisplayColorAttr()
        icon=G.BasisCurves.Define(host.stage,path+'/Power')
        angles=np.linspace(.23*math.pi,1.77*math.pi,32)
        points=[(.011*math.sin(t),.011*math.cos(t))for t in angles]+[(0.,.002),(0.,.013)]
        icon.CreatePointsAttr([(x*.7,y*.7,.0021)for x,y in points])
        icon.CreateTypeAttr('linear');icon.CreateCurveVertexCountsAttr([32,2])
        icon.CreateWidthsAttr([.0016]);icon.SetWidthsInterpolation('constant')
        icon.CreateDisplayColorAttr([(.89,.92,.9)])
        if name.endswith("Low"):
            icon.CreatePointsAttr([(-.007,0.,.0021),(.007,0.,.0021)])
            icon.CreateCurveVertexCountsAttr([2])
        self.shown=False
    def publish(self):
        if self.shown!=self.active:
            self.light.Set([(.96,.19,.02) if self.active else (.04,.13,.17)])
            self.shown=self.active
    def sense(self):
        h=self.h
        impulse=0.
        if any(self.name in pair for pair in h.hits):
            headers,data=h.sim.get_contact_report()[:2]
            for r in headers:
                if not ((r.actor0==self.key and r.actor1 in self.fingers) or
                        (r.actor1==self.key and r.actor0 in self.fingers)):continue
                for j in range(r.contact_data_offset,r.contact_data_offset+r.num_contact_data):
                    pt=data[j]
                    if pt.position[self.axis] >= self.centre[self.axis]+.0008 and abs(pt.normal[self.axis])>.65:
                        impulse+=abs(float(pt.impulse[self.axis]))
        self.peak=max(self.peak,impulse)
        if impulse>=.0003:
            if not self.latched:
                self.active=not self.active
                self.presses+=1
            self.free=0;self.latched=True
        elif impulse>0:self.free=0
        else:
            if self.latched:
                clear=all(np.linalg.norm(h.read('robot_'+f+'_link'+n)[0]-self.centre)>.061 for f in ('fl','fr') for n in ('7','8'))
                self.free=self.free+1 if clear else 0
                if self.free>=12:self.latched=False

class Adapter(Station):
    steps_per_tick=3
    def install(self):
        h=self.host
        tmp=Path(h.root)/'payload/task'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        (Path(h.root)/'repair85').mkdir()
        sys.modules[self.pkg].__path__=[str(tmp)]
        self.lib=l=self.module('model')
        globals().update({name:getattr(l,name) for name in ('R','C','J','V','W','T','L','temp','widths')})
        self.a=a=l.Model()
        self.st=st=self.module('stage')
        # Keep the robot articulation active when the selected scene parks
        # the kitchen props. All original guide soles and readbacks stay.
        path=tmp/'stage.py'
        s=path.read_text()
        step=s[s.index('def setup('):s.index('def lens(')]
        step=step.replace(' for prim in list(stage.Traverse()):',' for prim in list(stage.Traverse()):\n  if str(prim.GetPath()).startswith("/World/robot_"):continue')
        step=step[:step.index(' for prim in list(stage.Traverse()):')]+step[step.index(' sc=UsdPhysics.Scene.Define'):]
        scope=dict(vars(st))
        exec(compile(step,str(path),'exec'),scope)
        scope['setup'](h.stage)
        self.power_key=HeatKey(h,'HobPower',l.origin+[-.094,-.152,.041])
        self.low_key=HeatKey(h,'HobLow',l.origin+[.094,-.152,.041])
        # Extend the native load-cell sole with the actual pan's open rim.
        from pxr import UsdGeom as G,Gf,PhysxSchema as X,UsdPhysics as P
        for i in range(40):
            angle=2.*math.pi*i/40
            wall=G.Cube.Define(h.stage,st.paths[0]+'/Side%02d'%i)
            wall.CreateSizeAttr(1.)
            ca,sa=math.cos(angle),math.sin(angle)
            wall.AddTranslateOp().Set(Gf.Vec3d(.129*ca,.129*sa,.042))
            wall.AddRotateZOp().Set(math.degrees(angle))
            wall.AddRotateYOp().Set(7.)
            wall.AddScaleOp().Set(Gf.Vec3f(.005,.0203,.065))
            wall.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(wall.GetPrim())
            X.PhysxCollisionAPI.Apply(wall.GetPrim()).CreateContactOffsetAttr(.0005)
        self.sound=st.Sound()
        self.screen=st.Display(h.stage,st.Radiometer())
        self.keys=[PhysicsSchemaTools.sdfPathToInt(p) for p in st.paths]
        lots=json.loads((self.refs.parent/'contract.json').read_bytes())['quantities']
        self.proj=projector(dict(order=l.names,lots=lots,mass=l.mass,density=l.density,dx=l.widths,tools=list(a.tools)))
    def start(self):
        self.sensors()
        self.snapshot()
    def sensors(self):
        self.a.support=np.array([self.host.read('Batch/'+n)[0] for n in self.st.bodies])-self.lib.origin
    def advance(self):
        import carb
        a=self.a
        if any(q.goal is not None for q in a.tools.values()):raise RuntimeError('fixture drive')
        if self.power_key.active:
            a.power,a.target=(611.,110.) if self.low_key.active else (2260.,135.)
        else:a.power,a.target=0.,22.
        loads=a.step()
        h=self.host
        for j in range(3):
            for i,key in enumerate(self.keys):
                force=carb.Float3(float(a.drag[0] if not i else 0),float(a.drag[1] if not i else 0),-float(loads[i]))
                h.sim.apply_force_at_pos(h.sid,key,force,carb.Float3(*map(float,self.lib.origin+a.support[i])),'Force')
            h.sim.simulate(1/60,self.tick*.05+j/60)
            h.sim.fetch_results()
            self.power_key.sense();self.low_key.sense()
        self.sensors()
        self.pcm=self.sound.pcm(a)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.a.tick==self.tick
        self.snapshot()
    def snapshot(self):
        next(self.proj)
        out=self.proj.send(sample(self.a,int(self.tick>0)))
        arm=self.contacts()
        out.update(scale_m=self.a.support.copy(),actions_N=arm,plate_C=self.a.plate[:,0].copy(),power_W=self.a.power)
        out['assist_N']=max(out['assist_N'],sum(arm.values()))
        out.update(switches=[q.active for q in (self.power_key,self.low_key)],presses=[q.presses for q in (self.power_key,self.low_key)],key_Ns=[q.peak for q in (self.power_key,self.low_key)],input_J=self.a.plate[0,1],pan_C=self.a.plate[0,0])
        self.packet=plain(out)
    def target_pose(self):return self.a.support[0]+self.lib.origin
    def sync_display(self):
        if self.tick!=self.display:
            self.power_key.publish();self.low_key.publish()
            self.screen.publish(self.st.make_scene(self.a))
            self.display=self.tick
    def surface(self):
        return {'/World':295.15,'/World/Batch/Pan':273.15+self.a.plate[0,0],
                '/World/Batch/Well':273.15+self.lib.temp(self.a.well),'/World/Cuisine/wood':273.15+getattr(self.a.tools['wood'],'tip',22)}
