"""05C5 mousse109. Private physical station. The mobile robot alone issues actuator targets."""
from __future__ import annotations
import math
import importlib
import sys
import shutil
from pathlib import Path
from types import ModuleType
import numpy as np
from pxr import UsdPhysics as P, UsdGeom, Usd, PhysicsSchemaTools as PS, Vt


class Touch:
    """Independent native contact channel. Neither task state nor force labels gate collection."""
    def __init__(self,sim):
        self.cache={}
        self.events=[]
        self.error=None
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('no PhysX contact stream')

    def path(self,key):
        if key not in self.cache:self.cache[key]=str(PS.intToSdfPath(key)) if key else ''
        return self.cache[key]

    def collect(self,headers,points):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):continue
                u,v=self.path(h.collider0),self.path(h.collider1)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    p=points[i]
                    x=p.position
                    q=p.impulse
                    self.events.append((u,v,[x[0],x[1],x[2]],None,[q[0],q[1],q[2]],float(p.separation)))
        except Exception as e:self.error=e

    def take(self):
        if self.error:raise self.error
        events,self.events=self.events,[]
        return events

from functools import lru_cache
@lru_cache(maxsize=2048)
def _on_body650(path,paths):
    return any(path==p or path.startswith(p+'/') for p in paths)

def interactions(rows,paths):
    # Preserve signed contact vectors for auditing. Count either collider
    # order once. Only contacts with the mobile robot contribute to assist_N.
    paths=tuple(paths)
    events=[]
    total=0.
    for row in rows:
        for contact in row['contacts']:
            a,b,pos,normal,impulse,gap=contact[-6:]
            if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):
                continue
            task=b if a.startswith('/World/robot_') else a
            if not _on_body650(task,paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
    if type(data) is float:
        if not math.isfinite(data):raise ValueError('nonfinite sensor reading')
        return data
    if data is None or type(data) in (str,int,bool):return data
    if type(data) is np.ndarray:
        if data.dtype.kind in 'biu':return data.tolist()
        if data.dtype.kind=='f' and data.dtype.itemsize<=8:
            if not np.isfinite(data).all():raise ValueError('nonfinite sensor reading')
            return data.tolist()
    # Freeze this observation before the native solver mutates its arrays.
    if isinstance(data,dict):
        return {str(k):snapshot(v) for k,v in data.items()}
    if isinstance(data,(tuple,list)):return [snapshot(v) for v in data]
    if isinstance(data,np.ndarray):return snapshot(data.tolist())
    if isinstance(data,np.generic):data=data.item()
    if isinstance(data,float) and not math.isfinite(data):raise ValueError('nonfinite sensor reading')
    return data

def native(host):
    payload=Path(host.payload)

    task=payload/'task'

    if False:
        for py in task.glob('*.py'):
            loaded=sys.modules.get(py.stem)
            if loaded and Path(getattr(loaded,'__file__','') or '').resolve()!=py.resolve():
                raise RuntimeError('ambiguous local module '+py.stem)
        sys.path.insert(0,str(task))
        def load(m):return importlib.import_module(m)
    else:
        ns='_en26_05C5_644'
        if ns not in sys.modules:
            pkg=ModuleType(ns)
            pkg.__path__=[str(task)]
            pkg.__file__=str(task/'__init__.py')
            sys.modules[ns]=pkg
        elif sys.modules[ns].__path__!=[str(task)]:raise RuntimeError('mixed task versions')
        def load(m):return importlib.import_module(ns+'.'+m)
    return load


class Adapter:
    substeps=1
    steps_per_tick=12

    def __init__(self,host):
        self.host=host
        if host.task!='05C5':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('recipe')
        for p in host.stage.Traverse():
            if p.HasAPI(P.RigidBodyAPI):
                rb=P.RigidBodyAPI(p)
                if rb.GetKinematicEnabledAttr().Get() and rb.GetStartsAsleepAttr().Get():
                    rb.CreateStartsAsleepAttr(False)
        self.tick=self.n=0
        self.pending=False
        self.display=-1
        self.state=self.meter=self.touch=self.pcm=self.packet=None
        self.rows=[]
        self.hand=[]
        self.ears=[]

    def start(self):
        if self.state is not None:raise RuntimeError('repeated attach')
        self.touch=Touch(self.host.sim)
        self.attach()
        self.commit()

    def commit(self):
        self.contacts,self.assist=interactions(self.hand,self.paths)
        pkt=self.project()
        pkt.update(tick=self.tick,robot_contacts=self.contacts,assist_N=self.assist)
        if self.ears:pkt['ears_m']=self.ears
        self.packet=snapshot(pkt)

    def before(self,dt):
        if (self.host.tick!=self.tick or self.pending or self.state is None
                or len(self.rows)>=self.steps_per_tick or not math.isclose(dt,1/(20*self.steps_per_tick))):
            raise RuntimeError('bad control clock')
        self.pending=True
        self.passive(len(self.rows),dt)

    def after(self,dt):
        if not self.pending or not math.isclose(dt,1/(20*self.steps_per_tick)):
            raise RuntimeError('unpaired fetch')
        self.n+=1
        self.hand.append(dict(step=self.n,contacts=self.touch.take()))
        self.rows.append(self.observe(len(self.rows),dt))
        base,U=self.host.base_pose()
        self.ears.append(base+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@U.T)
        self.pending=False

    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or self.n!=self.host.tick*self.steps_per_tick:
            raise RuntimeError('incomplete tick')
        self.tick=self.host.tick
        self.commit()
        pcm=self.listen()
        self.pcm=np.frombuffer(pcm,dtype='<i2').reshape(2400,2).copy()
        self.rows.clear()
        self.ears.clear()
        self.hand.clear()

    def ready(self):
        if self.packet is None or self.pending or self.rows or self.host.tick!=self.tick:
            raise RuntimeError('uncommitted sensor data')

    def measure(self):
        self.ready()
        return {'physical':self.packet}

    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.publish()
            self.display=self.tick

    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no complete audio interval')
        return self.pcm

    def close(self):
        if self.touch is not None:self.touch.sub=None
        if self.state is not None:self.release()
        self.touch=self.state=self.meter=None

    def install(self):
        import inspect,textwrap
        from types import SimpleNamespace
        self.load('fixture').prepare(self.host.root)
        source=Path(self.code.__file__).parent
        # Unchanged selected body solver, using the robot's attached CPU
        # scene. Yield at its existing simulate/fetch boundary each substep.
        src=(source/'native.py').read_text().replace('from .scene import ROOT',"ROOT='/World/M05'")
        src=src[:src.index('        self.eng.set_thread_count')]+'        self.sid=scene.sid\n'+src[src.index('        self.tensor=tensors'):]
        src=src[:src.index('            direct=self.direct')]+'            yield h\n'+src[src.index('                self.scene_steps+=1'):].replace('                self.scene_steps+=1','            self.scene_steps+=1',1).replace('                self.door_update=False','            self.door_update=False',1)
        anchor='            # Opposite rotors'
        if src.count(anchor)!=1:raise ValueError('unexpected 109 motor interface')
        src=src.replace(anchor,'            self.contact650(external,couples,h,k)\n'+anchor)
        namespace={'__package__' :self.code.__package__,'__name__':self.code.__package__+'.physical'}
        exec(compile(src,str(source/'native.py'),'exec'),namespace)
        self.bodies=namespace['Bodies']
        audio=(source/'sensors.py').read_text()
        scope=dict(vars(self.load('material')))
        exec(compile(audio[audio.index('class Sound:'):audio.index('class Sensors:')],str(source/'sensors.py'),'exec'),scope)
        self.mic=scope['Sound']()
        self.paths=['/World/M05'+n for n in ('Bowl','Tray','Gate','Whisk','Blade','Spoon','Grater','Bar')]
        masses={}
        for path in self.paths:
            ma=P.MassAPI(self.host.stage.GetPrimAtPath(path))
            masses[path[len('/World/M05'):]]=float(ma.GetMassAttr().Get()),ma.GetDiagonalInertiaAttr().Get()[0]
        self.scene=SimpleNamespace(bodies=masses,sid=self.host.sid,s=self.host.stage)
        self._rail652()
        self.history={}
        # Use selected Surface on a private builder stage solely to initialise
        # seed 51, mesh layout and material caches. Bind only its three
        # publication handles to the already composed white mesh and shader.
        g=self._visual650=self.load('scene')
        g.height.prepare(self.host.root)
        scratch=SimpleNamespace(s=Usd.Stage.CreateInMemory())
        self._white650=w=g.Surface(scratch,g.ROOT+'White','white',g.BOWL_R,51)
        stage=self.host.stage
        w.geo=g.G.Mesh.Get(stage,g.ROOT+'White/Food_white')
        w.attr=w.geo.GetPointsAttr()
        w.shader=g.S.Shader.Get(stage,'/World/MousseLooks/Food_white/PBR')
        if not w.shader or len(w.attr.Get())!=len(w.p):raise RuntimeError('wrong 109 white geometry')
        self._rotors650=[]
        for suffix in ('L','R'):
            path=g.ROOT+'Whisk/Beater'+suffix
            op=stage.GetPrimAtPath(path).GetAttribute('xformOp:rotateZ')
            bulb=g.G.Mesh.Get(stage,path+'/Food_wire_web')
            sleeves=[g.G.BasisCurves.Get(stage,path+'/Food_wire_'+str(i)) for i in range(5)]
            curves=[]
            for i in range(5):
                # Same construction and units as 109 Scene.tools().
                t=np.linspace(0,2*np.pi,51)
                angle=i*np.pi/5
                span=.011*np.sin(t)*(1-.12*np.cos(t))
                arc=np.column_stack((span*np.cos(angle),span*np.sin(angle),.024*(1+np.cos(t))))
                raw=np.asarray(g.G.BasisCurves.Get(stage,path+'/wire'+str(i)).GetPointsAttr().Get())
                if not np.array_equal(raw,arc.astype('f')):raise RuntimeError('wire surface drift')
                curves.append(arc)
            self._rotors650.append((op,bulb,sleeves,curves))
        self._shaft_key650=None

    def _rail652(self):
        # 109 authored a sliding panel, track line, fixed fascia and
        # indicator, but never simulated a joint or a momentary switch.
        # Add a counterbalanced passive track and a spring-return push pad.
        from pxr import Gf,PhysxSchema
        stage=self.host.stage
        C=self.code
        self.start652=np.array(C.MW)+[.159,-.156,.105]
        path='/World/M05Start'
        button=UsdGeom.Cube.Define(stage,path)
        button.CreateSizeAttr(1.)
        button.AddTranslateOp().Set(Gf.Vec3d(*map(float,self.start652)))
        button.AddScaleOp().Set(Gf.Vec3f(.012,.008,.022))
        button.CreateDisplayColorAttr([(0.047,.33,.104)])
        body=button.GetPrim()
        P.CollisionAPI.Apply(body)
        PhysxSchema.PhysxCollisionAPI.Apply(body).CreateContactOffsetAttr(.00015)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        P.RigidBodyAPI.Apply(body).CreateRigidBodyEnabledAttr(True)
        P.MassAPI.Apply(body).CreateMassAttr(.026)
        self.paths.append(path)
        def guide(name,actor,axis,origin,lo,hi,k,b):
            j=P.PrismaticJoint.Define(stage,'/World/'+name)
            j.CreateBody1Rel().SetTargets([actor])
            j.CreateAxisAttr(axis)
            j.CreateLocalPos0Attr(Gf.Vec3f(*map(float,origin)))
            j.CreateLowerLimitAttr(float(lo))
            j.CreateUpperLimitAttr(float(hi))
            drive=P.DriveAPI.Apply(j.GetPrim(),'linear')
            drive.CreateTypeAttr('force')
            drive.CreateStiffnessAttr(float(k))
            drive.CreateDampingAttr(float(b))
            drive.CreateTargetPositionAttr(0.)
            drive.CreateTargetVelocityAttr(0.)
        guide('M05SwitchGuide',path,'Y',self.start652,0.,.005,610.,5.4)
        guide('M05Slide','/World/M05Gate','Z',C.GATE_OPEN,C.GATE_CLOSED[2]-C.GATE_OPEN[2],0.,0.,5.)
        # Gate velocity decays by rail friction after the hand lets go.
        self._stroke652=[]
        self._switch652=None

    def attach(self):
        p=self.bodies(self.scene)
        p.on[:]=False
        self.state=self.code.Cook(self.scene,p,variant='station')
        self.state.b.tick()
        self._pad650=None
        self._grip650=[]
        self._hands650=tuple('robot_'+side+'_link'+n for side in ('fl','fr') for n in ('7','8'))
        self._ids650={n:PS.sdfPathToInt('/World/'+n) for n in self._hands650}
        self._switch652=p.allpaths.index('/World/M05Start')
        p.contact650=self._contact650

    def _contact650(self,external,couples,h,k):
        # Native 109 carries only the contact foot, not a collider on the
        # visible housing. Resolve opposing finger pads on the scene.py
        # motor profile and apply equal/opposite forces every 240 Hz step.
        import carb
        from scipy.spatial.transform import Rotation
        if k==0:
            self._grip650=[]
            self._stroke652=[]
        p=self.state.p
        # Equivalent to a counterweight along the constrained world-Z rail.
        i=p.idx['Gate']
        external[i,2]+=9.81*p.m[i,0]
        p.omega=0.
        j=p.idx['Whisk']
        base=p.xyz[j].astype(float)
        A=Rotation.from_quat(p.state[j,3:7]).as_matrix()
        read=getattr(self.host,'_read_after_fetch',None)
        rc=(read(self._hands650) if read else None) or {n:self.host.read(n) for n in self._hands650}
        for start in (0,2):
            if self._pad650 is not None and self._pad650[0]!=start:continue
            names=self._hands650[start:start+2]
            (u,U),(v,V)=(rc[n] for n in names)
            pads=np.array((u+.000985*U[:,1],v-.000985*V[:,1]))
            centre=pads.mean(axis=0)
            local=(pads-base)@A
            gap=np.linalg.norm(pads[1]-pads[0])
            if (gap<.015 or gap>.052 or local[0,1]*local[1,1]>=0
                    or max(abs(local[:,2]-.115))>.029):continue
            levels=(.083,.088,.115,.148,.162)
            rx=np.interp(local[:,2],levels,(.025,.034,.037,.034,.021))
            ry=np.interp(local[:,2],levels,(.016,.023,.026,.024,.017))
            depth=ry*np.sqrt(np.maximum(0.,1.-(local[:,0]/rx)**2))-abs(local[:,1])
            if min(depth)<=0.:continue
            if self._pad650 is None:self._pad650=(start,(centre-base)@A,centre)
            _,anchor,previous=self._pad650
            offset=A@anchor
            error=centre-(base+offset)
            if np.linalg.norm(error)>.019:break
            speed=(centre-previous)/h-p.vel[j,:3]-np.cross(p.vel[j,3:],offset)
            compression=float(min(depth))
            normal=min(4.,810.*compression)
            # Static friction is bounded by the smaller of the two normal
            # loads. The housing can slip free. No supporting pose, imposed
            # velocity or weight compensation is applied.
            desired=190.*error+1.55*speed
            desired+=A[:,2]*(A[:,2]@(600.*error+12.*speed))
            force=desired*min(1.,2.*.72*normal/max(1e-9,np.linalg.norm(desired)))
            axis=(pads[1]-pads[0])/gap
            pair=np.array((force*.5+normal*axis,force*.5-normal*axis))
            for name,pt,F in zip(names,pads,pair):
                self.host.sim.apply_force_at_pos(self.host.sid,self._ids650[name],
                    carb.Float3(*map(float,-F)),carb.Float3(*map(float,pt)),'Force')
                external[j]+=F
                couples[j]+=np.cross(pt-base,F)
            self._pad650=start,anchor,centre
            # A squeeze switch is a candidate control mapping. Shaft speed,
            # fluid load, wire immersion, foam and sound all use 109.
            if compression>=.0015:p.omega=78.
            self._grip650.append(dict(substep=k,links=names,pads_m=pads,local_m=local,compression_m=compression,
                force_N=pair,motor_target_rad_s=p.omega))
            return
        self._pad650=None

    def passive(self,i,dt):
        c=self.state
        if not i:
            c.b.tick()
            self.sequence=c.p.step(c.b,None)
        if not math.isclose(next(self.sequence),dt):raise RuntimeError('step mismatch')

    def observe(self,i,dt):
        if i==11:
            if next(self.sequence,None) is not None:raise RuntimeError('extra step')
        c=self.state
        tr=self.host.eng.get_rigidbody_transformation('/World/M05Start')
        if not tr.get('ret_val'):raise RuntimeError('missing pushbutton readback')
        self._stroke652.append(float(tr['position'][1])-self.start652[1])
        if i==11:
            if len(self._stroke652)!=12:raise RuntimeError('missing 240 Hz button samples')
            # The selected microwave accepts a single request per full
            # 20 Hz interval and applies its own bowl and gate interlock.
            if abs(c.p.transforms[self._switch652,1]-self.start652[1]-self._stroke652[-1])>1.e-6:
                raise RuntimeError('switch tensor and PhysX disagree')
            c.heater=510. if min(self._stroke652)>=.0025 else 0.
            c.interact()
        return dt

    def project(self):
        s=self.state
        a=s.p.record()
        if np.any(a['applied_N']):raise RuntimeError('native motion fixture active')
        r=snapshot(dict(**s.b.record(),actuation=a,cabinet=s.cabinet))
        out=self.reduce(self.tick,r)
        if self._grip650:
            out['housing_contact']=self._grip650
            self.assist+=sum(np.linalg.norm(q['force_N'],axis=1).sum() for q in self._grip650)/12.
        if self._grip650 or s.b.shafts.samples:
            out['rotor']=s.b.shafts.record()

        out.update(chocolate_C=r["chocolate_C"],button_m=self._stroke652,absorbed_J=r["absorbed_J"],solid_g=r["solid_g"],wall_C=s.b.v["mix"].wall,
                   gate_counterweight_N=float(s.p.m[s.p.idx["Gate"],0])*9.81)
        out.update(actuation=a,cabinet=s.cabinet,native=r['volumes'],finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')])
        return out
    def surface(self):
        self.ready()
        b=self.state.b
        return {'/World/M05Bowl':273.15+b.v['mix'].wall,'/World/M05White':273.15+b.v['white'].skin,
                '/World/M05Cream':273.15+b.v['cream'].skin,'/World/M05Sugar':273.15+b.v['sugar'].skin}
    def publish(self):
        self.state.p.publish()
        g=self._visual650
        b=self.state.b
        with Usd.EditContext(self.host.stage,self.host.stage.GetSessionLayer()):
            edits=g.Edits()
            self._white650.draw(b.v['white'],b,edits)
            key=(b.shafts.angle,b.v['wire'].ml,b.v['wire'].peak,b.wet_height['wire'])
            if self._shaft_key650!=key:
                for j,(op,bulb,sleeves,curves) in enumerate(self._rotors650):
                    edits.set(op,float(np.degrees(b.shafts.angle*(2*j-1))%360.))
                    g.wet_wires(b,j,bulb,sleeves,curves,edits)
                self._shaft_key650=key
            edits.flush()
    def listen(self):return self.mic.sample(self.state,np.mean(self.ears[-1],axis=0))[0]
    def release(self):
        self.state.p.all=self.state.p.tensor=None
        self.sequence=None

    def reduce(self,t,r):
        if t:
            (issued,unstirred,longest,finished_fold,melt,loose,soft,stiff,old_energy,old_solid,old_gentle,
             old_deposited,prior,before_chill,last_chill)=self.history
        a=r["actuation"];v=r["volumes"];w=v["white"];mix=v["mix"]
        blade,bowl,tray=[a["bodies"].index(k) for k in ("Blade","Bowl","Tray")]
        g=[v["glass"+str(i)] for i in range(4)]
        cream=[v["cap"+str(i)]["g"][3] for i in range(4)]
        curls=[v["curls"+str(i)]["g"][4] for i in range(4)]
        cold=min(x["chill_s"] for x in g)
        solid=math.fsum(r["solid_g"])
        remaining=(w["g"][0],v["sugar"]["g"][1],solid,v["cream"]["g"][3],r["shaving_stock_g"])
        # Cook.land_spoonfuls credits exactly one of these mass counters per
        # deposit into the mixer. The sum is invariant to how batches were named.
        deposited=r["first_foam_g"]+r["remaining_fold_g"]
        gentle=r["gentle_work_J"]
        power=r["microwave_W"]
        energy=r["absorbed_J"]
        if any(not math.isfinite(x) or x<0 for x in (deposited,gentle,power,energy)):
            raise ValueError("Invalid physical mousse history")
        if t==0:
            issued=remaining
            if deposited or gentle or energy or power:raise ValueError("Non-raw heating or foam")
            unstirred=longest=0
            finished_fold=0.
            if r["stir_travel_m"]!=0 or r["fold_work_J"]!=0:raise ValueError("Non-raw baseline")
            melt=0.
            loose=r["fold_work_J"]
            soft=w["peak_m"]
            stiff=soft
        else:
            # Count delivered control intervals, not the wall clock or a heater command.
            # A pause alone does not reset the clock. Only a submerged moving
            # blade can do that. Stop charging once the last solid has melted.
            if (abs(energy-old_energy-power*.49*.05)>1.e-6
                    or power!=r["cabinet"]["delivered_W"] or (power and not r["cabinet"]["microwave_closed"])):
                raise ValueError("Inconsistent microwave exposure")
            if power>0 and old_solid>0:
                unstirred+=1
                longest=max(longest,unstirred)
            # Batch.stir accumulates gentle work below 0.29 m/s. Its blade
            # shear acts before this tick's new spoonfuls land. No credit
            # for work on a previous delivery or after the mousse is plated.
            if deposited<old_deposited-1.e-7 or gentle<old_gentle-1.e-10:
                raise ValueError("Non-monotone foam history")
            if deposited>old_deposited+1.e-8:
                finished_fold=0.
            elif deposited>0 and not any(x["g"][2]>0 for x in g):
                finished_fold+=max(0.,gentle-old_gentle)
            travel=r["stir_travel_m"]-prior
            if travel< -1.e-7:raise ValueError("Negative blade travel")
            if travel>0 and mix["g"][0]<=.01 and r["absorbed_J"]>0:
                # Batch.stir: travel = |v_rel| * dip * dt. Integrate only
                # liquid drag; total tool load also includes unmelted solids.
                speed=math.dist(a["velocity"][blade][:3],a["velocity"][bowl][:3])
                if power==0 and speed>0 and mix["g"][2]>0:
                    unstirred=0
                melt+=travel*min(1.5,(.35+.22*mix["viscosity_Pa_s"])*speed)
            if w["g"][1]==0:soft=max(soft,w["peak_m"])
            elif w["g"][1]>0:stiff=max(stiff,w["peak_m"])
            if r["remaining_fold_g"]==0:loose=r["fold_work_J"]
        old_energy,old_solid,old_gentle,old_deposited=energy,solid,gentle,deposited
        prior=r["stir_travel_m"]
        if not cold:before_chill=[(x["core_C"],x["structure"]) for x in g]
        if not before_chill:raise ValueError("Missing pre-chill sample")
        if cold>0 and cold>last_chill and not (r["cabinet"]["closed"] and r["cabinet"]["inside"]):
            raise ValueError("Cabinet open during chilling")
        last_chill=cold
        masses=[math.fsum(x["g"]) for x in g]
        ids=["glass"+str(i) for i,x in enumerate(g) if min(x["g"][:3])>0 and x["structure"]>0]
        vals=dict(microwave_energy_J=r["absorbed_J"],melt_stir_J=melt,solid_chocolate_g=solid,
            soft_peak_mm=soft*1000,stiff_peak_gain_mm=(stiff-soft)*1000,whisk_work_J=r["whisk_work_J"],
            max_unstirred_heat_s=longest/20,last_foam_fold_J=finished_fold,
            initial_mix_J=loose,fold_work_J=r["fold_work_J"]-loose,
            retained_air_ml=math.fsum(x["air_ml"] for x in g),min_chill_s=cold,
            min_cooling_K=min(q[0]-x["core_C"] for q,x in zip(before_chill,g)),
            min_structure_gain=min(x["structure"]-q[1] for q,x in zip(before_chill,g)),
            glasses_with_cream=sum(y>0 for y in cream),glasses_with_shavings=sum(y>0 for y in curls),
            set_glasses=len(ids),min_set_mass_g=min(masses))
        if not t:
            vals.update(filled_glasses=sum(x>0 for x in masses),melted_chocolate_g=mix["g"][2],
                        whipped_whites_g=w["g"][0]*w["air_fraction"])
        if max(map(abs,r["balance_g"]))>1e-5:raise ValueError("Component imbalance")
        lots={}
        for j,(name,unit,scale) in enumerate(BASIS):
            if remaining[j]<-1e-8 or remaining[j]>issued[j]+1e-7:raise ValueError("Invalid donor "+name)
            left=max(0.,min(issued[j],remaining[j]))
            lots[name]=dict(unit=unit,issued=issued[j]/scale,used=(issued[j]-left)/scale,remaining=left/scale)
        # The glasses are rigidly part of the tray. Include the rotation at
        # their four offset centres in the velocity bound.
        speed=math.hypot(*a["velocity"][tray][:3])+math.hypot(*a["velocity"][tray][3:])*math.hypot(.051,.05,.007)
        self.history=(issued,unstirred,longest,finished_fold,melt,loose,soft,stiff,old_energy,old_solid,old_gentle,old_deposited,prior,before_chill,last_chill)
        return dict(tick=t,values=vals,lots=lots,
                   assist_N=math.fsum(math.hypot(*f) for f in a["applied_N"]),
                   min_support_N=a["support_N"][tray][2],max_speed_m_s=speed,served_ids=ids,
                   measured=dict(egg_white_g=w["g"][0],max_mass_error_g=max(map(abs,r["balance_g"])),
                      min_cream_g=min(cream),min_curls_g=min(curls),min_glass_g=min(masses),
                      material_chill_s=min(x["material_s"] for x in g)))




BASIS=(("egg white","count",33),("caster sugar","tbsp",12.5),("dark chocolate","g",1),
       ("creme fraiche","tbsp",15),("garnish chocolate","g",1))
