"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,set):return sorted(plain(v) for v in obj)
    if isinstance(obj,(tuple,list,np.ndarray)):return [plain(v) for v in obj]
    if isinstance(obj,np.generic):obj=obj.item()
    if isinstance(obj,float) and not math.isfinite(obj):raise ValueError('nonfinite sensor value')
    return obj

class Base:
    spatial_paths=()
    substeps=1
    def __init__(self,h):
        self.host=h
        if (h.task,h.station["revision"])!=(TASK,REVISION):
            raise ValueError("Incorrect physical model")
        self.source=h.payload
        self.root=h.root.parent
        directory=self.source/'task'
        self.module='_behavior_'+h.task
        if self.module not in sys.modules:
            if (directory/'__init__.py').is_file():
                spec=importlib.util.spec_from_file_location(self.module,directory/'__init__.py',submodule_search_locations=[str(directory)])
                package=importlib.util.module_from_spec(spec)
                sys.modules[self.module]=package
                spec.loader.exec_module(package)
            else:
                import types
                package=types.ModuleType(self.module)
                package.__path__=[str(directory)]
                sys.modules[self.module]=package
        if Path(sys.modules[self.module].__path__[0])!=directory:raise RuntimeError('mixed task modules')
        self.tick=0
        self.display=-1
        self.rows=[]
        self.pending=False
        self.packet=self.pcm=self.meter=None
    def native(self,name):
        return importlib.import_module(self.module+'.'+name)
    def dynamic(self,paths):
        self.tracked=set()
        for path in paths:
            body=P.RigidBodyAPI.Get(self.host.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing movable body '+path)
            self.tracked.add(path.rsplit('/',1)[1])
    def probe_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.probe)
        if not tr['ret_val']:raise RuntimeError(self.probe)
        return [float(tr['position'][i]) for i in range(3)]+[float(tr['rotation'][i]) for i in range(4)]
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def loads(self):
        out={}
        for pair,(impulse,point) in self.host.hits.items():
            if impulse<=0 or not any(k.startswith('robot_') for k in pair):continue
            for k in pair:
                if k in self.tracked:out[k]=out.get(k,0.)+20*float(impulse)
        return out
    def snapshot(self,values,**extras):
        loads=self.loads()
        self.packet=plain(dict(tick=self.tick,values=values,robot_force_N=sum(loads.values()),robot_loads_N=loads,
                               ears_m=self.ears(),substeps=len(self.rows),**extras))
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.tick!=self.host.tick:raise RuntimeError('incomplete interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no sound interval')
        return self.pcm
    def durations(self):yield from (1/(20*self.steps_per_tick),)*self.steps_per_tick
    def before(self,dt):
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected physics call')
        self.pre(dt)
        self.pending=True
    def after(self,dt):
        if not self.pending:raise RuntimeError('missing solve')
        self.rows.append(self.post(dt))
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=self.steps_per_tick:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.commit()
        self.rows.clear()
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.paint()
            self.display=self.tick
    def close(self):
        if self.meter is not None:
            for key in ('subscription','joint_subscription','sub'):
                if hasattr(self.meter,key):setattr(self.meter,key,None)
        self.meter=None

TASK='01C2'
REVISION='curry106'
class Adapter(Base):
    """True carriage reaction on the original local two-substep driver."""
    steps_per_tick=2
    probe='/World/GripCarriage'
    def _hand656(self,side):
        names=['robot_'+side+'_link'+j for j in ('7','8')]
        (u,R),(v,S)=[self.host.read(n) for n in names]
        a=u+.000985*R[:,1]
        b=v-.000985*S[:,1]
        return names,np.array([a,b]),R,float((b-a)@R[:,2])
    def _push656(self,names,points,reaction):
        import carb
        h=self.host
        for n,p in zip(names,points):
            h.sim.apply_force_at_pos(h.sid,T.sdfPathToInt('/World/'+n),
                    carb.Float3(*map(float,reaction*.5)),carb.Float3(*map(float,p)),'Force')
    def _operator656(self):
        b=self.state
        m=self.m
        for side in ('fr','fl'):
            if self.link and self.link[0]!=side:continue
            names,pts,R,gap=self._hand656(side)
            mid=pts.mean(0)
            if not self.link:
                p,Q=self.host.read("GripCarriage")
                q=(pts-p)@Q
                rad=abs(q[:,:2]@(Q.T@R[:,2])[:2])
                if gap<.01 or gap>.028 or max(rad)>.015 or np.linalg.norm(q[:,:2].mean(0))>.012:continue
                if min(q[:,2])<-.207 or max(q[:,2])>0.:continue
                if not all(n in self._touch for n in names):continue
                self.link=side,self.local(mid)-b.p,R.copy()
            _,offset,U=self.link
            goal=self.local(mid)-offset
            if gap>.030 or np.linalg.norm(goal-b.p)>.055:
                self.link=None
                break
            self.pair=names,pts
            self.docking()
            if not b.attached and self.contactN>.04 and not b.tool and not self.tab and not self.docked:
                for key in ('spices',*m.aroma[2:],'soaked','coriander','toast','saucer','chicken','veg','can0','can1','stock','basil','fish_sauce','palm_sugar','lime_leaf'):
                    if key not in m.sites or b.g(key)<1.e-6 or b.lids.get(key,0)>.09:continue
                    dest=m.site(key)
                    if m.normal(dest-b.p)<=.005 and m.normal(b.v)<=.065:
                        b.lock(key,dest)
                        b.tool='clamp'
                        b.radius,b.height=m.sites[key][3:]
                        b.meter=0.
                        b.rate={'spices':10.,'toast':10.,'chicken':258.,'soaked':54.,'can0':66.,'can1':66.,'stock':26.}.get(key,max(10.,b.g(key)*1.8))
                        break
            angle=0.
            if b.attached:
                # Proposed proportional force trigger for the original roll actuator.
                # Use the smaller measured opposed contact force from the
                # previous completed interval, independently of the receiver.
                # Saturation on one fingertip can mimic a hard squeeze.
                # The differential pad travel provides the second input of
                # the tilt clutch, measured from actual finger encoders.
                j=14 if side=='fr' else 6
                q=self.host.state()['joint_positions'][j:j+2]
                self.travel=abs(q[0]-q[1])
                angle=self.trigger(q)
                # Flight() tests the real impact against the rim. A miss
                # goes into loss rather than into the receiving vessel.
                receivers=tuple(k for k in ('toast','mill','pan','saucer','jar',*m.bowls) if k!=b.attached and b.lids.get(k,0)<.09)
                b.destination=min(receivers,key=lambda n:m.normal(b.lip()[:2]-m.site(n)[:2]))
                if m.normal(b.p-m.site(b.attached))<=.005 and m.normal(b.v)<.065 and abs(b.angle)<.1 and ((gap>.024 and self.gripN<.04) or (b.g(b.attached)<1e-6 and self.rest_N>0)):
                    self.docked=b.attached
                    b.record('return',tool=b.attached,p=b.p.copy(),N=self.rest_N)
                    b.attached=b.destination=b.tool=''
                    b.load=0.
            if self.docked and self.docked not in self.ports and m.normal(b.p-m.site(self.docked))>.023:
                self.docked=''
            if b.tool in ('measure','scoop','rice','ladle','pinch'):
                j=14 if side=='fr' else 6
                squeeze=self.trigger(self.host.state()['joint_positions'][j:j+2])
                if b.tool=='pinch':
                    # Over-centre jaw spring holds the grip between pad impacts.
                    # A measured return stroke is required to reopen the jaws.
                    self.trim_pads(squeeze,sum(self.host.state()['joint_positions'][j:j+2])-.065)
                else:angle=self.utensil(squeeze)
            if b.tool in ('wood','scraper'):
                b.where='mill' if b.tool=='scraper' else min(('pan','toast'), key=lambda k:np.linalg.norm(b.p[:2]-m.site(k)[:2]))
            return goal,angle,False
        if b.attached:
            if m.normal(b.p-m.site(b.attached))>.005:raise RuntimeError('unsupported dropped cup')
            b.attached=b.destination=b.tool=''
            b.load=0.
        self.pair=None
        return b.p.copy(),0.,True


    def install(self):
        from pxr import UsdGeom as G,Gf
        h=self.host;s=h.stage
        os.environ['EN26_TRIAL_ROOT']=str(h.out)
        import shutil,subprocess
        folder=h.out/'runtime';folder.mkdir()
        (h.out/'references').mkdir()
        shutil.copy2(self.root/'references/recipe.json',h.out/'references/recipe.json')
        os.environ['EN26_TRIAL_ROOT']=str(folder)
        for name,source in [('project','project.cpp'),('muscle','muscle.cu')]:
            subprocess.run(['g++','-x','c++','-O3','-ffp-contract=off','-march=native','-std=c++17','-fPIC','-shared',str(self.source/'task'/source),'-o',str(folder/(name+'.so'))],cwd=folder,check=True)
        self.m=m=self.native('curry')
        self.sound=self.native('sensors').Sound()
        self.state=b=m.Batch(driver=self,verify=False)
        b.load=.001*b.g("cup");b.radius=b.height=0.
        self.offset=np.array([0.,0.,.309])
        self.spec=json.loads((self.source/'amounts.json').read_text())['lots']
        self.origin={k:dict(d) for k,d in b.box.items()}
        # Recreate the solver's absent 180 gram carriage, keeping its original rest.
        # A gravity-compensated guide supports its exposed physical handle with no action targets.
        if s.GetPrimAtPath(self.probe):raise RuntimeError('duplicate carriage')
        pos=self.world(b.p+self.offset)
        obj=G.Xform.Define(s,self.probe)
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        p=obj.GetPrim()
        P.RigidBodyAPI.Apply(p);P.MassAPI.Apply(p).CreateMassAttr(.18)
        X.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
        X.PhysxRigidBodyAPI.Apply(p).CreateLinearDampingAttr(.15)
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(.000001)
        cap=G.Capsule.Define(s,self.probe+'/Grip')
        cap.CreateHeightAttr(.205);cap.CreateRadiusAttr(.012);cap.CreateAxisAttr('Z')
        cap.AddTranslateOp().Set(Gf.Vec3d(0.,0.,-.104))
        cap.CreateDisplayColorAttr([(.58,.38,.19)])
        P.CollisionAPI.Apply(cap.GetPrim());X.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(.00018)
        # Translation-only carriage. Batch.angle is the separate rolling DOF.
        slide=P.Joint.Define(s,'/World/CarriageGuide656')
        slide.CreateBody1Rel().SetTargets([self.probe])
        for axis in ('rotX','rotY','rotZ'):
            limit=P.LimitAPI.Apply(slide.GetPrim(),axis)
            limit.CreateLowAttr(1.)
            limit.CreateHighAttr(-1.)
        self.dynamic([self.probe])
        self.link=self.pair=None
        self.gripN=self.contactN=self.travel=0.
        self.rest_N=self.counter_N=0.
        self._touch=set()
        self.ports={'wood':(.209,-.797,.012),'scraper':(.143,-.797,.012),
                    'measure':(.081,-.797,.012),'scoop':(.011,-.797,.012),
                    'rice':(-.073,-.801,.012),'ladle':(.682,-.797,.012),
                    'pinch':(.687,-.64,.012)}
        self.docked=''
        self.last_rack=''
        self.toolhome=None
        self.tab=None
        self.hinge_Nm=0.
        self.prev_log=0
        # The ID space of curry106 is fixed from reset to plating.
        if b.idkeys[:20]!=[('chicken',i) for i in range(20)]:
            raise ValueError('unknown chicken identity layout')
        self.cook_events=[None]*20
        self.finish_stock=False
        self.cooled_grams=0.
        self.heated_seeds=0.
        self.paste_grind=False
        self.pressure=False
        self.ref_flow=0.
        self.keys=('toast','wide','more','less','pulse')
        self.stations=np.array([[.355+i*.064,-.797,.060] for i in range(len(self.keys))])
        self.depressed=np.zeros(len(self.keys))
        self.press=np.zeros(len(self.keys),bool)
        self.panel_N=0.
        self.watts=(0.,610.,858.,1020.,1190.,1520.,2580.)
        self.wide=0
        self.toast_on=False
        self.prev_pan=b.panHeat
        self.cooled=self.coated=self.sep=0.
        self.mill_dose=0.
        self.in_bowl=0.
        self.home=b.p.copy();self.clocks=dict(toasted_spices_s=0.,paste_fry_s=0.,simmer_s=0.)
        self.drained=False
        self.previous_tool=None
        self.visible_scene=CurryDisplay(self)
    @staticmethod
    def world(p):return np.array([-1.421-p[1],-1.007+p[0],.976+p[2]])
    @staticmethod
    def local(p):return np.array([p[1]+1.007,-1.421-p[0],p[2]-.976])
    def start(self):
        b=self.state
        self.id=T.sdfPathToInt(self.probe)
        self.previous=self.local(self.probe_pose())-self.offset
        if not np.allclose(self.previous,b.p,atol=1e-6,rtol=0):raise ValueError('initial carriage')
        self.observe()
    def step(self,force):
        h=self.host
        # Original 25 ms duty period subdivided for the robot joints. Apply only
        # material reaction and weak passive damping, never a trajectory servo.
        raw=np.array([-force[1],force[0],force[2]])
        if self.pair:raw[2]-=.18*9.81 # guide already compensates the carriage
        raw[2]+=self.panel_N
        # A spring assist fitted to the guided hoist takes the excess
        # above its rated free-hand payload (185 g). Saturation at 5 N.
        # The full gravity load remains in the batch balance. Subtract
        # the measured support only from the load transmitted to the hand.
        self.counter_N=min(5.,max(0.,self.state.load-.185)*9.81) if self.pair else 0.
        for i in range(6):
            if self.pair:
                f=self.state.F
                self._push656(*self.pair,np.array([f[1],-f[0],-f[2]+self.counter_N]))
            pos=self.world(self.previous+self.offset)
            net=raw.copy()
            # Unilateral worktop contact under the load. In the reference
            # run the carriage is actively held at the counter surface.
            # Robot wrists yield under the 660 g chicken bowl, hence the
            # original unsupported free-space path can sink below the top.
            b=self.state
            self.rest_N=0.
            if b.attached:
                p_now=self.local(self.probe_pose())-self.offset
                z0=self.m.sites[b.attached][2]
                reach=math.hypot(*(p_now[:2]-self.m.site(b.attached)[:2]))
                if reach<self.m.sites[b.attached][3]*.65 and abs(b.angle)<.14:
                    speed=(p_now[2]-last)*240 if i else b.v[2]
                    if p_now[2]<z0:
                        self.rest_N=float(np.clip(1200*(z0-p_now[2])-12*speed,0,20))
                        net[2]+=self.rest_N
                last=p_now[2]
            h.sim.apply_force_at_pos(h.sid,self.id,tuple(net),tuple(pos))
            h.sim.simulate(1/240,h.t);h.sim.fetch_results();h.t+=1/240
        p=self.local(self.probe_pose())-self.offset
        v=(p-self.previous)*40;self.previous=p
        self.rows.append([p,v,force])
        return p,v
    def durations(self):
        b=self.state
        target,ang,off=self._operator656()
        self.controls()
        self.hinge()
        b.tick_once(target,aim=ang,multi=1,release=off)
        self.capture_dose()
        self.history()
        self._touch={v for pair,row in self.host.hits.items() if 'GripCarriage' in pair and row[0]>0 for v in pair if v.startswith('robot_')}
        self.gripN=min([20*sum(row[0]for pair,row in self.host.hits.items()if n in pair and 'GripCarriage' in pair)for n in self._touch]or[0]) if len(self._touch)==2 else 0.
        # Once the collar has locked under two opposing contacts, the
        # same short-travel lever is operable from either pad. It still
        # requires measured impulse from a fingertip on the handle.
        self.contactN=max((20*row[0] for pair,row in self.host.hits.items()
             if 'GripCarriage' in pair and any(k.startswith('robot_') and k.endswith(('link7','link8')) for k in pair)),default=0.)
        if off and np.linalg.norm(b.F)>0:raise RuntimeError('unexpected actuator')
        return ()
    def commit(self):
        b=self.state
        if self.loads():b.jolt+=.05*sum(self.loads().values())
        self.pcm=self.sound.audio(b,self.local(self.ears().mean(0)))
        self.observe()
    def observe(self):
        b=self.state;m=self.m
        lots={}
        for k,spec in self.spec.items():
            keys=('cream','serum') if k=='coconut_milk' else (k,)
            total=spec['total_g']
            if k=='green_paste':spent=sum(b.dose)
            else:
                left=sum(b.box[key].get(n,0.) for key,row in self.origin.items() for n in keys if n in row)
                if abs(total-left)<1.e-7:left=total
                spent=total-left
            if k=='onion_ice_water' and b.curl>0 and abs(total-left)<1.e-7:spent=left
            if abs(spent)<1.e-7:spent=0.
            if abs(spent-total)<1.e-7:spent=total
            if spent<-1.e-7 or spent>total+1.e-7:raise ValueError(('out of inventory',k,spent,total))
            u=spec['issued']*(spent/total)
            lots[k.replace('_',' ')]=dict(unit=spec['unit'],issued=spec['issued'],used=u,remaining=spec['issued']-u)
        bowls=list(m.bowls)
        plated=[k for k in bowls if b.box[k].get('cooked_rice',0)>0 and any(i<20 for i in b.ids[k])]
        rice=[k for k in bowls if b.box[k].get('cooked_rice',0)>0]
        topping=lambda key:sum(b.box[k].get(key,0.) for k in rice)
        ready=(b.core[:20]>=70)&(b.set[:20]>=.99)
        # "Until the chicken is cooked" is a material transition in
        # curry106. Require both readings on the same in-pan sample,
        # separately for each strip. A cooling cooked strip retains its
        # degree of set. The live core temperatures remain independent.
        for j in b.ids['pan']:
            if j<20 and self.cook_events[j] is None and ready[j]:
                self.cook_events[j]=dict(id=int(j),tick=int(b.tick),
                    core_C=float(b.core[j]),set_fraction=float(b.set[j]))
        raw=sum(event is None or b.set[j]<.99
                for j,event in enumerate(self.cook_events))
        weight=b.origin[:20]-b.juice[:20]
        vals=dict(self.clocks,chicken_cooked_g=weight[b.core[:20]>=70].sum(),curry_paste_g=b.batchmass,
            soaked_lemongrass_lots=int(b.box['soaked']['lemongrass']>0),cooled_spices_g=b.g('toast') if b.seedHeat<35 and b.fragrant>0 else 0.,
            processor_work_J=b.energy,scraped_paste_g=.12*b.batchmass*(1-math.exp(-27*b.scrapeWork)),
            jarred_excess_g=b.g('jar'),separated_oil_g=b.fat,coated_chicken_g=b.pan.get('chicken',0)*min(b.coat[:20]),
            cooked_core_g=weight[ready].sum(),rice_bowls=len(rice),raw_chicken_pieces=raw,rice_with_curry=len(plated),
            coriander_on_rice_g=topping('coriander_garnish'),chilli_on_rice_g=topping('red_chilli'),
            spring_onion_on_rice_g=topping('spring_onion'),lime_wedge_g=topping('lime_wedge'))
        vals.update(cooled_spices_g=self.cooled,coated_chicken_g=self.coated,separated_oil_g=self.sep,
            jarred_excess_g=b.g("jar") if b.lids["jar"]>.95 else 0.)
        self.snapshot(vals,lots=lots,served_ids=plated,assist_N=sum(self.loads().values())+np.linalg.norm(b.F),
            min_support_N=min(b.g(k) for k in bowls)*.00981,max_speed_m_s=np.linalg.norm(b.V,axis=1).max(),
            carriage_m=b.p,velocity_m_s=b.v,material_s=b.t,reactive_steps=self.rows,
            cook_events=self.cook_events,grip_N=self.gripN,finger_peak_N=self.contactN,travel_m=self.travel,connected=self.link is not None,cmd_N=b.F.copy(),tilt=b.angle,mill_g=b.g("mill"),inflight_g=sum(sum(v[2].values()) for v in b.flying),loss_g=b.g("loss"),assigned=b.attached,temperature_C=b.T,pan_C=b.panHeat,balance_g=b.balance(),
            toast_W=b.toastW,pan_W=b.power,toast_C=b.toastHeat,seed_C=b.seedHeat,
            toast_g=b.g("toast"),pan_g=b.g("pan"),spices_g=b.g("spices"),fragrance=b.fragrant,
            panel_N=self.panel_N,counter_N=self.counter_N,rest_N=self.rest_N,key_depth_m=self.depressed,motor_Nm=b.motor,
            spindle_rad_s=b.spindle,grind=b.grind,lids=b.lids,stir=b.stir,tool=b.tool,
            scoop_g=b.g("cup"),gate=b.gate,squeeze_N=b.squeeze,hinge_Nm=self.hinge_Nm,tab=self.tab,rack=self.docked,scrape_J=b.scrapeWork,field_C=b.field,evap_g=b.ev,skin_C=b.skin[:20],bottom_C=b.bottom[:20],core_C=b.core[:20],set_fraction=b.set[:20],brown=b.brown[:20],pan_ids=b.ids['pan'],core_min_C=min(b.core[:20]),coat_min=min(b.coat[:20]))
    def trigger(self,q):
        # Mechanical differential with an over-centre stop. After the two-tip
        # lock, use actual lever travel and continued finger impulse.
        self.travel=abs(q[0]-q[1])
        if self.contactN<.035 or not self.link:return 0.
        return float(np.clip(max(min((self.gripN-7.0)*1.10,(self.travel-.006)*340),
                          (sum(q)-.065)*180.),0.,2.1))
    def docking(self):
        # Passive detent. A head may only change while its socket and the
        # guide nose coincide, with the grip held and the cup empty.
        b=self.state
        if b.attached or self.tab:return
        close=next((k for k,v in self.ports.items() if np.linalg.norm(b.p-v)<.006),None)
        if self.last_rack and np.linalg.norm(b.p-self.ports[self.last_rack])>.022:
            self.last_rack=''
        if not close or self.last_rack or self.contactN<.04 or np.linalg.norm(b.v)>.12:return
        if b.tool and b.tool!=close:return
        if b.g('cup')>1.e-6 or b.airroll or abs(b.angle)>.07:return
        self.last_rack=close
        if b.tool:
            b.tool=''
            b.destination=''
            b.load=0.
            b.active_pick=None
            b.wall_force[:]=0.
        else:
            b.tool=close
            if close in ('measure','scoop','rice','ladle','pinch'):
                b.scoopR,b.scoopH={'measure':(.018,.0168),'scoop':(.031,.036),
                    'rice':(.041,.031),'ladle':(.060,.036),'pinch':(.014,.023)}[close]
                b.radius,b.height=b.scoopR,b.scoopH
                b.gate=0.
                b.gap=.017
                b.load=.085
            b.record('tool_change',socket=close,attached=b.tool,point=b.p.copy(),N=self.gripN)
    def hinge(self):
        # Each real lid follows the measured guide around its hinge.
        # A grip on the tab with no tangential motion cannot move a lid.
        b=self.state
        self.hinge_Nm=0.
        if self.tab:b.wall_force[:]=0.
        if not self.link or b.attached or b.tool or self.contactN<.04:
            self.tab=None
            return
        for k in b.lids:
            if self.tab and self.tab!=k:continue
            r,h=self.m.sites[k][3:]
            hinge=self.m.site(k)+[0,r,h+.002]
            theta=b.lids[k]*math.pi/2
            delta=b.p-hinge
            pos=np.array([0.,-r*math.sin(theta),r*math.cos(theta)])
            dist=np.linalg.norm(delta-pos)
            if self.tab!=k and (dist>.006 or np.linalg.norm(b.v)>.07):continue
            if dist>.026:
                self.tab=None
                return
            self.tab=k
            tangent=np.array([0.,-math.cos(theta),-math.sin(theta)])
            target=float((delta-pos)@tangent)
            self.hinge_Nm=float(np.clip(130*r*target,-.26,.26))
            omega=self.hinge_Nm/.065
            theta=float(np.clip(theta+omega*.05,0,math.pi*.5))
            b.lids[k]=theta*2/math.pi
            b.wall_force=-tangent*self.hinge_Nm/r
            if abs(self.hinge_Nm)>1.e-5:b.record("lid",body=k,closed_fraction=b.lids[k],Nm=self.hinge_Nm,p=b.p.copy())
            return
    def utensil(self,squeeze):
        b=self.state;m=self.m
        if b.g('cup')>1.e-6 or b.airroll:
            # A refill needs a release of the clutch before another squeeze.
            if squeeze<.03:self.drained=True
            if self.drained:
                targets=m.bowls if b.tool in ('rice','ladle') else ('pan','jar')
                b.destination=min(targets,key=lambda k:np.linalg.norm(b.p[:2]-m.site(k)[:2]))
                if b.lids.get(b.destination,0.)>.09:b.destination=''
                if b.tool=='ladle' and abs(b.angle)<.04 and squeeze<.02:b.destination=''
                return squeeze
            return 0.
        b.destination=''
        if b.flying or abs(b.angle)>.05:return 0.
        if squeeze<.03 and not b.active_pick:
            b.gate=0.
            b.held_rice=None
            b.wall_force[:]=0.
        allowed={'measure':('mill',),'scoop':('can0','can1','mill','stock'),
                 'rice':('rice',),'ladle':('pan',)}
        if b.active_pick:
            k=b.active_pick['src']
            if b.p[2]-m.site(k)[2]>.12 and not b.active_pick['closing']:
                b.active_pick=None
                b.wall_force[:]=0.
                return 0.
            if squeeze>.5 and self.contactN>.04:b.active_pick['closing']=True
            return 0.
        if b.gate>0:return 0.
        for k in allowed[b.tool]:
            p=b.p-m.site(k)
            if np.linalg.norm(p[:2])>m.sites[k][3] or p[2]>.085 or b.lids.get(k,0)>.09:continue
            if k=='mill' and abs(b.spindle)>1:continue
            if k=='pan':b.prepare_dip()
            if b.tool=='scoop':
                b.radius=b.scoopR=.024 if k=='mill' else .031
                b.height=b.scoopH=.041 if k=='mill' else .036
            base=b.box[k]['serum']*1e-6/(math.pi*.04**2) if k.startswith('can') else 0.
            b.active_pick=dict(src=k,base=base,admit=0.,rho=1.04 if k=='mill' else .79 if k=='rice' else 1.,
                 head=0.,solids=False,closing=False,crossed={})
            self.drained=False
            break
        return 0.
    def capture_dose(self):
        b=self.state;m=self.m;a=b.active_pick
        if not a or not a['closing'] or b.gate<.999:return
        k=a['src']
        if a['head']<=0 or b.lids.get(k,0)>.09:
            b.active_pick=None
            return
        if k=='rice':
            p=b.p-m.site(k)
            if a['head']<.026 or sum(np.linalg.norm(q-p[:2])+.039<=b.scoopR for q in b.rice.values())!=1:
                b.active_pick=None
                return
        keys=m.aroma+m.seeds if k=='mill' else ['cream'] if k.startswith('can') else [lot for lot in b.box[k] if lot not in m.solid]
        cap=math.pi*(b.scoopR-.001)**2*b.scoopH*1.e6*a['rho']
        want=min(a['admit'],cap,sum(b.box[k].get(lot,0.) for lot in keys))
        if k=='rice':want=min(want,100.)
        if k=='mill':
            if abs(b.spindle)>1 or b.grind<=0.:
                b.active_pick=None
                return
            if b.tool=='measure':want=min(want,15.6)
            self.paste_grind=b.tool=='measure'
        else:self.paste_grind=False
        b.collect(keys,want)
        b.rate={'measure':23.,'scoop':90.,'rice':124.,'ladle':205.}[b.tool]
        b.meter=0.
    def trim_pads(self,squeeze,stroke):
        b=self.state;m=self.m
        if getattr(b,'closing',None):
            if stroke>.0011:return
            for name in b.closing:
                o=b.trims[name]
                self.native('contact').transfer(b.box['cup'],b.box['air'],o['lot'],o['g'])
                v=b.v+o['v']+.013*np.array([math.cos(o['a']),math.sin(o['a']),0.])
                v[:2]+=np.clip((o['rest'][:2]-o['q'][:2])*21,-.14,.14)
                if o['lot']!='lime_wedge':v[1]+=.076*math.sin(o['a']*5+o['q'][1]*267)
                o.update(owner='air',q=b.p+o['q'],v=v,spin=v[0]/max(.012,o['r']),support=None)
                b.record('gravity_release',name=name,point=o['q'].copy(),vel=v.copy(),g=o['g'],normal_N=0.)
            b.gap=.017;b.load=.085;b.squeeze=0.;b.closing=[]
            return
        if squeeze<=.4:return
        for k in ('garnish','onion'):
            delta=b.p-m.site(k)
            if np.linalg.norm(delta[:2])>m.sites[k][3]:continue
            b.hand=np.array([.020 if k=='garnish' and delta[1]>0 else .011,.021])
            hits=[]
            for name,o in b.trims.items():
                if o['owner']!=k:continue
                x,y,z=o['q']-delta
                if abs(x)<.017 and abs(y)<b.hand[0] and -.008<z<b.hand[1]:hits.append(name)
            if not hits:continue
            width=max(b.trims[n]['r'] for n in hits)
            b.gap=max(width-.0012,b.gap-.003)
            b.squeeze=min(1.5,740*max(0.,width-b.gap))
            if sum(b.trims[n]['g'] for n in hits)*.00981>2*.4*b.squeeze:continue
            b.trim_started=True;b.closing=[]
            for name in hits:
                o=b.trims[name]
                if b.gap>=o['r']:continue
                local=o['q']-delta
                self.native('contact').transfer(b.box[k],b.box['cup'],o['lot'],o['g'])
                o.update(owner='pads',q=local,rest=local.copy(),T=b.T[k],support='pinch')
                b.closing.append(name)
                b.record('grip_contact',name=name,source=k,point=local.copy(),force_N=b.squeeze,g=o['g'])
            b.load=.085+.001*b.g('cup')
            b.T['cup']=b.T[k]
            break
    def controls(self):
        b=self.state
        # Spring plungers at the front of the cart. 8 mm contact travel
        # closes the circuit. A switch must return before another press.
        xy=np.linalg.norm(b.p[:2]-self.stations[:,:2],axis=1)
        touch=(xy<.018) & (not b.attached and not b.tool)
        self.depressed=np.where(touch,np.clip(self.stations[:,2]-b.p[2],0.,.019),0.)
        self.panel_N=float(min(4.,90.*self.depressed.sum()+2.*max(0.,-b.v[2]))) if any(self.depressed) else 0.
        down=(self.depressed>=.008) & (self.contactN>.04) & bool(self.link)
        for i in np.flatnonzero(down & ~self.press):
            key=self.keys[i]
            if key=='toast':self.toast_on=not self.toast_on
            elif key=='wide':self.wide=0 if self.wide else 4
            elif key=='more':self.wide=min(len(self.watts)-1,self.wide+1)
            elif key=='less':self.wide=max(0,self.wide-1)
            b.record("switch",key=key,N=self.panel_N,p=b.p.copy(),travel_m=self.depressed[i])
        self.press=down | (self.press & (self.depressed>.003))
        b.toastW=580. if self.toast_on and b.attached!='toast' else 0.
        b.power=self.watts[self.wide]
        b.motor=.285 if down[-1] and b.lids['mill']>.95 else 0.
    def history(self):
        b=self.state
        # Match the 106 observation path: integrate only actual swept
        # segments of the tool at depth, never a requested duration.
        moving=np.linalg.norm(b.v[:2])>.02
        if b.tool=='wood' and moving and b.stir>0.:
            if b.where=='toast' and b.p[2]<.03 and b.g('toast')>0 and b.toastW>0:
                self.clocks['toasted_spices_s']+=.05
            if b.where=='pan' and b.p[2]<.04 and b.panHeat>=84 and b.pan.get('shallot',0)>0 and not b.ids['pan']:
                self.clocks['paste_fry_s']+=.05
        # The curry106 probe integrates heat and evaporation between
        # the final basil impact and the first finishing stock impact.
        arrivals=[evt['grams'] for evt in b.log[self.prev_log:]
                  if evt['event']=='impact' and evt['receiver']=='pan']
        if b.pan.get('basil',0)>0 and any(d.get('chicken_stock',0)>0 for d in arrivals):
            self.finish_stock=True
        if b.pan.get('basil',0)>0 and not b.ids['basil'] and not any(60<=j<72 for _,_,_,ids,_,_ in b.flying for j in ids) and not any(d.get('basil',0)>0 for d in arrivals) and not self.finish_stock and (b.boil>0 or b.panHeat>self.prev_pan):
            self.clocks['simmer_s']+=.05
        self.prev_pan=b.panHeat
        if not b.dilute:
            self.sep=max(self.sep,b.fat)
            self.coated=b.pan.get('chicken',0.)*min(b.coat[:20])
        for event in b.log[self.prev_log:]:
            if event['event']!='impact':continue
            d=event['grams'];k=event['receiver']
            seed_g=sum(d.get(n,0.) for n in self.m.seeds)
            if k=='saucer' and b.fragrant>0 and event['T']>30.:
                self.heated_seeds+=seed_g
            if k=='mill' and seed_g and event['T']<30.:
                self.cooled=min(self.heated_seeds,self.cooled+seed_g)
            if k=='pan' and self.paste_grind:
                dose=sum(d.get(n,0.) for n in self.m.seeds+self.m.aroma)
                if dose:b.dose.append(dose)
        self.prev_log=len(b.log)
        if b.energy>0 and b.grind>0:b.batchmass=max(b.batchmass,b.g('mill'))

    def paint(self):
        self.visible_scene.paint()
    def surface(self):
        return self.visible_scene.fields
    def surface_at(self,path,xyz):
        from scipy.spatial import cKDTree
        d=self.visible_scene
        p,t=d.spatial[path]
        if path not in d.trees:
            d.trees[path]=cKDTree(p,leafsize=32,balanced_tree=False,compact_nodes=False)
        dist,idx=d.trees[path].query(xyz)
        return np.where(dist<.012,t[idx]+273.15,0.)
    def close(self):
        if hasattr(self,'visible_scene'):self.visible_scene.cache.meat.close()
        super().close()

# Use curry106's exact incremental material buffers, topology and shaders.
# Only display geometry is authored here. All rigid bodies stay in PhysX.
from pxr import Gf,Sdf,Vt,UsdShade,UsdGeom as G
def array(v):return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,dtype=np.float32))
class CurryDisplay:
 def __init__(self,a):
    self.a=a
    self.stage=a.host.stage
    self.cache=a.native('live_mesh').Buffers()
    self.map=a.native('sensors').Mapper()
    self.materials={};self.obj={};self.visible=set();self.touched={}
    old=self.stage.GetPrimAtPath('/World/Reset_01C2')
    if not old:raise ValueError('missing 01C2 initial layout')
    # The typeless reset group does not propagate visibility to its children.
    old.SetActive(False)
    self.buttons=[]
    for name,q in zip(a.keys,a.stations):
        base='/World/Curry/Keys/'+name
        pos=a.world(q)
        for tag,r,h,z,c in [('collar',.020,.041,-.0395,(.090,.111,.128)),('button',.017,.022,-.011,(.33,.34,.32))]:
            o=G.Cylinder.Define(self.stage,base+'/'+tag)
            o.CreateHeightAttr(h);o.CreateRadiusAttr(r);o.CreateAxisAttr('Z')
            op=o.AddTranslateOp()
            op.Set(Gf.Vec3d(*(pos+[0.,0.,z])))
            att=o.CreateDisplayColorAttr([c])
        self.buttons.append((op,att))
    self.stem=G.Cylinder.Define(self.stage,'/World/Curry/Stylus')
    self.stem.CreateHeightAttr(.110);self.stem.CreateRadiusAttr(.0045)
    self.stem.CreateDisplayColorAttr([(.4,.38,.32)])
    self.tip=self.stem.AddTranslateOp()
    self.paint()
    a.display=0
 def paint(self):
    a=self.a;b=a.state
    self.tip.Set(Gf.Vec3d(*a.world(b.p+[0.,0.,.055])))
    for i,(op,att) in enumerate(self.buttons):
        op.Set(Gf.Vec3d(*a.world(a.stations[i]-[0.,0.,.011+a.depressed[i]])))
        on=(a.toast_on,a.wide>0,a.press[2],a.press[3],b.motor>0)[i]
        colour=(.88,.18,.046) if on else (.1,.21,.26)
        att.Set([colour])
    s=self.cache.build(b)
    self.publish(s)
    fields={a.probe:294.15,'/World/Curry/Keys':294.15,'/World/Curry/Stylus':294.15}
    self.spatial={};self.trees={}
    for label,mat,(p,idx,c,t,ids) in s.surfaces:
        if not len(t):continue
        key='/World/Curry/Surface_'+label
        if np.ptp(t)>1.e-4:
            self.spatial[key]=(p,t)
        fields[key]=273.15+float(t[0])
    self.fields=fields
    a.spatial_paths=set(self.spatial)
 def shader(self,mat,props):
    base='/World/Curry/Mat_'+mat;S=Sdf.ValueTypeNames
    M=UsdShade.Material.Define(self.stage,base)
    shader=UsdShade.Shader.Define(self.stage,base+'/Preview')
    shader.CreateIdAttr('UsdPreviewSurface')
    read=UsdShade.Shader.Define(self.stage,base+'/Pigment')
    read.CreateIdAttr('UsdPrimvarReader_float3')
    read.CreateInput('varname',S.String).Set('displayColor')
    read.CreateInput('fallback',S.Float3).Set((.6,.52,.42))
    shader.CreateInput('diffuseColor',S.Color3f).ConnectToSource(read.CreateOutput('result',S.Float3))
    shader.CreateInput('roughness',S.Float).Set(props[0]);shader.CreateInput('metallic',S.Float).Set(props[1])
    if mat in ('wet_cut','film'):
        shader.CreateInput('clearcoat',S.Float).Set(.91 if mat=='film' else .57)
        shader.CreateInput('clearcoatRoughness',S.Float).Set(.075 if mat=='film' else .16)
        shader.CreateInput('ior',S.Float).Set(1.44)
    if mat in ('wet_breast','coconut_coat'):
        coat = mat=='coconut_coat'
        shader.CreateInput('clearcoat',S.Float).Set(1. if coat else .44)
        shader.CreateInput('clearcoatRoughness',S.Float).Set(.082 if coat else .181)
        shader.CreateInput('ior',S.Float).Set(1.39 if coat else 1.43)
    if mat=='glass':
        shader.CreateInput('opacity',S.Float).Set(.08)
        shader.CreateInput('ior',S.Float).Set(1.47)
    M.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface',S.Token))
    return M
 def stage_mesh(self,s,label,mat):
    m=G.Mesh.Define(self.stage,'/World/Curry/Surface_'+label)
    m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
    m.SetNormalsInterpolation('vertex')
    col=m.CreateDisplayColorPrimvar('vertex')
    if mat not in self.materials:self.materials[mat]=self.shader(mat,s.mats[mat])
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.materials[mat])
    self.obj[label]=(m.GetPointsAttr(),m.GetExtentAttr(),m.GetFaceVertexCountsAttr(),
                     m.GetFaceVertexIndicesAttr(),m.GetNormalsAttr(),col,m.GetVisibilityAttr())
 def publish(self,s):
    visible={k for k,m,data in s.surfaces}
    if len(visible)!=len(s.surfaces):raise ValueError('duplicate surface')
    for label,mat,data in s.surfaces:
        if label not in self.obj:self.stage_mesh(s,label,mat)
    with Sdf.ChangeBlock():
        for label in self.visible-visible:
            self.obj[label][-1].Set('invisible')
            self.touched.pop(label,None)
        for label,mat,(p,idx,c,t,ids) in s.surfaces:
            points,ext,counts,indices,normals,col,vis=self.obj[label]
            if label not in self.visible:vis.Set('inherited')
            op,oi,oc=self.touched.get(label,(None,None,None))
            if p is op and idx is oi and c is oc:continue
            topology=not self.map.same(idx,oi)
            if topology:
                counts.Set(Vt.IntArray(len(idx),3))
                indices.Set(Vt.IntArray.FromNumpy(idx.ravel()))
            if p is not op and (topology or not self.map.same(p,op)):
                points.Set(array(p))
                box=np.empty((2,3),'f')
                self.map.lib.bounds(len(p),p.ctypes.data,box.ctypes.data)
                ext.Set(array(box))
                n=self.cache.meat.normals.get(label)
                normals.Set(array(self.map.normals(p,idx) if n is None else n))
            if c is not oc and (topology or not self.map.same(c,oc)):col.Set(array(c))
            self.touched[label]=p,idx,c
    self.visible=visible
