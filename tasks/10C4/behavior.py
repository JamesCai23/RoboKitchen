"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='10C4'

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
import shutil,ctypes as C,json
from pxr import UsdGeom as G, PhysxSchema,Gf,Sdf,UsdLux,PhysicsSchemaTools

def instruments(path):
    # Read-only contact and thermal reductions on the private copy.
    def inject(f,old,new):
        p=path/f
        s=p.read_text()
        if s.count(old)!=1:raise ValueError(old)
        p.write_text(s.replace(old,new))
    inject('workers.hpp','using Lanes=Team<4>;','using Lanes=Team<1>;')
    inject('rods.cpp','#include "near_vector.hpp"','#include "near_vector.hpp"\nextern "C" {double read_Ns[384];}')
    inject('rods.cpp','out[2]+=force.normal;', 'out[2]+=force.normal; read_Ns[&force-&cache.forces[0]]+=force.normal;')
    inject('recipe.py','dt=secs/count','dt=secs/count\n        self.dt=dt\n        self.dt_simmer=self.dt_fry=0\n        self.pot_in=0.')
    inject('recipe.py','potWatts=min(330.,potWatts)','potWatts=min(330.,potWatts)\n            self.pot_in+=dt*potWatts')
    for key in ('simmer','fry'):
        inject('recipe.py','self.'+key+'+=dt','self.'+key+'+=dt;self.dt_'+key+'+=1')
def measurement(s,imp,PLATES):
    p=s.p
    served=[]
    for k,plate in enumerate(PLATES):
        a=np.flatnonzero(p.loc==k+1)
        b=np.flatnonzero(s.plate_id==k)
        dx=p.x[a]-plate
        r=np.linalg.norm(dx[:,:,:2],axis=2).max(initial=0)
        dv=s.pork[b]-plate
        served.append(dict(rods=a,meat=b,r=r,bottom=dx[:,:,2].min(initial=np.inf) if len(a) else None,
            top=dx[:,:,2].max() if len(a) else None,meat_r=np.linalg.norm(dv[:,:2],axis=1).max(initial=0),
            meat_z=dv[:,2].min() if len(b) else None,impulse=imp[a].sum(),seated=s.meat_supported[k]))
    rec={n:getattr(s,n) for n in 'tick clock cuts broken beat damage solid salt melt water wT cT panT pan burn cover simmer fry hit gar_pan gar poured added drop uptake curd coat garnish pep toolF panF hold loss render fat cooked'.split()}
    if s.tick:rec.update(dt=s.dt,samples=[s.dt_simmer,s.dt_fry],pot_J=s.pot_in)
    return plain(dict(**rec,h=p.h,loc=p.loc,plates=served,clamp=(p.band>0).sum(),grip=p.load,jaw=p.jaw_impulse,links=np.flatnonzero(p.fork.contacts[:,0]),
        torque=p.fork.stats[6],v_node=np.linalg.norm(p.v,axis=2).max(),v_rod=np.linalg.norm(p.v.mean(1),axis=1).max(),
        v_pork=np.linalg.norm(s.pv,axis=1).max(),film_min=s.coating.min(),film_max=s.coating.max()))

def projector(m):
    energy=tong=0.
    egg=None
    cloves_at_transfer=None
    lots=m['reset_lots']
    qty={k:row['issued'] for k,row in lots.items()}
    def g(name):return lots[name]['total_g']
    rod=lots['spaghetti']['body_masses_g']
    edible=g('egg')-7*len(lots['egg']['body_masses_g'])

    for tick in range(10**10):
        x=yield
        if tick!=x['tick'] or len(x['loc'])!=len(rod):raise ValueError('rod clock or inventory')
        if tick:
            energy+=x['pot_J']
            for k,n in enumerate(('simmer','fry')):
                if abs(x[n]-last[n]-x['samples'][k]*x['dt'])>1e-6:
                    raise ValueError('unmapped substeps')
        else:
            if x['clock'] or x['water']!=qty['pasta_water'] or x['loc']!=[-2]*384 or any(x['broken']):
                raise ValueError('noodle reset')
        last=x
        # Current input until the first actual egg deposition. A measured
        # returned dose occurs later, never before this sample.
        if egg is None and x['poured']>0:egg=x['burn'][0]
        if x['added']>0 and egg is None:raise ValueError('no heat at egg impact')
        # Discard before adding pasta. Strands.step assigns loc 0 on
        # actual deposition in the skillet. A later displacement of
        # the skillet can separate the cloves without removing them.
        cloves=sum(math.dist(q,x['pan'])<.14 for q in x['gar'])
        if cloves_at_transfer is None and 0 in x['loc']:
            cloves_at_transfer=cloves
        if -1 in x['loc'] and x['h']>.81 and min(x['jaw'][3:5])>0:
            tong=max(tong,math.hypot(*x['jaw'][5:])/.05)
        ids=[]
        for n,p in enumerate(x['plates']):
            if (len(p['rods'])==96 and len(p['meat'])==p['seated']==20 and
                    p['r']<.124 and p['bottom']>=-.001 and p['top']<.135 and
                    p['meat_r']<.125 and p['meat_z']>0):
                if any(x['loc'][j]!=n+1 for j in p['rods']):raise ValueError('plate assignment')
                ids.append(str(n)+'/'+','.join(map(str,p['rods']))+'/'+','.join(map(str,p['meat'])))
        if len(ids)==4:
            for key,size in [('rods',384),('meat',80)]:
                if sorted(j for p in x['plates'] for j in p[key])!=list(range(size)):
                    raise ValueError('duplicate on dish')
        graded=[g(k)-solid for k,solid in zip(('pecorino','parmesan'),x['solid'])]
        chopped=g('pancetta')*int(min(x['cuts'])>.083)
        grams=g('pancetta')/len(x['cooked'])
        rendered=0.
        crisp=0.
        for r,fat,loss,c in zip(x['render'],x['fat'],x['loss'],x['cooked']):
            rendered+=grams*r*fat
            if c>.54:crisp+=grams*(1-r*fat)-.25*loss
        wet=g('spaghetti')+x['uptake']
        # decant.MIX_M3 and Recipe.skillet use a 250 g mixed dose
        # excluding the reserved 16 g sprinkle.
        film=x['coat']*(250*x['poured']+x['added']+x['drop']+rendered+g('unsalted_butter')*x['melt'])
        if x['film_max']==0 and film>0:raise ValueError('absent wet film')
        used=dict(pancetta=g('pancetta')*int(any(x['cuts'])),pecorino=graded[0],parmesan=graded[1],
            egg=sum(v>0 for v in x['broken']),garlic_clove=sum(v>0 for v in x['damage']),
            spaghetti=math.fsum(v for v,l in zip(rod,x['loc']) if l!=-2),
            pasta_water=qty['pasta_water']*int(energy>0),sea_salt=x['salt']/g('sea_salt')*qty['sea_salt'],
            black_pepper=sum(x['pep']),unsalted_butter=x['melt']*g('unsalted_butter'))
        ledger={}
        for k,u in used.items():
            if not 0<=u<=qty[k]+1e-7:raise ValueError('imbalance '+k)
            u=min(qty[k],u)
            ledger[k.replace('_',' ')]=dict(issued=qty[k],used=u,unit=lots[k]['unit'],remaining=qty[k]-u)
        values=dict(cooked_spaghetti_g=wet*int(x['h']>.81),fried_pancetta_g=crisp,
            mixed_sauce_ml=m['mix_m3']*1e6*x['poured'],boil_energy_J=energy,
            chopped_pancetta_g=chopped,grated_cheese_g=sum(graded),
            beaten_eggs=sum(b>=1 and x['beat']>0 for b in x['broken']),
            bruised_cloves=used['garlic_clove'],covered_spaghetti_s=x['simmer'],
            al_dente_g=wet*int(.81<x['h']<1.),pancetta_fry_s=x['fry'],crisp_pancetta_g=crisp,
            garlic_left=cloves if cloves_at_transfer is None else cloves_at_transfer,tongs_load_N=tong,
            heat_at_egg_addition_W=x['burn'][0] if egg is None else egg,
            pasta_water_returned_g=x['added'],scrambled_egg_g=edible*x['poured']*x['curd'],
            fork_torque_Nm=abs(x['torque'])*bool(x['links']),pasta_coating_g=film,
            cheese_on_top_g=min(x['garnish']),pepper_on_top_g=min(x['pep'][1:]),servings=len(ids))
        # Per-body translational speed. Each rod has equal-mass nodes.
        # Keep the peak internal node velocity as a separate diagnostic.
        support=min(p['impulse'] for p in x['plates'])/.05
        if len(ids)==4 and (x['links'] or x['clamp'] or any(x['hold'])):ids=[]
        row=dict(tick=tick,source='native:'+str(tick+1),lots=ledger,served_ids=ids,values=values,
            assist_N=max(math.hypot(*x['toolF']),math.hypot(*x['panF']),abs(x['grip'][0])),
            min_support_N=support,max_speed_m_s=max(x['v_rod'],x['v_pork']),peak_node_m_s=x['v_node'])

        yield row
class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host
        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        # GCC 13 no longer provides std::length_error indirectly via vector.
        cpp=tmp/'vessel.cpp'
        cpp.write_text('#include <stdexcept>\n'+cpp.read_text())
        instruments(tmp)
        sys.modules[self.pkg].__path__=[str(tmp)]
        self.lib=self.module('recipe')
        self.s=s=self.lib.raw_reset('robot',1)
        self.imp=np.ctypeslib.as_array((C.c_double*384).in_dll(C.CDLL(str(tmp/'rods_Linux.so')),'read_Ns'))
        self.sound=self.subset('capture',{'Mic'},vars(self.lib)).Mic()
        self.proj=projector(dict(reset_lots=json.loads((self.folder.parent/'amounts.json').read_text())['lots'],mix_m3=self.module('decant').MIX_M3))
        stage=h.stage
        for k in ['CrescentPan','Rondeau']:
            stage.GetPrimAtPath('/World/'+k).SetActive(False)
        ps=P.Scene.Define(stage,'/World/Physics')
        ps.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
        ps.CreateGravityMagnitudeAttr(9.81)
        xp=PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
        xp.CreateEnableGPUDynamicsAttr(False)
        xp.CreateBroadphaseTypeAttr('MBP')
        xp.CreateSolverTypeAttr('TGS')
        self.drives=[]
        for i in range(2):
            d=P.DriveAPI.Apply(stage.GetPrimAtPath('/World/BurnerCtrl%d/joint'%i),'angular')
            # No fixture servo to hold the burner at a scripted angle.
            # Keep selected joint, mass, stops, passive damping and torque cap.
            d.CreateStiffnessAttr(0.)
            d.CreateDampingAttr(.46)
            d.CreateTargetVelocityAttr(0.)
            d.CreateMaxForceAttr(3.5)
            self.drives.append(d)
        pan='/World/CarbonSteel'
        self.rigid=G.Xform.Define(stage,pan)
        start=(s.pan-[0.,0.,.004]).tolist() if s.tick else [1.251,.241,.967]
        self.rigid.AddTranslateOp().Set(Gf.Vec3d(*start))
        self.rigid.AddOrientOp().Set(Gf.Quatf(1.))
        prim=self.rigid.GetPrim()
        P.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
        P.MassAPI.Apply(prim).CreateMassAttr(1.12)
        guide=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        # Three angular guides, translation remains physical.
        (prim.GetAttribute('physxRigidBody:lockedRotAxis') or prim.CreateAttribute('physxRigidBody:lockedRotAxis',Sdf.ValueTypeNames.Int)).Set(7)
        collider=G.Cylinder.Define(stage,pan+'/Base')
        collider.CreateRadiusAttr(.116)
        collider.CreateHeightAttr(.008)
        collider.CreateAxisAttr('Z')
        collider.GetVisibilityAttr().Set('invisible')
        P.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
        PhysxSchema.PhysxCollisionAPI.Apply(collider.GetPrim()).CreateContactOffsetAttr(.0015)
        self.key=PhysicsSchemaTools.sdfPathToInt(pan)
        # Fixed task light below the upper cabinet. Reflection moves with
        # the wet strand normals, with no camera-space highlight.
        led=UsdLux.RectLight.Define(stage,'/World/CarbonaraStrip')
        led.CreateWidthAttr(.58)
        led.CreateHeightAttr(.072)
        led.CreateIntensityAttr(1450.)
        led.CreateColorAttr(Gf.Vec3f(1.,.958,.89))
        led.AddTranslateOp().Set(Gf.Vec3d(.545,.475,1.393))
        led.AddRotateXOp().Set(-25.)

        self.paint=self.module('surface').Surface(stage)
        self.install_knife()
        self.sync_display()
    def install_knife(self):
        stage=self.host.stage
        s=self.s
        # One always-present physical implement on the chopping insert.
        # Shape dimensions are identical to noodle112 task/surface.py::tool.
        # Upright planar guide leaves translation and yaw free. There are
        # no target drives, trajectory, acquisition command or tool fixture.
        self.tangent=None
        self.mass=.156
        self.blade_at=self.lib.MEAT+[0.,0.,.0107]
        self.yaw=math.pi
        self.work_J=np.zeros(16)
        self.last_knife=[]
        self.sliding_knife=np.zeros(3)
        def body_shape(path,centre,extents):
            sh=G.Cube.Define(stage,path)
            sh.CreateSizeAttr(1.)
            sh.AddTranslateOp().Set(Gf.Vec3d(*centre))
            sh.AddScaleOp().Set(Gf.Vec3f(*extents))
            sh.GetVisibilityAttr().Set('invisible')
            P.CollisionAPI.Apply(sh.GetPrim())
            pc=PhysxSchema.PhysxCollisionAPI.Apply(sh.GetPrim())
            pc.CreateContactOffsetAttr(.0003)
            pc.CreateRestOffsetAttr(0.)
        self.blade_path='/World/PancettaKnife'
        actor=G.Xform.Define(stage,self.blade_path)
        actor.AddTranslateOp().Set(Gf.Vec3d(*self.blade_at))
        actor.AddOrientOp().Set(Gf.Quatf(0.,0.,0.,1.))
        prim=actor.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        mass=P.MassAPI.Apply(prim)
        mass.CreateMassAttr(self.mass)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.,.048,.027))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.00103,.000039,.00101))
        rb=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rb.CreateLockedRotAxisAttr(3)
        rb.CreateAngularDampingAttr(4.)
        rb.CreateLinearDampingAttr(.32)
        rb.CreateSleepThresholdAttr(0.)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        body_shape(self.blade_path+'/Spine',(0.,0.,.021),(.002,.153,.042))
        body_shape(self.blade_path+'/Edge',(0.,0.,0.),(.00045,.152,.0009))
        body_shape(self.blade_path+'/Grip',(0.,.131,.041),(.021,.119,.019))
        body_shape('/World/ChoppingDeck656',self.lib.TRAY-[0,0,.004],(.404,.230,.008))
        # Use the original fracture law on the seam selected by the physical
        # pose only. The rest of Recipe.mechanics still executes once/tick.
        import textwrap,inspect
        src=inspect.getsource(self.lib.Recipe.mechanics)
        part=src[src.index('            k=self.sub'):src.index("        if a=='crack':")]
        local=dict(vars(self.lib))
        exec("def blade_step(self):\n"+textwrap.indent(textwrap.dedent(part),'    '),local)
        self.knife_law=local['blade_step']
        # Only the geometry publisher gets an implement name. No discrete
        # action, effector, grip or command is injected into the task.
        tool=self.paint.tool
        def draw_tool(state):
            tool(types.SimpleNamespace(server=state.server,tool=self.blade_at,
                theta=self.yaw,effector='knife'))
        self.paint.tool=draw_tool

    def knife_state(self):
        tr=self.knife.get_transforms()[0].astype(float)
        self.blade_at=tr[:3]
        self.yaw=2*math.atan2(tr[5],tr[6])
        vel=self.knife.get_velocities()[0].astype(float)
        self.sliding_knife=vel[:3];self.turn_rate=float(vel[5])
        self.s.tool=self.blade_at.copy()
        self.s.vel=self.sliding_knife.copy()

    def seam(self):
        # A complete cut has to cross both sides of the actual slab.
        p=self.blade_at-self.lib.MEAT
        direction=np.array([-math.sin(self.yaw),math.cos(self.yaw)])
        across=int(np.argmax(abs(direction)))
        axis=1-across
        half=(.055,.044)
        if not self.s.insert.on.all():return None
        u=(np.array([-1.,1.])*half[across]-p[across])/direction[across]
        if abs(u).max()>.076:return None
        idx=round(p[axis]/.011)
        limit=4-axis
        if abs(idx)>limit:return None
        if np.max(abs(p[axis]+direction[axis]*u-.011*idx))>=.006:return None
        return idx+(4 if axis==0 else 12)

    def knife_impulse(self):
        return sum(float(x[0]) for pair,x in self.host.hits.items()
                   if 'PancettaKnife' in pair and any(k.startswith(('robot_fl_','robot_fr_')) for k in pair))

    def before_knife(self):
        p=self.blade_at;v=self.sliding_knife
        old=self.knife_impulse()
        k=self.seam()
        # Equal-and-opposite normal on the blade from the fixed supported
        # tissue. Its vertical law is the same 2150 N/m as Recipe.mechanics.
        d=p-self.lib.MEAT
        er=np.array([-math.sin(self.yaw),math.cos(self.yaw)])
        # Slab intersection of the finite edge, including partial overlap.
        lo,hi=-.076,.076
        for x,u,r in zip(d,er,(.055,.044)):
            if abs(u)<1e-8:
                if abs(x)>r:hi=lo
            else:
                a,b=sorted(((-r-x)/u,(r-x)/u))
                lo=max(lo,a);hi=min(hi,b)
        N=0.
        if hi>lo and self.s.insert.on.all() and .0107>d[2]>-.003:
            N=min(27.,max(0.,.0107-d[2])*2150)
            if k is not None and self.s.cuts[k]>.083:N=0.
        force=np.array([0.,0.,N])
        if N:
            # Elastic shear at the blade/food interface, with sliding after
            # Coulomb yield. Reference is *current* contact, never a seam.
            # Release discards tangential history. Include twisting over
            # the loaded chord with a bounded moment, independent of score.
            if self.tangent is None:self.tangent=np.r_[p[:2],self.yaw]
            error=self.tangent-np.r_[p[:2],self.yaw]
            error[2]=math.atan2(math.sin(error[2]),math.cos(error[2]))
            shear=2150.*error[:2]
            shear*=min(1.,.45*N/max(1e-9,np.linalg.norm(shear)))
            self.tangent[:2]=p[:2]+shear/2150.
            force[:2]=shear-14.*v[:2]
            force[:2]*=min(1.,.45*N/max(1e-9,np.linalg.norm(force[:2])))
            force[2]+=max(-N,-9.*v[2])
            moment=.45*N*(hi-lo)/4.
            stiffness=2150.*(hi-lo)**2/12.
            spring=np.clip(stiffness*error[2],-moment,moment)
            self.tangent[2]=self.yaw+spring/stiffness
            torque=np.array([0.,0.,np.clip(spring-.045*self.turn_rate,-moment,moment)])
            self.knife.apply_forces_and_torques_at_position(force[None].astype('f'),
                torque[None].astype('f'),(p+[-.048*math.sin(self.yaw),.048*math.cos(self.yaw),.027])[None].astype('f'),np.array([0],dtype=np.int32),True)
        else:self.tangent=None
        return k,p.copy(),old,float(N)

    def after_knife(self,prior):
        k,p,prior_J,N=prior
        self.knife_state()
        J=self.knife_impulse()-prior_J
        s=self.s
        work=0.
        if (k is not None and k==self.seam() and J>0. and N>0. and
                self.blade_at[2]<p[2] and s.cuts[k]<=.083):
            # Bind only measured quantities. No recipe controller is invoked.
            state=types.SimpleNamespace(tool=self.blade_at,prevtool=p,sub=k,
                pork=s.pork,cuts=s.cuts,contact=0.)
            start=s.cuts[k]
            self.knife_law(state)
            work=s.cuts[k]-start
            s.contact=max(s.contact,state.contact)
            self.work_J[k]+=work
        self.last_knife.append((k,self.blade_at.copy(),self.yaw,J,N,work))

    def start(self):
        import omni.physics.tensors as tensors
        self.view=tensors.create_simulation_view('numpy',self.host.sid)
        self.knife=self.view.create_rigid_body_view(self.blade_path)
        self.knife_state()
        self.all=self.view.create_rigid_body_view('/World/*')
        self.all.get_transforms()
        self.all.get_velocities()
        self.ids=[list(self.all.prim_paths).index('/World/'+k) for k in ('CarbonSteel','BurnerCtrl0','BurnerCtrl1')]
        self.read(self.s)
        self.snapshot()
    def read(self,s):
        unit=self.lib.unit
        x=self.all.get_transforms()
        v=self.all.get_velocities()
        p,a,b=x[self.ids].astype(float)
        s.pan=p[:3]+[0,0,.004]
        s.panv=v[self.ids[0],:3].astype(float)
        self.angle=np.array([math.degrees(2*math.atan2(q[5],q[6])) for q in (a,b)])
        s.knob=np.array([unit(abs(q)/85.) for q in self.angle])
        s.knob[s.knob<.002]=0.
        if not np.isfinite(s.pan).all() or s.pan[2]<.89:raise RuntimeError('skillet support lost '+str(s.pan))

    def advance(self):
        s=self.s
        if s.action!='reset' or s.effector or s.toolF.any() or s.panF.any() or s.hold.any():raise ValueError('unexpected fixture')
        s.applied_g=sum(s.skillet().values())
        s.applied_J=s.panImpulse
        before=s.knob.copy()
        self.last_knife=[]
        s.contact=0.
        for j in range(12):
            prior=self.before_knife()
            self.host.sim.simulate(1/240,self.tick*.05+j/240)
            self.host.sim.fetch_results()
            self.after_knife(prior)
        self.read(s)
        s.dial_delta=s.knob-before
        self.imp.fill(0.)
        s.speed=np.linalg.norm(s.vel)
        s.advance_material()
        self.pcm=self.sound.generate(s,self.ears().mean(0))
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.s.tick and abs(self.s.clock-self.tick/20)<1.e-7
        self.snapshot()
    def snapshot(self):
        s=self.s
        next(self.proj)
        out=self.proj.send(measurement(s,self.imp,self.lib.PLATES))
        out.update(contacts=self.contacts(),pan_m=s.pan,pan_C=s.panT,water_C=s.wT,dials=s.knob,signed_deg=self.angle,burners_W=s.burn,power_W=sum(s.burn))
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        out.update(knife_m=self.blade_at,knife_v=self.sliding_knife,knife_yaw=self.yaw,knife_substeps=self.last_knife,meat_work_J=s.cuts,fractures=int((s.cuts>.083).sum()),pork_m=s.pork)
        self.packet=plain(out)
    def target_pose(self):return self.host.read('BurnerCtrl0')[0]
    def sync_display(self):
        if self.display!=self.tick:self.paint.draw(self.s);self.display=self.tick
    def surface(self):
        return {'/World':293.15,**{p:v+273.15 for p,v in self.paint.fields.items()}}
    def close(self):self.view.invalidate()
