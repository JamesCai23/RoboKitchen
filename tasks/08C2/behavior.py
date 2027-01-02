"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='08C2'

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
def prepare(lib):
    globals().update({k:getattr(lib,k) for k in ('norm','TIN','RACK')})
    Bench=lib.Bench
    class Instrument(Bench):
        fold_j=0.
        sieve_g=0.
        def mechanics(self,*args):
            self.cuts=0.
            return super().mechanics(*args)
        def engage(self,c,*args):
            prev=self.noise[5]
            f=super().engage(c,*args)
            if self.slab.started:self.cuts+=self.noise[5]-prev
            self.wet=(c is self.b['spatula'] and f>0 and self.b['mix'].grams>0 and self.b['mix'].lot.get('white_chocolate_chips',0)>0)
            return f
        def emit(self,c,*args):
            before=c.lot.get('plain_flour',0.)
            super().emit(c,*args)
            if c is self.b['sieve']:self.sieve_g+=before-c.lot['plain_flour']
        def thermal(self,h):
            assert h==.05
            s=self.slab; f=self.b['fruit']; b=self.b['butter']; tin=self.b['tin']
            prev=self.fq
            super().thermal(h)
            self.integrals[0]+=int(self.fq-prev>310*h and f.lot.get('rhubarb',0)>0)
            self.integrals[1]+=int(self.melt>.95 and self.joints[1]<.5 and b.grams>2 and not b.lot.get('egg',0))
            self.integrals[2]+=int(s.started and norm(tin.p-RACK)<.01 and self.air>90 and self.joints[3]<12)
            self.integrals[3]+=int(s.started and norm(tin.p-TIN)<.01 and norm(self.paper.p-tin.p)<.01 and not tin.held and self.carry=='paper' and s.T[1].mean()>self.paper.T and s.set[1].min()>.87)
            self.integrals[4]+=int(s.started and norm(tin.p-TIN)<.01 and norm(self.paper.p-tin.p)<.01 and not tin.held and self.carry=='paper' and s.T[1].mean()>21 and s.set[1].min()>.87)
            self.integrals[5]+=int(f.T>=95 and self.fq-prev>310*h)
            self.integrals[6]+=int(self.bake_s>self.oldrack)
            self.oldrack=self.bake_s
            if f.lot.get('rhubarb',0)>0:self.peak_f=max(self.peak_f,f.core)
            if s.started:self.maxset=max(self.maxset,float(s.set[1].min()))
        def instrument(self):
            self.origin={}
            self.integrals=[0]*7
            self.oldrack=self.peak_f=self.maxset=0.
            self.cuts=self.cut_j=self.wetpath=0.
            self.wet=False
            spatula=self.b['spatula']
            original=spatula.step
            def observe(*args):
                pos=spatula.p.copy()
                f,tau=original(*args)
                if self.wet:self.fold_j+=max(0.,float(f@(spatula.p-pos)))
                return f,tau
            spatula.step=observe
            for name,o in self.b.items():
                for k in o.lot:self.origin.setdefault(k,[]).append(name)
        def sample(self):
            s=self.slab;f=self.b['fruit']; b=self.b['butter']
            self.cut_j+=self.cuts
            if self.spoon_tick:self.wetpath+=self.spoon_tick['mass_path_g_mm']
            residual=self.balance()
            q=dict(tick=self.t,time=self.material_s,counts=self.integrals,
                 remaining={k:sum(self.b[n].lot[k] for n in names) for k,names in self.origin.items()},
                 err=max(map(abs,residual.values())),flight=len(self.drops),spill=self.spill,
                 fruit=[f.lot.get('rhubarb',0.),f.grams,f.core,self.peak_f,self.soft,self.fev],
                 butter=[b.lot.get('salted_butter',0.),self.melt,b.core,self.bcool],
                 flour=[self.sieve_g,self.b['mix'].lot.get('plain_flour',0.)],
                 mix=[self.b['mix'].grams,self.mixed,self.fold,self.fold_j,self.chip_used],
                 swirl=[s.fruit[:,2].sum(),self.wetpath,self.strokes,s.cust[:,2].sum()],
                 middle=[s.T[1].mean(),s.set[1].min(),self.maxset,s.ev,s.base.sum(),s.cut.min()],
                 crumb_g=(s.volume-(s.water0-s.water).sum(0))[s.set[1]>.87].sum() if s.started else s.base[s.set[1]>.87].sum(),
                 microwave=self.mq,icing=s.white[:,2].sum(),cut_j=self.cut_j,
                 pieces=[[o.name,o.grams,o.support,norm(o.v)] for o in self.pieces],
                 pad=self.pinch.normal,contact=self.pinch.contact,effort=self.force if self.t else None,
                 paper_support=self.paper.support)
            return plain(q)
    return Instrument
def projector(meta):
    def ledger(r):
        out={}
        for k,v in meta['calibration'].items():
            g=v['g']
            x=r['remaining'][k]
            if abs(x-g)>1e-6 and not r['tick'] or x< -1e-6 or x>g+1e-6:
                raise ValueError('source mass '+k)
            q=v['quantity']
            left=q*max(0.,min(1.,x/g))
            out[k.replace('_',' ')]=dict(issued=q,unit=v['unit'],remaining=left,used=q-left)
        return out
    # Count the written medium-heat cook, including the climb to simmer.
    # Retain the separate >95 C integral as a diagnostic. Rack exposure
    # requires measured heat and a closed door, not the oven command.
    clocks=dict(fruit_simmer_s=0,butter_cool_s=1,bake_s=2,tin_cool_s=3)
    def project(q):
        i=q['tick']
        g,compote,core,peak,soft,ev=q['fruit']
        fat,melt,_,_=q['butter']
        jam,path,skewer,custard=q['swirl']
        mixed,homogeneous,fold,work,chips=q['mix']
        pieces=q['pieces']
        counts=q['counts']
        v={n:counts[j]/20 for n,j in clocks.items()}
        v.update(cooked_rhubarb_g=g*soft,baked_squares=len(pieces),mixed_batter_g=mixed*homogeneous,
                 compote_g=compote if soft>.93 and ev>0 else 0.,
                 compote_cooling_K=max(0.,peak-core),melted_butter_g=fat*melt,
                 sifted_flour_g=min(q['flour']),fold_work_J=work,
                 chips_in_batter_g=chips,compote_swirl_mm=path/jam if jam>0 else path,
                 custard_on_batter_g=custard,set_crumb_g=q['crumb_g'],
                 microwave_energy_J=q['microwave'],drizzle_on_crumb_g=q['icing'],
                 cut_work_J=q['cut_j'],squares=len(pieces))
        x=dict(tick=i,source=f'native:{i+1}',values=v,served_ids=[p[0] for p in pieces])
        x['lots']=ledger(q)
        if pieces:
            if q['middle'][5]<.999 or min(p[1] for p in pieces)<=0:raise ValueError('unsevered crumb')
            x.update(assist_N=max(*q['pad'],float(np.linalg.norm(q['contact'])),float(np.linalg.norm(q['effort']))),
                     min_support_N=min(p[2] for p in pieces),max_speed_m_s=max(p[3] for p in pieces))
        return x

    return project
class Adapter(Station):
    steps_per_tick=12
    verify=False
    def install(self):
        h=self.host
        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp/'task',ignore=shutil.ignore_patterns('*.so','__pycache__'))
        shutil.copy2(self.folder.parent/'amounts.json',tmp/'amounts.json')
        sys.modules[self.pkg].__path__=[str(tmp/'task')]
        self.module('build').compile_native()
        self.b=b=prepare(self.module('physics'))(self)
        b.instrument()
        self.proj=projector(dict(calibration=json.loads((tmp/'amounts.json').read_text())['lots']))
        self.native=m=self.module('native')
        self.sound=m.Sound()
        self.meshes,self.drives,_,_,_=m.define(h.stage,b)
        self.whisk=b.b['whisk']
        self.make_whisk()
        for name in m.NAMES[:3]:
            # Disable only the reference controller's angular-position servo.
            joint=h.stage.GetPrimAtPath('/World/'+name+'/actuator')
            P.DriveAPI.Get(joint,'angular').GetStiffnessAttr().Set(0.)
        self.geom={}
        self.sync_display()
    def make_whisk(self):
        from pxr import UsdGeom as G,Gf,PhysxSchema as X,PhysicsSchemaTools as PS,Vt
        from scipy.spatial import ConvexHull
        st=self.host.stage
        # Exact original head wire centreline samples, preserving the whisk's
        # native upright stirring degree of freedom. Physical contacts can lift
        # or translate the whisk. They cannot teleport it or author a grasp.
        root='/World/BalloonWhisk'
        body=G.Xform.Define(st,root)
        body.AddTranslateOp().Set(Gf.Vec3d(*map(float,self.whisk.p)))
        prim=body.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        P.MassAPI.Apply(prim).CreateMassAttr(float(self.whisk.mass))
        X.PhysxRigidBodyAPI.Apply(prim).CreateLockedRotAxisAttr(7)
        X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.actor=PS.sdfPathToInt(root)
        def solid(o):
            o.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(o.GetPrim())
            X.PhysxCollisionAPI.Apply(o.GetPrim()).CreateContactOffsetAttr(.0004)
        shaft=G.Cylinder.Define(st,root+'/Grip')
        shaft.CreateRadiusAttr(.009);shaft.CreateHeightAttr(.134)
        shaft.AddTranslateOp().Set(Gf.Vec3d(0,0,.153));solid(shaft)
        t=np.linspace(0,2*math.pi,25)
        points=np.concatenate([np.stack((.021*np.sin(t)*math.cos(a),.021*np.sin(t)*math.sin(a),.043*(1+np.cos(t))+.001),axis=1) for a in np.arange(8)*math.pi/4])
        v=ConvexHull(points)
        c=G.Mesh.Define(st,root+'/Wires')
        c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points,'f')))
        c.CreateFaceVertexCountsAttr([3]*len(v.simplices))
        c.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(v.simplices.ravel(),'i')))
        solid(c);P.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr('convexHull')
        # Vessel contact walls in the same world coordinates as the solver.
        for name in ('fruit','butter','eggs','mix','dye','water','sugar','sticks','cubes','brown','caster'):
            o=self.b.b[name]
            p='/World/BatterWall_'+name
            for i in range(24):
                a=math.pi*i/12
                w=G.Cube.Define(st,p+'/Wall%02d'%i)
                w.CreateSizeAttr(1.)
                w.AddTranslateOp().Set(Gf.Vec3d(*map(float,o.p+[o.r*math.cos(a),o.r*math.sin(a),o.h*.5])))
                w.AddRotateZOp().Set(math.degrees(a))
                w.AddScaleOp().Set(Gf.Vec3f(.002,2*o.r*math.tan(math.pi/24),float(o.h)))
                solid(w)
            f=G.Cylinder.Define(st,p+'/Bed')
            f.CreateRadiusAttr(float(o.r));f.CreateHeightAttr(.002)
            f.AddTranslateOp().Set(Gf.Vec3d(*map(float,o.p-[0,0,.001])))
            solid(f)
        self.resist=0.
        self.contact_name=None
        self.whisk_path=0.
        self.active_steps=0
        self.whisk_speed=0.
    def start(self):
        import omni.physics.tensors as tensors
        self.view=tensors.create_simulation_view('numpy',self.host.sid)
        self.all=self.view.create_rigid_body_view('/World/*')
        self.tip=self.view.create_rigid_body_view('/World/BalloonWhisk')
        if self.tip.count!=1:raise RuntimeError('no physical whisk')
        self.whisk.step=self.measured_step
        self.native_engage=self.b.engage
        self.b.engage=self.measured_engage
        self.pos=self.all.get_transforms()[:,:3].copy()
        self.all.get_velocities()
        paths=list(self.all.prim_paths)
        self.indices=np.array([paths.index('/World/'+name) for name in self.native.NAMES],dtype='i')
        self.cells=np.array([paths.index('/World/LoadCell'+str(i)) for i in range(4)],dtype='i')
        self.forces=self.pos*0.
        self.zeros=self.forces.copy()
        self.read()
        self.snapshot()
    def read(self):
        pose=self.all.get_transforms()
        self.spring=pose[self.cells,2].copy()
        Q=pose[self.indices,3:7]
        angle=np.abs(np.arctan2(Q[np.arange(4),[1,1,1,0]],np.abs(Q[:,3]))*114.591559)
        if not np.isfinite(angle).all():raise ValueError('invalid oven')
        self.b.joints=angle.tolist()
    def measured_engage(self,c,what,sub):
        if c is not self.whisk:return self.native_engage(c,what,sub)
        # Only the measured head immersed in a loaded vessel is eligible.
        for dest in ('butter','fruit','mix','eggs'):
            o=self.b.b[dest]
            r=c.p-o.p
            if o.grams<=0 or np.linalg.norm(r[:2])>=o.r-.021 or not (.002<r[2]<o.depth+.002):continue
            if o.lot.get('egg',0.)>0:action='beat'
            elif dest=='mix' and o.lot.get('plain_flour',0)>0:action='mix'
            else:action='stir'
            self.contact_name=dest
            resist=self.native_engage(c,(action,dest),sub)
            if resist:self.active_steps+=1
            return resist
        self.contact_name=None
        return 0.
    def measured_step(self,goal,angle,load,zmin,resist,bias):
        import carb
        h=self.host
        t=self.whisk
        self.resist=resist
        if resist:
            h.sim.apply_force_at_pos(h.sid,self.actor,carb.Float3(0,0,resist),carb.Float3(*map(float,t.p)),'Force')
            if self.contact_name in ('fruit','butter'):
                self.forces[self.cells[int(self.contact_name=='butter')],2]-=resist
        self.all.apply_forces_and_torques_at_position(self.forces,self.zeros,self.pos,self.cells,True)
        h.sim.simulate(1/240,self.tick*.05+self.sub/240)
        h.sim.fetch_results()
        self.sub+=1
        p=self.tip.get_transforms()[0,:3].astype(float)
        self.whisk_path+=np.linalg.norm(t.p-p)
        t.p[:]=p
        t.v[:]=self.tip.get_velocities()[0,:3].astype(float)
        self.whisk_speed=max(self.whisk_speed,float(np.linalg.norm(t.v)))
        t.contact=float(resist)
        self.forces[self.cells,2]=-self.loaded
        # No commanded servo effort. The trusted contact channel separately
        # reports every actual robot impulse, including grips and release.
        return np.zeros(3),0.
    def advance(self):
        b=self.b
        if b.dials!=[0.,0.,0.,0.] or b.mtarget:raise RuntimeError('script')
        self.sub=0
        self.loaded=np.clip(b.loads(),0,75)
        self.forces[self.cells,2]=-self.loaded
        b.mechanics(self.whisk,None,0.,None,None,None,None)
        if self.sub!=12:raise ValueError('missing whisk microstep')
        self.read()
        b.thermal(.05)
        b.t+=1
        self.pcm=self.sound.render(b)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.b.t and abs(self.b.material_s-self.tick/20)<1.e-6
        self.snapshot()
    def snapshot(self):
        b=self.b
        q=b.sample()
        if q['err']>1.e-6 or q['spill']:raise ValueError('material ledger')
        out=self.proj(q)
        if not q['pieces']:
            # Before any squares exist, report the actual food carriers'
            # support and motion. No serving IDs come from these carriers.
            objects=(b.b['tin'],b.paper,b.b['board'])
            net=max([float(np.linalg.norm(q['contact'])),*q['pad']])
            if b.t:net=max(net,float(np.linalg.norm(q['effort'])))
            out.update(min_support_N=min(o.support for o in objects),
                 max_speed_m_s=max(np.linalg.norm(o.v) for o in objects),assist_N=net)
        out.update(contacts=self.contacts(),joints_deg=b.joints.copy(),angle_deg=b.joints[2],oven_C=b.air,cell_z=self.spring)
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        out.update(whisk_pose=self.whisk.p.copy(),whisk_path_m=self.whisk_path,whisk_N=self.resist,
            whisk_m_s=self.whisk_speed,active_steps=self.active_steps,immersion=self.contact_name,
            ledger_g=q['err'],egg_shear=b.egg_shear)
        self.packet=plain(out)
    def target_pose(self):return self.whisk.p.copy()
    def sync_display(self):
        if self.tick==self.display:return
        b=self.b
        for j in range(2):
            self.host.stage.GetPrimAtPath('/World/Burn'+str(j)).GetAttribute('visibility').Set('inherited' if b.joints[j]>3 else 'invisible')
        geom=self.native.build(b)
        self.native.update(self.meshes,geom,self.geom)
        self.geom=geom
        self.display=self.tick
    def surface(self):
        return {'/World':294.15,**{'/World/Blondie_'+k:273.15+float(np.mean(x[3])) for k,x in self.geom.items() if np.size(x[3])}}
    def close(self):self.view.invalidate()
