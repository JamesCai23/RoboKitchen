"""PhysX actors, material exchange, measured tool loads and live surface geometry."""
import numpy as np
from time import monotonic_ns as now
from rigids import BodyTable,Publication
from scipy.spatial.transform import Rotation
from pxr import Sdf, UsdGeom as G, UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools, Vt, Gf
import omni.physx
from robokitchen.backends.isaacsim.physics import Solver
from recipe import *
from material import Strands, Skillet, bounded
from stage import install,mesh,vec,finish
from shapes import lathe, tube
import parcels, prep, cooking, sections, sauce, flow, support, water, partition

def arr(x):
    return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(x,dtype='f'))

from skin import noodle_skin,Tissue,OpticalMesh
from skin import dynamic

class Actors:
    def __init__(self,solver,path,records):
        self.view=solver.view.create_rigid_body_view(path)
        names=list(self.view.prim_paths)
        by={r['path']:r for r in records}
        if set(names)!=set(by):raise ValueError(('native actor mismatch',names,list(by)))
        self.r=[by[n] for n in names];self.ids=np.arange(len(names),dtype='int32')
        self.mass=np.array([r['mass'] for r in self.r])
        self.force=np.zeros((len(names),3));self.torque=self.force.copy();self.work=0.
    @property
    def rot(self):
        if self._rotation is None:self._rotation=Rotation.from_quat(self.quat)
        return self._rotation
    def reweigh(self,ids):
        # Only index the cup(s) that actually discharged. The native API
        # reads rows from the complete view-sized tables at those indices.
        ids=np.asarray(ids,dtype=np.uint32)
        m=self.mass[:,None].astype('f')
        self.view.set_masses(m,ids)
        self.view.set_inertias(m*(.002*np.eye(3,dtype='f').reshape(1,9)),ids)
        observed=self.view.get_masses().reshape(-1)
        if not np.allclose(observed[ids],m[ids,0],atol=1.e-7,rtol=0):
            raise RuntimeError('cup mass update failed')
        self.observed_mass=observed.copy()
class Kitchen:
    def __init__(self,stage,refs,preroll=False):
        self.stage=stage;self.rods=Strands();self.pan=Skillet();self.t=0.;self.hits={};self.events=[];self.process=0.
        self.parts,self.tooldata=install(stage,refs)
        self.labels={};self.loss={k:0. for k in DOSES};self.stock={k:v[0] for k,v in DOSES.items()};self.air=[]
        for a in self.tooldata.values():X.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(a['path'])).CreateThresholdAttr(.00001)
        scene=P.Scene.Define(stage,'/World/physics')
        self.preroll=preroll
        if preroll:
            cpu=X.PhysxSceneAPI.Apply(scene.GetPrim())
            cpu.CreateEnableGPUDynamicsAttr(False)
            cpu.CreateBroadphaseTypeAttr('MBP')
            # No PhysX ray queries. Optical Z and ID come from native Hydra.
            # Only the redundant scene-query tree is excluded, all simulation
            # shapes, TGS constraints and contact reports stay enabled.
            cpu.CreateEnableSceneQuerySupportAttr(False)
        self.surface={}
        self.charge_cache={};self.jet_cache={};self.liquid_cache={}
        for name,(g,r,d) in DOSES.items():
            color={'water':(.40,.60,.65),'olive_oil':(.55,.42,.06),'ketchup':(.57,.045,.013),'consomme':(.5,.33,.13),'salt':(.86,.83,.77),'pepper':(.10,.07,.045)}[name]
            h=g/d*1e-6/(np.pi*(.93*r)**2)
            p=self.tooldata['Cup_'+name]['path']+'/Contents'
            if name=='water':
                self.charge=G.Mesh.Define(stage,p)
                self.charge.CreateDoubleSidedAttr(True)
                self.charge.CreateSubdivisionSchemeAttr('none')
                self.charge.CreateDisplayColorPrimvar('constant').Set([water.TINT])
                finish(stage,self.charge,'Reservoir',roughness=.082,opacity=.24,ior=1.333)
                fill=water.charge(g,Rotation.identity())
                dynamic(self.charge,fill,self.charge_cache)
                continue
            m=mesh(stage,p,lathe([(.0001,.003),(.91*r,.003),(.94*r,h+.003),(.0001,h+.003)],[color]*4,32))
            self.surface[name]=m.AddScaleOp()
        self.liquid=mesh(stage,'/World/PanLiquid',cooking.make_liquid(self))
        self.flow=G.Points.Define(stage,'/World/Pour')
        self.flow.CreateDisplayColorAttr([(0.49,.39,.18)])
        self.jet=G.Mesh.Define(stage,'/World/WaterSheet')
        self.jet.CreateDoubleSidedAttr(True)
        self.jet.CreateSubdivisionSchemeAttr('none')
        self.jet.CreateDisplayColorPrimvar('constant').Set([water.TINT])
        finish(stage,self.jet,'WaterGloss',roughness=.062,opacity=.31,ior=1.333)
        self.jet.CreateVisibilityAttr('invisible')
        points,col,normals=noodle_skin(self.rods)
        from face_order import topology
        faces=topology(12)
        self.lens=None
        from strand_batches import Scatter,GROUPS,PER,reference
        from pxr import UsdShade
        self.initial_order=self.strand_order=np.arange(360)
        self.scatter=Scatter()
        chunks=[]
        G.Xform.Define(stage,'/World/Spaghetti')
        initial_faces=reference(12)
        for j in range(GROUPS):
            sl=slice(j*PER*61*12,(j+1)*PER*61*12)
            item=mesh(stage,'/World/Spaghetti/Bundle%d'%j,(points[sl],initial_faces,col[sl]))
            item.CreateNormalsAttr(arr(normals[sl]));item.SetNormalsInterpolation('vertex')
            if not j:
                self.gloss=finish(stage,item,"Semolina",roughness=.59)
                shared=UsdShade.Material.Get(stage,'/World/Semolina')
            else:UsdShade.MaterialBindingAPI.Apply(item.GetPrim()).Bind(shared)
            chunks.append(item)
        self.noodles=chunks
        self.engine=omni.physx.get_physx_interface()
        from locality import solver_domain
        self.output=Publication()
        with solver_domain():
            if preroll:self.engine.set_thread_count(4)
            self.solver=Solver(stage)
        self.output.attach(self.solver.sid)
        self.food=Actors(self.solver,'/World/Foods/*',self.parts)
        self.tools=Actors(self.solver,'/World/Tools/*',self.tooldata.values())
        self.parts=self.food.r;self.food.mass*=.001
        self.toolname=[d['path'].split('/')[-1] for d in self.tools.r]
        self.ti={name:i for i,name in enumerate(self.toolname)}
        self.home=np.array([d['home'] for d in self.tools.r])
        self.kind=np.array([r['kind'] for r in self.parts]);self.region=np.array([r['region'] for r in self.parts]);self.rest=np.array([r['pos'] for r in self.parts])
        self.bond=np.isin(self.kind,['courgette','shimeji','garlic','beef_pork_mince'])
        self.target=self.home.copy();self.qtarget=Rotation.identity(len(self.home)).as_quat()
        self.temp=np.full(len(self.parts),21.);self.core=self.temp.copy();self.brown=np.zeros_like(self.temp)
        self.power=0.;self.rate=1.;self.solids=None;self.transport=None;self.bend=0.;self.service=None
        self.forking=False;self.snap_count=0;self.vapor=0.;self.sizzle=0.;self.lid=False
        self.subscription=self.solver.sim.subscribe_contact_report_events(self.contacts)
        self.table=BodyTable(self)
        from concurrent_plate import PlateJob
        self.rods.concurrent=PlateJob()
        self.stickv=self.tools.vel[self.ti['Sticks']].copy()
        self.food_reaction=np.zeros_like(self.food.force)
        self.collision_radius=np.where(self.kind=="courgette",.010,np.where(self.kind=="shimeji",.005,.004))
        self.inpan=np.zeros(len(self.food.r),bool)
        self.subhits={};self.winding=False;self.garnish_links={};self.garnish_load=0.
        self.lidtemp=21.;self.plates_temp=np.full(2,21.)
        prep.prepare(self);sauce.init(self);sauce.prepare_tissue(self);flow.init(self)
        self.tools.observed_mass=self.tools.view.get_masses().reshape(-1).copy()
        if not np.allclose(self.tools.observed_mass[self.cup_ids],self.tools.mass[self.cup_ids]):
            raise RuntimeError('initial loaded masses differ from PhysX')
        self.tool_speed={};self.scoop_active=False
        self.tissue=Tissue(self)
        self.strand_surface=OpticalMesh(self.rods,(points,col,normals),faces)
        self.skin_glass=support.skin_clearance(points)
        self.last_gloss=.59
        self.published_sides=12
        self.batch_attrs=[(m.GetPointsAttr(),m.GetDisplayColorPrimvar().GetAttr(),
                           m.GetNormalsAttr(),m.GetFaceVertexIndicesAttr(),m.GetFaceVertexCountsAttr())for m in self.noodles]
        self.noodle_attrs=self.batch_attrs[0]
        self.skin_attrs={}
        for i,part in enumerate(self.parts):
            if self.meat[i] or self.veg[i] or self.fungus[i]:
                m=part['mesh']
                self.skin_attrs[i]=(m.GetPointsAttr(),m.GetDisplayColorPrimvar().GetAttr())
        self.cup_key=None
        self.mesh_time=None
        self.scale_sent={}
        self.liquid_attrs=(self.liquid.GetPointsAttr(),self.liquid.GetDisplayColorPrimvar().GetAttr())
        self.flow_visible=None
        self.jet_visible=False
        self.liquid_visible=None
        self.scene_id=PhysicsSchemaTools.sdfPathToInt('/World/physics')
        from concurrent.futures import ThreadPoolExecutor
        self.surface_worker=ThreadPoolExecutor(1,thread_name_prefix='pasta_skin')
        self.aux_worker=ThreadPoolExecutor(1,thread_name_prefix='pan_surface')
        self.surface_worker.submit(lambda:None).result()
        self.aux_worker.submit(lambda:None).result()
    def contacts(self,headers,data):
        for h in headers:
            if not h.num_contact_data:continue
            names=[]
            for actor in (h.actor0,h.actor1):
                if actor not in self.labels:self.labels[actor]=str(PhysicsSchemaTools.intToSdfPath(actor)).split('/')[-1]
                names.append(self.labels[actor])
            pair=tuple(sorted(names))
            seating=(getattr(self,'rim_tracking',False) and pair==('Asset','Cover') and
                {str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)}==
                {'/World/Tools/Cover','/World/CookingPan/Asset'})
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                c=data[i];u=c.impulse;p=c.position
                mag=sum(u[k]**2 for k in range(3))**.5
                if mag<=.000001:continue
                if seating:
                    import rim_sound
                    rim_sound.impact(self,tuple(p[j] for j in range(3)),
                                     tuple(c.normal[j] for j in range(3)),tuple(u[j] for j in range(3)))
                for track in (self.hits,self.subhits):
                    old=track.get(pair,(0,None))[0];track[pair]=(old+mag,[p[k] for k in range(3)])
    def drive(self,name,pos,rot=(0,0,0)):
        i=self.ti[name];self.target[i]=pos;self.qtarget[i]=Rotation.from_euler('xyz',rot,degrees=True).as_quat()
    def fork_pose(self):
        i=self.ti['Fork']
        return self.tools.xyz[i],self.tools.rot[i]
    def base_loads(self,dt):
        flow.emit(self,dt)
        self.food.force.fill(0.);self.food.torque.fill(0.)
        self.subhits={}
        prep.cohesion(self,dt)
        sections.blade_drive(self)
        sections.contact(self,dt)
    def substep(self,dt,more=False):
        t0=now()
        a=self.tools;f=self.food;fm=f.mass[:,None]
        if (self.forking and not getattr(self,'base_ready',False)
                and not self.rods.in_cradle and np.max(self.rods.x[...,0])<PLATES[0,0]+.135):
            # Charge the whole interval, including preparation and join.
            before_plate=now()
            sauce.plate_contact(self,dt,self.base_loads)
        else:
            if getattr(self,'base_ready',False):
                self.base_ready=False
            else:
                self.base_loads(dt)
            before_plate=now()
            sauce.plate_contact(self,dt)
        plate_ns=now()-before_plate
        r=self.rods
        n=4 if np.min(r.x[...,0])<PLATES[0,0]+.135 else 2
        if (n==4 and dt==.0125 and self.rate==1 and self.transport is None
                and not r.in_cradle and r.free_time>=.4 and not r.link.any()
                and not self.air and not any(self.stock.values())):
            return partition.advance(self,dt,t0,plate_ns)
        a.force[self.ti['Fork']]+=self.rods.fork_force
        a.torque[self.ti['Fork']]+=self.rods.fork_torque
        if self.solids is not None:
            ids,goals=self.solids
            f.force[ids]+=bounded(fm[ids]*(990*(goals-f.xyz[ids])-54*f.vel[ids]+[0,0,9.81]),fm[ids]*120)
        f.force=bounded(f.force+self.food_reaction,fm*225)
        self.food_reaction.fill(0.)
        t1=now()
        rigid_parts=self.table.step(self,dt,n)
        t2=now()
        if self.rods.concurrent.pan_job is not None:
            # These loads used the previous fetched rigid state and the exact
            # pre-projection parcel reaction. Nothing consumes the projected
            # beam coordinates until the next heat/parcel integration.
            assert n==2 and not self.forking and not self.winding
            self.rods.concurrent.join_pan(self.rods,self.substeps_ns[-1])
        joined=now()
        self.rods.concurrent.fetched(self,dt)
        prep.release_bonds(self)
        flow.land(self,dt)
        cover=self.tools.xyz[self.ti['Cover']]
        self.lid=np.linalg.norm(cover[:2]-PAN[:2])<.014 and .039<cover[2]-PAN[2]<.058
        dtp=dt*self.rate;self.process+=dtp
        x=self.food.xyz
        # Validation compresses heating only. Resolve both sides of
        # material exchange at <= 0.30 s throughout the faster dwells.
        count=int(np.ceil(dtp/.30)) if self.rate>30 else 1
        delta=dtp/count
        cooking.interval(self,count,delta)
        if self.winding and not self.rods.concurrent.early_grab:self.rods.grab(self.fork_pose())
        st=self.ti['Sticks'];fo=self.ti['Fork']
        # The food actors were integrated above. Feed their impulses to
        # each node before advancing, so all contacts share the beam solve.
        self.rods.parcels=None
        if self.transport is None and not self.rods.in_cradle and not self.rods.link.any():
            self.rods.parcels=parcels.contacts(self.rods,x,self.inpan,self.collision_radius,dt,
                                                  loads=self.food_reaction)
        self.rods.contact_wait_ns=self.rods.contact_join_ns=0
        self.rods.stream_ns=None
        t3=now()
        # Only within one 20 Hz input. The four fixture drives all use the
        # last fetched bodies. A new plate load, fork torque, any PhysX
        # submission, and the last observation still wait for projection.
        ahead_ns=0
        def prepare():
            nonlocal ahead_ns
            begin=now()
            self.base_loads(dt)
            self.base_ready=True
            ahead_ns=now()-begin
        ahead=(more and n==4 and (self.forking or self.service is not None) and
               self.rate==1 and self.transport is None and not self.air and not any(self.stock.values())
               and not self.board_grip and not self.clove_grip and not self.stroke and
               not self.pluck and not self.root_fixed and self.broken.all() and not self.bond.any())
        self.rods.step(dt,delta,self.pan,self.transport,self.bend,self.tools.xyz[st],self.tools.vel[st],
                       self.fork_pose() if self.forking else None,self.service,
                       defer_pan=more and n==2 and not self.forking and not self.winding,
                       ahead=prepare if ahead else None)
        self.snap_count+=self.rods.snap;self.t+=dt
        self.substeps_ns.append(dict(loads=t1-t0,plate_contact=plate_ns,rigid=t2-t1,pan_barrier=joined-t2,exchange_contact=t3-joined,
                                     strands=now()-t3,base_load_overlap=ahead_ns,plate_overlap=self.rods.overlap_ns,contact_wait=self.rods.contact_wait_ns,contact_join=self.rods.contact_join_ns,contact_stream=self.rods.stream_ns,physx_steps=n,rigid_parts=rigid_parts))
    def prepare_skin(self,data=None):
        # The caller cannot advance any state during sync. A just-primed
        # exposure at the exact same tick needs no second USD transaction.
        if self.mesh_time==self.t:return
        future=None
        if not self.rods.in_cradle:
            from types import SimpleNamespace
            r=self.rods
            # Primes join synchronously. During recording the writer,
            # projection and mesh worker share one detached sample.
            frozen=(r if data is None else SimpleNamespace(n=r.n,k=r.k,phase=r.phase,
                        x=data['xyz_m'],u=data['uptake'],sauce=data['sauce']))
            lens=self.lens
            order=self.strand_order
            def generate():
                # From service onward the grouping is stable and all
                # channels evolve. Build each complete half at its final
                # destination without scattering 9.5 MB between buffers.
                if self.strand_surface.surface.direct and order is not self.initial_order:
                    sides=self.strand_surface.radial_count(frozen,lens)
                    points=self.strand_surface.surface.probe
                    jobs=self.scatter.publish(frozen,sides,order,points)
                    return jobs,support.skin_clearance(points)
                updates,points=self.strand_surface.build(frozen,lens)
                batches=self.scatter.changed(updates,self.strand_surface.surface,order)
                return batches,support.skin_clearance(points)
            future=self.surface_worker.submit(generate)
        return future
    @staticmethod
    def commit(edits):
        if edits:
            with Sdf.ChangeBlock():
                for attr,value in edits:attr.Set(value)
    def prepare_tissue(self):
        if self.mesh_time==self.t:return None
        # One writer per evolving mesh. Only a compact scalar state
        # crosses the seal, never live actors, poses or mutable solver arrays.
        return self.aux_worker.submit(self.tissue.edits,self.skin_attrs,self.tissue.sample(self))

    def prepare_liquid(self):
        if self.mesh_time!=self.t and self.pan.free>.3:
            state=cooking.freeze_liquid(self)
            return self.aux_worker.submit(cooking.liquid_skin,state)
    def finish_liquid(self,edits,sample):
        for j,(attr,raw) in enumerate(zip(self.liquid_attrs,sample)):
            value=np.ascontiguousarray(raw,'f')
            if j not in self.liquid_cache or not np.array_equal(value,self.liquid_cache[j]):
                edits.append((attr,arr(value)))
                self.liquid_cache[j]=value
    def sync(self,future=None,defer=False,liquid=None):
        if self.mesh_time==self.t:return []
        if future is None:future=self.prepare_skin()
        self.output.publish(self)
        edits=[]
        if not defer:
            edits=self.tissue.edits(self.skin_attrs,self.tissue.sample(self))
        if future is not None:
            if not self.rods.in_cradle:
                gloss=float(.59-.17*np.clip(self.rods.u.mean()/1.43,0,1)-.20*self.rods.sauce.mean())
                if np.float32(self.last_gloss)!=np.float32(gloss):
                    edits.append((self.gloss,gloss));self.last_gloss=gloss
                if not defer:self.finish_skin(edits,future)
        for k,op in self.surface.items():
            if self.scale_sent.get(k)!=self.stock[k]:
                edits.append((op.GetAttr(),Gf.Vec3f(1,1,max(.0001,self.stock[k]/DOSES[k][0]))))
                self.scale_sent[k]=self.stock[k]
        p=self.pan
        if p.free>.3 and liquid is None:
            self.finish_liquid(edits,cooking.liquid_skin(self))
        if self.liquid_visible!=(p.free>.3):
            self.liquid.CreateVisibilityAttr('inherited' if p.free>.3 else 'invisible')
            self.liquid_visible=p.free>.3
        i=self.ti['Cup_water']
        key=(self.stock['water'],self.tools.rot[i].as_quat().tobytes() if self.stock['water'] else None)
        if key!=self.cup_key:
            self.cup_fill=dynamic(self.charge,water.charge(self.stock['water'],self.tools.rot[i]),self.charge_cache)
            self.cup_key=key
        fill=None if self.cup_fill is None else self.cup_fill.copy()
        sheet=water.sheet(self,fill)
        jet=dynamic(self.jet,sheet,self.jet_cache) if self.jet_visible or sheet is not None else None
        self.jet_visible=sheet is not None
        self.water_surface=dict(charge=fill,sheet=jet)
        if fill:fill['world_level_m']=float(self.tools.xyz[i,2]+fill['level_local_m'])
        other=[e for e in self.air if e[0]!='water']
        if other or self.flow_visible!=bool(other):
            self.flow.GetVisibilityAttr().Set('inherited' if other else 'invisible')
            self.flow.GetPointsAttr().Set(arr(np.asarray([e[2] for e in other]).reshape(-1,3)))
            self.flow.CreateWidthsAttr([float((6*e[1]*1e-6/np.pi)**(1/3)) for e in other])
            self.flow_visible=bool(other)
        self.mesh_time=self.t
        # All edits hold detached Vt arrays. The simulation no longer needs
        # to wait for USD change notification and Hydra invalidation.
        if defer:return edits
        self.commit(edits)
    def finish_skin(self,edits,future):
        channels,self.skin_glass=future.result()
        for j,i,value in channels:
            if i==0:self.published_sides=len(value)*len(self.batch_attrs)//(360*61)
            edits.append((self.batch_attrs[j][i],value))
    def temperatures(self):
        temps={a['path']:float(v) for a,v in zip(self.parts,self.temp)}
        temps.update({a['path']:21. for a in self.tools.r})
        temps.update({'/World/CuttingBoard':21.,'/World/CookingPan':self.pan.metal,'/World/PanLiquid':self.pan.bath,
                      '/World/WaterSheet':21.,'/World/Pour':21.,'/World/Suite/glass':21.,'/World/Dish0':21.,'/World/Dish1':21.})
        temps[self.tooldata["Cover"]["path"]]=self.lidtemp
        return temps
