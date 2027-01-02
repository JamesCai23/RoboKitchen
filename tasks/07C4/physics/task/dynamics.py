"""20 Hz controls, 240 Hz coupling, 480 Hz granular contact. No body pose commands."""
import time
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import copy
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from plan import BASE,NAMES,home,RIM,MASS
from food import LOTS
from stock import Stock
lib=C.CDLL(str(Path(__file__).with_name('contact.so')))
D=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
lib.init.restype=C.c_void_p;lib.init.argtypes=[D,D,C.c_int,D,C.c_int,D,C.c_int]
lib.advance.argtypes=[C.c_void_p,C.c_int,D,D,D,D,C.c_int]
lib.passive_prefix.argtypes=[C.c_void_p,C.c_int,D,D,D,D,D];lib.passive_prefix.restype=C.c_int
lib.passive_step.argtypes=[C.c_void_p,D];lib.passive_step.restype=C.c_int
lib.readback.argtypes=[C.c_void_p,D];lib.finish.argtypes=[C.c_void_p]
lib.branch.argtypes=[C.c_void_p,D];lib.branch.restype=C.c_void_p
lib.events.argtypes=[C.c_void_p,D]
lib.contact_log.argtypes=[C.c_void_p,D,C.c_int];lib.contact_log.restype=C.c_int
lib.retain_stem.argtypes=[C.c_void_p,C.c_int]
lib.retain_stem.restype=None
class Physics:
    def __init__(self,k,app=None):
        self.k=k;self.stock=Stock(k);self.names=NAMES
        self.tools=np.zeros((len(NAMES),32))
        for i,n in enumerate(NAMES):
            self.tools[i,:6]=home(n);self.tools[i,12]=MASS[i]
            self.tools[i,13:16]=RIM.get(n,(0,0,0))
        self.tools[[0,3,5],31]=[self.stock.pool,self.stock.jug,self.stock.reserve]
        self.f=np.zeros((len(k.food),24));nodes=[]
        self.lots=np.array([r["lot"] for r in k.food])
        for i,r in enumerate(k.food):
            a=np.array(r['nodes']);nodes.extend([[i,*v] for v in a])
            self.f[i,:3]=r['start'];self.f[i,6]=1.
            self.f[i,13:17]=[LOTS.index(r['lot']),r['board'],r['kg'],np.max(np.linalg.norm(a[:,:3],axis=1)+a[:,3])]
        self.stock.glaze=self.f[:,18];self.stock.temp=self.f[:,20];self.f[:,20]=21.
        self.links=np.array([[i,j,*x,d,A,0,0,-1] for i,j,x,d,A in k.joints],float)
        self.blot=self.lots[self.links[:,0].astype(int)]
        self.nodes=np.array(nodes,float)
        self.sim=lib.init(self.tools,self.f,len(k.food),self.nodes,len(nodes),self.links,len(k.joints))
        self.cover_time=self.t=self.material_t=self.rake_work=self.mix_work=self.fold_work=0.
        self.stir_work=self.crush_work=self.spread_work=0.
        self.events=np.zeros((len(k.food),8))
        self.log_buffer=np.empty((len(nodes)*9,10))
        self.recent=deque(maxlen=4)
        self.seated=False;self.active_grips=[];self.acoustic=[]
        self.support_control=None
        self.low=np.full(2,10.);self.native=None
        for r in k.food:
            if r.get("part")=="stem":lib.retain_stem(self.sim,r["id"])
        self.read()
        self.phases={};self.stats=np.zeros((12,8))
        if hasattr(k,"s"):
            from robokitchen.backends.isaacsim.physics import Solver
            from pxr import UsdPhysics as P
            from geometry import vec
            scene=P.Scene.Define(k.s,"/World/physics");scene.CreateGravityDirectionAttr(vec([0,0,-1]))
            scene.CreateGravityMagnitudeAttr(9.81)
            k.publish(self);self.stock.draw(self.pose,self.fp[:,:3])
            # Pump Kit with the true reset transforms, before attaching PhysX.
            if app is not None:
                for _ in range(5):app.update()
            import omni.physx
            omni.physx.get_physx_interface().set_thread_count(0)
            self.native=Solver(k.s)
            self.origin=self.native.t
            self.substeps=0
            self.published_step=0
            self.world=self.native.view.create_rigid_body_view("/World/*")
            self.world.get_transforms()
            paths=["/World/T_"+n for n in NAMES[12:14]]
            if not set(paths).issubset(map(str,self.world.prim_paths)):
                raise RuntimeError(('Missing native tools',self.world.prim_paths))
            self.view=self.native.view.create_rigid_body_view(paths)
            self.rows=np.array([self.view.prim_paths.index(p) for p in paths],np.uint32)
            self.full=np.arange(len(self.view.prim_paths),dtype=np.uint32)
            assert len(self.full)==2
            self.loads=np.empty((2,3),np.float32)
            self.positions=np.empty_like(self.loads)
            self.zero_torque=np.zeros_like(self.loads)
            # Two rows form a permutation. Keep strided views instead of
            # allocating two fancy-index copies on every force exchange.
            self.tool_order=slice(None,None,1 if self.rows[0]==0 else -1)
            self.tool_forces=self.loads[self.tool_order]
            self.tool_origins=self.positions[self.tool_order]
            self.applied=np.empty((12,2,6),np.float32)
            self.passive_history=np.empty((11,32),np.float64)
            self.grains=ThreadPoolExecutor(max_workers=1,thread_name_prefix="released_grains")
            if np.isin(self.f[:,14],(12,13)).any():raise RuntimeError('Passive tools cannot hold food fixtures')
            self.read_tools()
            self.tp[12:14]=self.measured
    def read_tools(self):
        # lib.advance extrapolates the coupling points for two contact solves.
        # The authoritative endpoint is available only after PhysX fetch.
        self.measured=self.view.get_transforms()[self.tool_order]
        self.tools[12:14,:3]=self.measured[:,:3]-BASE
        self.tools[12:14,6:9]=self.view.get_velocities()[self.tool_order,:3]
    def close(self):
        if self.native:self.grains.shutdown()
        lib.finish(self.sim)
        if self.native:self.native.close()
    def branch(self):
        """Copy the live coupled domain for one raised-tool material contrast.

        The comparison advances its own bounded drive and granular contacts.
        Only the main trajectory owns the PhysX view and the camera.
        """
        d=copy.copy(self)
        for key in ('f','tools','links','stats','events','low','log_buffer'):
            setattr(d,key,getattr(self,key).copy())
        d.native=None
        d.sim=lib.branch(self.sim,d.f)
        d.stock=copy.copy(self.stock)
        d.stock.water=self.stock.water.copy()
        d.stock.hydro=self.stock.hydro.copy()
        d.stock.glaze=d.f[:,18];d.stock.temp=d.f[:,20]
        d.stock.drops=copy.deepcopy(self.stock.drops)
        d.stock.pesto_drops=copy.deepcopy(self.stock.pesto_drops)
        d.recent=deque(maxlen=4)
        d.read()
        return d
    @property
    def broken(self):return np.where(self.links[:,9]>=0)[0]
    def read(self,material_only=False):
        lib.readback(self.sim,self.links)
        if not material_only:
            lib.events(self.sim,self.events)
            n=lib.contact_log(self.sim,self.log_buffer,len(self.log_buffer))
            if n>len(self.log_buffer):raise RuntimeError('Contact buffer overflow')
            self.recent.append(self.log_buffer[:n].copy())
        self.fp=self.f[:,:7].copy();self.fv=self.f[:,7:13];self.fp[:,:3]+=BASE
        self.tp=np.c_[self.tools[:,:3]+BASE,Rotation.from_euler("xyz",self.tools[:,3:6]).as_quat()]
        self.pose=dict(zip(NAMES,self.tp))
    def tick(self,m,elapsed,verification=False,counterfactual=False,finish_step=None):
        for solver in self.steps(m,elapsed,verification,counterfactual,finish_step is not None):
            finish_step(solver)

    def release_prefix(self,targets,stage_ready):
        # At release the two unactuated PhysX tools do not carry or touch
        # particles. The existing split skips BOTH rows in the C++ domain.
        # Keep the tool table private until the two 11-step prefixes join.
        tools=self.tools.copy()
        history=np.empty((11,2,2,3))
        def solve_grains():
            if not lib.passive_prefix(self.sim,-1,targets,self.stock.hydro,
                                      tools,self.stats,self.passive_history):
                raise RuntimeError("Unexpected release prefix")
            return time.monotonic()
        job=self.grains.submit(solve_grains)
        try:
            if stage_ready is not None:stage_ready.result()
            for j in range(11):
                self.native.step(dt=1/240.)
                self.substeps+=1
                self.read_tools()
                np.minimum(self.low,self.tools[12:14,2],out=self.low)
                history[j,0]=self.tools[12:14,:3]
                history[j,1]=self.tools[12:14,6:9]
        finally:
            # No simulator teardown, readback or exchange while C++ runs.
            finished=job.result()
            if stage_ready is not None:stage_ready.prefix_end=finished
        # Apply the unchanged passive bookkeeping with the true boundary
        # measurements in order. No tool load goes back to PhysX at rest.
        for j in range(11):
            if not lib.passive_step(self.sim,tools):raise RuntimeError("Unexpected active tool")
            tools[12:14,:3]=history[j,0]
            tools[12:14,6:9]=history[j,1]
        self.tools[:]=tools

    def steps(self,m,elapsed,verification,counterfactual,publish,stage_ready=None):
        # The owner can hand the suspended generator back to the Kit
        # thread exactly once, immediately before the USD-writing fetch.
        self.applied_count=0
        self.active_grips=[];self.acoustic=[];self.stats.fill(0.)
        idx=NAMES.index(m.tool) if m.tool else -1
        # A capture may overlap publication only with independent CPU
        # calculations. Native read/force/step is gated until publication
        # completes. Join both clocks BEFORE the j=11 material exchange.
        release=self.native is not None and idx==-1 and m.name=="released"
        split=release or (stage_ready is not None and self.native is not None and idx not in (12,13))
        if split:
            targets=np.stack([m.at(elapsed+j/240.) for j in range(11)])
            if targets.shape!=(11,6):raise RuntimeError('Unexpected target shape')
            if release:self.release_prefix(targets,stage_ready)
            elif not lib.passive_prefix(self.sim,idx,targets,self.stock.hydro,
                                      self.tools,self.stats,self.passive_history):
                raise RuntimeError('Unexpected passive prefix')
        for j in range(12):
            separate=split and j<11
            if j==11 and split and not release:
                stage_ready.result()
                for _ in range(11):
                    if not lib.passive_step(self.sim,self.tools):
                        raise RuntimeError('Cannot defer an active tool')
                    self.native.step(dt=1/240.)
                    self.substeps+=1
                    self.read_tools()
                    np.minimum(self.low,self.tools[12:14,2],out=self.low)
            if not separate:target=m.at(elapsed+j/240.)
            # Exchange free and bound water atomically before the last two
            # granular solves. The observed reaction and inventory now
            # reflect the same mass. Hold arrival force for exactly 50 ms.
            if j==11:
                self.read(material_only=True)
                self.exchange(m,verification)
                if counterfactual:
                    # One same-state 1/240 s contrast. Isolate the free
                    # liquid from the support path only in the copied solver.
                    food=self.f.copy();tools=self.tools.copy();tools[0,31]=0.
                    other=lib.branch(self.sim,food)
                    try:
                        lib.advance(other,idx,target,self.stock.hydro.copy(),tools,np.zeros(8),int(self.native is not None))
                        self.support_control=dict(pool_g=self.stock.pool*1000,
                            isolated_N=tools[0,28],expected_weight_N=9.81*self.stock.pool)
                    finally:lib.finish(other)
            if not separate:
                lib.advance(self.sim,idx,target,self.stock.hydro,self.tools,self.stats[j],int(self.native is not None))
            if counterfactual and j==11:
                self.support_control.update(live_N=self.tools[0,28],
                    difference_N=self.tools[0,28]-self.support_control['isolated_N'])
            if self.native and not separate:
                if j==0 and stage_ready is not None:stage_ready.result()
                if idx in (12,13):
                    self.tool_forces[:]=self.tools[12:14,19:22]
                    self.tool_origins[:]=self.measured[:,:3]
                    self.applied[j,:,:3]=self.tool_origins
                    self.applied[j,:,3:]=self.tool_forces
                    self.applied_count=j+1
                    self.view.apply_forces_and_torques_at_position(self.loads,self.zero_torque,self.positions,self.full,True)
                if j==11 and publish:
                    yield self.native
                    self.published_step=self.substeps+1
                else:
                    self.native.step(dt=1/240.)
                self.substeps+=1
                self.read_tools()
            if idx>=0:
                a=self.passive_history[j] if separate else self.tools[idx];s=self.stats[j]
                if s[0]>.001:
                    self.acoustic.append((j/240.,(a[:3]+BASE).tolist(),float(s[0]),m.tool,float(np.linalg.norm(a[6:9]))))
                self.active_grips.append([m.tool,(a[:3]+BASE).tolist(),a[16:19].tolist(),a[19:22].tolist() if idx not in (12,13) else [0]*3,
                            a[29]/240.,a[22:25].tolist(),a[25:28].tolist(),a[28]])
            if not separate:np.minimum(self.low,self.tools[12:14,2],out=self.low)
        self.read();self.t+=.05
        if self.native:self.tp[12:14]=self.measured
        self.last_normal=self.stats[:,0].max();self.tick_work=self.stats[:,1].sum()
        self.impact=self.stats[:,3].sum();self.impact_point=BASE+self.stats[self.stats[:,4].argmax(),5:8]
        if m.name=="fluff":self.rake_work+=self.tick_work
        if m.name=="fork_pesto":self.mix_work+=self.tick_work
        if m.name=="fold":self.fold_work+=self.tick_work
        if m.name=="stir_before_pesto":self.stir_work+=self.tick_work
        if m.name=="crumble_feta":self.crush_work+=self.tick_work
        if m.name=="spread_on_plate":self.spread_work+=self.tick_work
    def exchange(self,m,verification):
        a=self.pose["lid"];b=self.pose["bowl"]
        self.seated=bool(np.linalg.norm(a[:2]-b[:2])<.01 and abs(a[2]-b[2]-.084)<.001 and abs(a[6])>.999)
        mult=1
        if m.name=='covered_soak' and self.seated and verification:
            mult=min(30 if self.stock.pool>1.e-9 else 100,max(1,round((600-self.cover_time)*20)))
        for _ in range(mult):
            self.stock.step(.05,self.pose,self.fp[:,:3],self.seated)
            self.material_t+=.05
            if self.seated:self.cover_time+=.05
        self.f[:,17]=self.stock.water
        self.tools[[0,3,5],31]=[self.stock.pool,self.stock.jug,self.stock.reserve]
    def reaction(self):
        st=self.stock
        inside=st.contained(self.pose["bowl"],self.fp[:,:3],"bowl")
        solid=float((st.mass[inside]+st.water[inside]+st.glaze[inside]).sum())
        lid=float(self.tools[10,28]) if self.seated else 0.
        return dict(pool_g=st.pool*1000,absorbed_g=1000*st.water.sum(),
             free_weight_N=9.81*st.pool,free_load_N=st.hydro[6:9].tolist(),
             incident_N=st.hydro[:3].tolist(),liquid_shift_m=st.hydro[9:12].tolist(),
             bowl_support_N=self.tools[0,28],lid_on_bowl_N=lid,
             contained_wet_solids_g=1000*solid,static_inventory_N=9.81*(MASS[0]+solid+st.pool)+lid,
             bowl_load_N=self.tools[0,22:25].tolist(),bowl_moment_Nm=self.tools[0,25:28].tolist())
    def supported(self,wall):
        # Connected by positive compressive impulses to a real vessel in
        # the last four readbacks. Geometric occupancy is reported separately.
        mask=np.zeros(len(self.f),bool)
        if not self.recent:return mask
        links=np.vstack(self.recent)
        i,j,w=links[:,:3].astype(int).T
        mask[i[w==wall]]=True
        a,b=i[j>=0],j[j>=0]
        for _ in range(len(mask)):
            before=mask.sum()
            mask[a[mask[b]]]=True
            mask[b[mask[a]]]=True
            if before==mask.sum():break
        return mask
    def observations(self):
        st=self.stock;mask=self.lots=="couscous";p=self.fp[:,:3]
        ins={n:st.contained(self.pose[n],p,n) for n in ("plate","bowl","graincup","nutcup","nutcupB")}
        local=st.local(self.pose["plate"],p)
        ins["plate"]=(np.linalg.norm(local[:,:2],axis=1)<.153)&(local[:,2]>.003)&(local[:,2]<.12)
        ins['elsewhere']=~np.logical_or.reduce(list(ins.values()))
        amounts={lot:{n:float((st.mass[inside&(self.lots==lot)]).sum()*1000) for n,inside in ins.items()} for lot in LOTS}
        amounts['pesto']={n:float(st.glaze[inside].sum()*1000) for n,inside in ins.items()}
        amounts['pesto'].update(cup=st.reserve*1000,loss=st.loss*1000,airborne=sum(x[2] for x in st.pesto_drops)*1000)
        amounts['stock_on_food']={n:float(st.water[inside].sum()*1000) for n,inside in ins.items()}
        supported=self.supported(1)&ins['plate']
        plated={lot:int(sum(supported&(self.lots==lot))) for lot in LOTS}
        xy=local[:,:2]
        distribution={}
        for lot in LOTS:
            selected=(self.lots==lot)&ins['plate']
            if not selected.any():continue
            pos=xy[selected]
            quadrant=(pos[:,0]>0).astype(int)+2*(pos[:,1]>0)
            distribution[lot]=dict(center_mm=(1000*pos.mean(0)).tolist(),
                sd_mm=(1000*pos.std(0)).tolist(),quadrants=np.bincount(quadrant,minlength=4).tolist())
        trim=np.array([r.get("part")=="stem" for r in self.k.food])
        return dict(stem_fixture_g=1000*float(st.mass[trim].sum()),time_s=self.t,material_s=self.material_t,water_g=st.balance(),lots_g=amounts,covered_s=self.cover_time,reaction=self.reaction(),
          cover_seated=self.seated,grain_mean_C=st.temp[mask].mean(),jug_C=st.jug_t,pool_C=st.pool_t,lid_C=st.lid_t,wall_C=st.wall_t,
          fractured={lot:[int(sum((self.blot==lot)&(self.links[:,9]>=0))),int(sum(self.blot==lot))] for lot in LOTS[1:5]},
          fork_contact_work_J=self.rake_work,pesto_work_J=self.mix_work,fold_work_J=self.fold_work,
          stir_work_J=self.stir_work,crush_work_J=self.crush_work,spread_work_J=self.spread_work,
          curds_detached=int(sum((self.lots=='feta')&(self.events[:,0]>=0))),
          nut_landings=int(sum(self.events[:,1]>=0)),plate_contact_counts=plated,plate_distribution=distribution,
          glazed_bodies=int(sum(st.glaze>1e-6)),tool_min_world_z=(self.low+BASE[2]).tolist(),
          fastest_food_m_s=np.max(np.linalg.norm(self.fv[:,:3],axis=1)),grain_spread_m=np.std(p[mask],axis=0).tolist())
