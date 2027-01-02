import math,time
import numpy as np
from scipy.spatial.transform import Rotation
from spec import *
def triple(v):return [v[0],v[1],v[2]]

class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools as T
        self.paths={};self.cvt=T.intToSdfPath
        self.events=[]
        self.header_cache={}
        self.cost=0;self.error=None
        self.subscription=sim.subscribe_contact_report_events(self.receive)
        if self.subscription is None:raise RuntimeError('contact subscription failed')
    def path(self,v):
        if v not in self.paths:self.paths[v]=str(self.cvt(v)) if v else 'static'
        return self.paths[v]
    def receive(self,headers,data):
        start=time.monotonic_ns()
        try:
            for h in headers:
                if not h.num_contact_data:continue
                ids=(h.actor0,h.actor1,h.collider0,h.collider1)
                pair=self.header_cache.get(ids)
                if pair is None:
                    pair=self.header_cache[ids]=tuple(self.path(x) for x in ids)
                for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    d=data[i]
                    self.events.append([*pair,triple(d.position),triple(d.normal),triple(d.impulse),float(d.separation)])
        except Exception as e:self.error=e
        self.cost+=time.monotonic_ns()-start
    def read(self):
        if self.error:raise self.error
        e,self.events=self.events,[]
        return e

SIDES=('front','back','left','right')
KEYS=(*FOOD,'base','base_leaf',*(k+str(i) for k in SIDES for i in (0,1)),*(s+'_strap'+str(i) for s in SIDES[:2] for i in range(7)),'bowl','door')

def owner(collider):
    if collider.startswith(ROOT+'/'):return collider[len(ROOT)+1:].partition('/')[0]
    if collider.startswith('/World/fridge/'):return 'door'
    return collider.split('/')[2] if collider.startswith('/World/') else collider

class Plant:
    def __init__(self,stage,sid,sim,eng,meter,case):
        import carb
        from pxr import PhysicsSchemaTools as T
        self.s,self.sid,self.sim,self.eng,self.meter=stage,sid,sim,eng,meter
        self.dt=STEP;self.substeps=SUB
        self.ids={k:T.sdfPathToInt(path(k)) for k in KEYS}
        self.F3=carb.Float3
        self.p={};self.q={};self.v={k:np.zeros(3) for k in KEYS};self.omega={k:np.zeros(3) for k in KEYS}
        self.view=None
        try:
            import omni.physics.tensors as tensors
            self.tensor_api=tensors.create_simulation_view('numpy',stage_id=sid)
            self.tensor_api.set_subspace_roots('/')
            view=self.tensor_api.create_rigid_body_view([path(k) for k in KEYS])
            names=list(view.prim_paths)
            self.indices=[names.index(path(k)) for k in KEYS]
            arr=np.asarray(view.get_transforms())
            if arr.shape!=(len(names),7):raise ValueError(arr.shape)
            self.view=view
        except (AttributeError,RuntimeError,ValueError,TypeError) as exc:
            print('Using native PhysX actor readback:',exc,flush=True)
        from pxr import UsdPhysics
        authored={k:float(UsdPhysics.MassAPI(stage.GetPrimAtPath(path(k))).GetMassAttr().Get()) for k in KEYS}
        if self.view is None:
            self.mass_kg=authored;self.mass_source='composed USD explicit body mass'
        else:
            measured=np.asarray(self.view.get_masses()).reshape(-1)[self.indices]
            self.mass_kg={k:float(v) for k,v in zip(KEYS,measured)};self.mass_source='native PhysX body masses'
        for k,value in self.mass_kg.items():
            if value<=0 or not math.isclose(value,authored[k],rel_tol=2e-5,abs_tol=1e-7):
                raise ValueError('Native mass differs from the authored body '+str((k,value,authored[k])))
        self.refresh()
        self.containment()
        self.first={k:p.copy() for k,p in self.p.items()}
        self.steps=0;self.phase='support';self.case=case;self.done=False;self.hold=0
        self.loads=[];self.reaction=0.;self.handle_force=0.;self.floor_N=0.;self.seam_raw=0.;self.cracks=set();self.unsupported=0;self.ejected=set()
        self.seats=set();self.contact={};self.max_compression=0.;self.totalwork=0.;self.gusset_work=0.
        self.temperatures={k:21.0 for k in (*KEYS,'ambient','shelf','bowl','bread_bin','bag_slot','cotton','door_outer','left_gusset','right_gusset')}
        self.temperatures.update(door=6.,shelf=4.2,door_outer=20.2,fridge_air=5.,handle_webbing=21.)
        # Identify the actual liner, shelf and exterior faces from the composed
        # refrigerator's USD material bindings once, outside the measured loop.
        from pxr import UsdShade
        self.appliance_surfaces={}
        for fixture in ('/World/fridge','/World/cold_storage'):
            for child in stage.GetPrimAtPath(fixture).GetChildren():
                material=UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()[0]
                if not material:continue
                material_name=material.GetPath().name
                if fixture.endswith('cold_storage'):
                    field='shelf' if material_name in ('fridge_bin','fridge_liner','frost') else 'ambient'
                else:
                    field='door' if material_name in ('fridge_liner','fridge_frost','fridge_bin','fridge_pet','fridge_seal') else 'door_outer'
                self.appliance_surfaces[str(child.GetPath())]=field
        self.release_key=None;self.release_strain=0.;self.order=['loaf',*TOMATOES,*EGGS];self.item=0;self.leg=0;self.pickup={};self.retries={}
        self.last_pos={};self.settle=0;self.age=0.;self.stowleg=0
        self.seated={};self.touch=set();self.floor_support=set();self.dwell=0.;self.peak_contact={};self.cloth_corners={}
        self.unloading_palms=False;self.palm_fraction=1.;self.slot_normal=0.;self.supported_release=0.
        self.compartment_floors={path('bag_slot')+'/floor':('bag_slot',SLOT[2]+.012),
                                 path('bread_bin')+'/floor':('bread_bin',BIN[2]+.012)}
        self.compression_history=0.;self.crack_local={};self.fracture_geometry={};self.fracture_energy={};self.impacts={};self.skin_state={}
        self.prev_angle=self.angle()
        self.gasket_local=np.asarray([[dx,GASKET_Y,z] for dx in GASKET_X for z in GASKET_Z])
        self.gasket_frame=np.asarray(HINGE)+np.column_stack((-self.gasket_local[:,1],self.gasket_local[:,0],self.gasket_local[:,2]))
        self.gasket_frame[:,0]=GASKET_FACE_X
        self.gasket_weights=np.array([1.,2.,1.,1.,2.,1.])/8.
        self.gasket_contacts=[];self.rolling_patches={}
        self.anchors={k:(self.first[k]-self.first['base']) for k in KEYS if k.startswith(('front','back','left','right'))}
        self.strap_mass={k:self.mass_kg[k] for k in self.anchors if 'strap' in k}
        self.loop_side={k:k.split('_',1)[0] for k in self.strap_mass}
        self.loop_weight={s:9.81*sum(m for k,m in self.strap_mass.items() if self.loop_side[k]==s) for s in ('front','back')}
        self.loop_reaction={'front':0.,'back':0.}
        self.fabric_keys=['base','base_leaf',*self.anchors]
        self.local_com={k:np.zeros(3) for k in KEYS}
        self.local_com.update(base=np.array([0,-DY*.5,0.]),base_leaf=np.array([0,DY*.5,0.]),
                              loaf=np.array([0,0,.023]),loaf_top=np.array([0,0,.013]))
        if self.view is not None:
            com=np.asarray(self.view.get_coms()).reshape(self.view.count,-1)[self.indices,:3]
            if not np.isfinite(com).all():raise ValueError('Invalid native centre of mass')
            self.local_com={k:np.array(v,float) for k,v in zip(KEYS,com)}
        self.bag_links=set(self.fabric_keys)
        self.fabric_corners=self.local_fabric_corners()
        radii={k:np.linalg.norm(c-self.local_com[k],axis=1).max() for k,c in zip(self.fabric_keys,self.fabric_corners)}
        radii.update({k:.028 for k in EGGS});radii.update({k:.034 for k in TOMATOES})
        radii.update(loaf=.112,loaf_top=.109,bowl=.129,door=.98)
        self.speed_radii=np.asarray([radii[k] for k in KEYS])
        self.speed_limits=np.asarray([.045 if k in self.bag_links else .025 for k in KEYS])
        from press import Press
        self.jig=Press(self)
        self.turn_floor=False
        self.carry_force=np.zeros(3);self.carry_velocity=np.zeros(3);self.previous_carried_mass=None
        self.contact_pairs={}
        self.sleeping_pairs={};self.socket_support={}
        self.sockets={k:'socket'+str(i) for i,k in enumerate(EGGS)}
        self.crease_keys=[s+str(i) for s in SIDES for i in (0,1)]+['base_leaf']
        self.crease_parents=['base','front0','base_leaf','back0','base','left0','base','right0','base']
        self.crease_axes=np.array([0,0,0,0,1,1,1,1,0])
        self.wrench_mode='individual native point loads and opposite native crease torques'
        self.crease_rest=np.zeros(9);self.crease_prev=np.zeros(9);self.crease_prev_moment=np.zeros(9);self.crease_energy=0.
        self.crease_modulus=np.array([.036,.030,.036,.030,.018,.016,.018,.016,.045])
        self.locals={}
        from pxr import UsdGeom as G
        self.rubber=[]
        for i in range(2):
            g=G.Mesh.Get(stage,'/World/fridge/gasket_rail'+str(i))
            self.rubber.append((g,np.asarray(g.GetPointsAttr().Get())))
        self.published_gasket=np.zeros(6)
        crust=G.Mesh.Get(stage,path('loaf')+'/crust')
        self.negative_complete=False;self.neg_witness=None;self.neg_dwell=0.;self.last_miss=None
        self.damaged_egg=None;self.shell_impacts={};self.hidden_view=None;self.shell_view=None;self.parcel_view=None
        self.inspection={}
        self.last_strain=None
        self.crust=(crust,np.array(crust.GetPointsAttr().Get()))
        coat=G.Mesh.Get(stage,path('loaf')+'/seed_coat')
        self.loaf_layers=[]
        for mesh,points in [self.crust,(coat,np.asarray(coat.GetPointsAttr().Get()))]:
            weight=np.clip((points[:,2]-.009)/.067,0,1)**1.3
            crease=.68+.32*np.exp(-((points[:,0]/.065)**2+(points[:,1]/.042)**2))
            self.loaf_layers.append((mesh,points,.079*weight*crease))
        for k in TOMATOES+EGGS:
            mesh=G.Mesh.Get(stage,path(k)+'/surface')
            if mesh:self.skin_state[k]=(mesh,np.array(mesh.GetPointsAttr().Get()))
        self.indent={k:np.zeros(3) for k in TOMATOES}
        self.published_skin={}
        self.scars={}
        for k in TOMATOES:
            mesh=G.Mesh.Get(stage,path(k)+'/stalk_scar')
            ids=np.asarray(mesh.GetPrim().GetAttribute('skin:triangles').Get())
            weights=np.asarray(mesh.GetPrim().GetAttribute('skin:weights').Get())
            self.scars[k]=mesh,np.asarray(mesh.GetPointsAttr().Get()),ids,weights
        self.pad_sites={};self.pad_depth={};self.pad_normals={}
        for k,(mesh,rest) in self.skin_state.items():
            # Intersect the two actual shoulders on one line through the
            # native COM. Opposing normal pressures cannot then spin the fruit.
            quads=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,4)
            tri=rest[np.concatenate((quads[:,[0,1,2]],quads[:,[0,2,3]]))]
            a=tri[:,0][:,[0,2]];b=tri[:,1][:,[0,2]]-a;c=tri[:,2][:,[0,2]]-a
            cross=lambda u,v:u[:,0]*v[:,1]-u[:,1]*v[:,0]
            det=cross(b,c);keep=abs(det)>1e-13;delta=self.local_com[k][[0,2]]-a
            u=np.divide(cross(delta,c),det,out=np.zeros_like(det),where=keep)
            v=np.divide(cross(b,delta),det,out=np.zeros_like(det),where=keep)
            hits=keep&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
            ys=(tri[:,0,1]+u*(tri[:,1,1]-tri[:,0,1])+v*(tri[:,2,1]-tri[:,0,1]))[hits]
            if len(ys)<2 or np.ptp(ys)<.025:raise ValueError('Unresolved native fingertip intersections '+k)
            self.pad_sites[k]=np.tile(self.local_com[k],(2,1));self.pad_sites[k][:,1]=[ys.min(),ys.max()]
            self.pad_depth[k]=np.zeros(2)
            self.pad_normals[k]=np.column_stack((np.maximum(-rest[:,1],0)/-rest[:,1].min(),
                                                  np.maximum(rest[:,1],0)/rest[:,1].max()))**8
        self.grip_contact={}
        from textile import Skin,Binding
        self.binding=Binding(stage)
        self.fabric=Skin(stage,self.first)
        from gusset import Gussets
        self.gussets=Gussets(stage,self)
        self.fabric.walls=[p for p in self.gussets.panels if p['name'] in ('front','back')]
        self.fabric_mass=sum(self.mass_kg[k] for k in self.fabric_keys)+sum(p['mass'].sum() for p in self.gussets.panels)
        # Inferred incoming temperatures for unheated groceries. Celsius.
        self.temperatures.update({k:18.6+.08*i for i,k in enumerate(EGGS)})
        self.temperatures.update({k:19.8+.12*i for i,k in enumerate(TOMATOES)})
        self.temperatures.update(loaf=22.1,loaf_top=22.1)
        self.heat_core={k:self.temperatures[k] for k in FOOD}
        # Estimated bulk heat capacities at refrigerator/room temperatures.
        self.food_capacity={k:self.mass_kg[k]*(3250. if k in EGGS else 3950. if k in TOMATOES else 2550.) for k in FOOD}
        self.skin_capacity={k:.195*c for k,c in self.food_capacity.items()}
        self.core_capacity={k:.805*c for k,c in self.food_capacity.items()}
        crumb=np.asarray(G.Mesh.Get(stage,path('loaf_top')+'/crumb').GetPointsAttr().Get())
        interface=crumb[np.isclose(crumb[:,2],crumb[:,2].min()),:2]
        self.crumb_area=.5*abs(float(interface[:,0]@np.roll(interface[:,1],-1)-interface[:,1]@np.roll(interface[:,0],-1)))
        if not .004<self.crumb_area<.020:raise ValueError('Invalid native crumb interface area')
        self.pad_T={k:np.repeat(self.temperatures[k],2) for k in self.skin_state}
        self.vessel_capacity={'bowl':self.mass_kg['bowl']*820.,'bread_bin':.93*1650.}
        self.cool_contact={k:0. for k in FOOD}
        if case=='hidden': self.order=[*TOMATOES,'loaf',*EGGS]
        if case not in ('positive','cracked','crushed','hidden','whole','loaded'):raise ValueError(case)
    def rigid_velocity(self):
        # Copy before the next PhysX solve overwrites the tensor storage.
        if self.view is None:raise RuntimeError('Release requires a native velocity tensor')
        v=np.asarray(self.view.get_velocities())[self.indices].astype(float)
        if v.shape!=(len(KEYS),6) or not np.isfinite(v).all():
            raise FloatingPointError('Invalid native PhysX velocities')
        return v
    def refresh(self):
        self._fabric_bounds=None;self._zones=None;self._floor_angle=None
        if self.view is not None:
            values=np.array(self.view.get_transforms())[self.indices].astype(float)
            self.velocity6=self.rigid_velocity()
            self.velocity_source='native PhysX COM and angular velocities in world axes'
            norms=np.linalg.norm(values[:,3:],axis=1)
            if not np.isfinite(values).all() or np.min(norms)<.9:raise FloatingPointError('Invalid native PhysX rigid transform')
            previous=bool(self.p)
            current=Rotation.from_quat(values[:,3:])
            self.axes=dict(zip(KEYS,current.as_matrix()))
            if previous:
                linear=(values[:,:3]-np.asarray([self.p[k] for k in KEYS]))/self.dt
                if hasattr(self,'bag_links'):
                    for i,k in enumerate(KEYS):
                        if k in self.bag_links and linear[i]@linear[i]>64:
                            raise FloatingPointError('Unstable native fabric velocity '+str((k,values[i,:3].tolist(),linear[i].tolist())))
                rotation=current*self.native_rotation.inv()
                angular=rotation.as_rotvec()/self.dt
            else:
                linear,angular=self.velocity6[:,:3],self.velocity6[:,3:]
            for i,k in enumerate(KEYS):
                self.v[k]=linear[i];self.p[k]=values[i,:3];self.q[k]=values[i,3:];self.omega[k]=angular[i]
            self.native_rotation=current
            return
        for k in KEYS:
            d=self.eng.get_rigidbody_transformation(path(k))
            if not d.get('ret_val'):raise RuntimeError('Missing body '+k)
            p=np.array(d['position']);q=np.array(d['rotation'])
            if k in self.q:self.omega[k]=(Rotation.from_quat(q)*Rotation.from_quat(self.q[k]).inv()).as_rotvec()/self.dt
            self.q[k]=q
            if k in self.p:self.v[k]=(p-self.p[k])/self.dt
            self.p[k]=p
        self.axes=dict(zip(KEYS,Rotation.from_quat([self.q[k] for k in KEYS]).as_matrix()))
        centers=getattr(self,'local_com',{})
        self.velocity6=np.asarray([np.r_[self.v[k]+np.cross(self.omega[k],self.axes[k]@centers.get(k,np.zeros(3))),self.omega[k]] for k in KEYS])
        self.velocity_source='COM and angular velocities from native pose differences'
    def surface_name(self,p):
        if p.startswith(ROOT+'/'):
            k=p[len(ROOT)+1:].split('/')[0]
            if k=='binding':return 'base'
            return k if k in self.temperatures else 'cotton' if k.endswith('_gusset') else 'shelf' if k.startswith('socket') or k=='tray' else 'ambient'
        if p.startswith(('/World/cold_storage/','/World/fridge/')):
            return self.appliance_surfaces.get('/'.join(p.split('/')[:4]),'ambient')
        return 'ambient'
    def frozen_drift(self):
        # Re-read every native actor, including the top crumb, folded leaf and
        # individual strap links. Check the native actor API as well as tensors.
        names=KEYS;position_error=0.;angular_error=0.
        if self.view is not None:
            actual=np.asarray(self.view.get_transforms())[self.indices].astype(float)
            expected_p=np.asarray([self.p[k] for k in names]);expected_q=np.asarray([self.q[k] for k in names])
            norms=np.linalg.norm(actual[:,3:],axis=1)
            if not np.isfinite(actual).all() or norms.min()<.9:
                raise FloatingPointError('Invalid post-exposure tensor transform')
            position_error=float(np.linalg.norm(actual[:,:3]-expected_p,axis=1).max())
            a=actual[:,3:]/norms[:,None]
            b=expected_q/np.linalg.norm(expected_q,axis=1)[:,None]
            dq=np.minimum(np.linalg.norm(a-b,axis=1),np.linalg.norm(a+b,axis=1)).max()
            angular_error=float(4*np.arcsin(np.clip(dq*.5,0,1)))
            names=('base','front_strap3','loaf_top','door')
        for k in names:
            result=self.eng.get_rigidbody_transformation(path(k))
            if not result.get('ret_val'):raise RuntimeError('Missing native readback '+k)
            position=np.asarray(result['position'],float)
            qa=np.asarray(result['rotation'],float);qb=self.q[k]
            if not np.isfinite(position).all() or not np.isfinite(qa).all() or np.linalg.norm(qa)<.9:
                raise FloatingPointError('Invalid post-exposure native transform '+k)
            position_error=max(position_error,float(np.linalg.norm(position-self.p[k])))
            qa=qa/np.linalg.norm(qa);qb=qb/np.linalg.norm(qb)
            diff=min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb))
            angular_error=max(angular_error,float(4*np.arcsin(min(1.,diff*.5))))
        return position_error,angular_error
    def force(self,k,f,point,cap,source):
        f=np.asarray(f,dtype=float);f*=min(1.,cap/max(1e-10,np.linalg.norm(f)))
        self.loads.append([source,k,point.tolist(),f.tolist(),cap])
        return f
    def apply_loads(self,hold=False):
        if hold:
            # Cache conversions only within the current textile exchange.
            # Reissue every point load and torque in the original order.
            self.held_forces=[(self.sid,self.ids[k],self.F3(*f),self.F3(*p),'Force')
                              for _,k,p,f,_ in self.loads]
            self.held_torques=[]
            for k,parent,couple in zip(self.crease_keys,self.crease_parents,self.crease_couples):
                self.held_torques.append((self.sid,self.ids[k],self.F3(*couple)))
                self.held_torques.append((self.sid,self.ids[parent],self.F3(*(-couple))))
            self.reapply_loads()
            return
        for _,k,point,force,_ in self.loads:
            self.sim.apply_force_at_pos(self.sid,self.ids[k],self.F3(*force),self.F3(*point),'Force')
        for k,parent,couple in zip(self.crease_keys,self.crease_parents,self.crease_couples):
            self.sim.apply_torque(self.sid,self.ids[k],self.F3(*couple))
            self.sim.apply_torque(self.sid,self.ids[parent],self.F3(*(-couple)))
    def reapply_loads(self):
        apply=self.sim.apply_force_at_pos
        torque=self.sim.apply_torque
        for args in self.held_forces:apply(*args)
        for args in self.held_torques:torque(*args)
    def drive(self,k,target,m,cap,source,speed=.72):
        delta=target-self.p[k]
        vel=delta*8.;vel*=min(1.,speed/max(1e-9,np.linalg.norm(vel)))
        f=m*(23*(vel-self.v[k])+[0,0,9.81])
        if k=='loaf':
            frame=Rotation.from_quat(self.q[k])
            upper=Rotation.from_quat(self.q['loaf_top']);normal=frame.as_matrix()[:,2]
            center=(self.mass_kg[k]*(self.p[k]+frame.apply(self.local_com[k]))+self.mass_kg['loaf_top']*(self.p['loaf_top']+upper.apply(self.local_com['loaf_top'])))/m
            local=frame.inv().apply(center-self.p[k])
            axial=float(f@normal);shear=f-axial*normal
            pressure=2.2
            available=2*pressure+abs(axial)
            shear*=min(1.,.58*available/max(1e-10,np.linalg.norm(shear)))
            bottom_share=(pressure+max(0.,axial))/available
            # Supports lie on the actual flat underside of the lower hull.
            # A downward command enters through the upper crown.
            local[2]=0.;center=self.p[k]+frame.apply(local);arm=frame.apply([.060,0,0])
            lift=(bottom_share*shear+max(0.,axial)*normal)*.5
            total=self.force(k,lift,center+arm,cap/2,source)+self.force(k,lift,center-arm,cap/2,source)
            guide=((1-bottom_share)*shear+min(0.,axial)*normal)*.5
            for x in (-.027,.027):
                top=self.p['loaf_top']+upper.apply([x,0,.033])
                total+=self.force('loaf_top',guide,top,cap/2,'palm guidance')
            return total
        return self.force(k,f,self.p[k],cap,source)
    def press_loaf(self,load,opposed):
        lower=Rotation.from_quat(self.q['loaf']);upper=Rotation.from_quat(self.q['loaf_top'])
        normal=lower.as_matrix()[:,2]
        for x in (-.027,.027):
            crest=self.p['loaf_top']+upper.apply([x,0,.033])
            self.force('loaf_top',-.5*load*normal,crest,.5*load,'palm pressure')
            if opposed:
                sole=self.p['loaf']+lower.apply([x,0,0])
                self.force('loaf',.5*load*normal,sole,.5*load,'lower grip')
    def grip_produce(self,k,target):
        # Opposed finger pads press the two measured shoulders. Tangential lift
        # is bounded by the friction available from their actual normal loads.
        frame=Rotation.from_quat(self.q[k])
        axis=frame.as_matrix()[:,1]
        delta=(target-self.p[k])*8.
        velocity=delta*min(1.,.72/max(1e-9,np.linalg.norm(delta)))
        desired=self.mass_kg[k]*(23*(velocity-self.v[k])+[0,0,9.81])
        axial=float(desired@axis);tangent=desired-axial*axis
        shear=np.linalg.norm(tangent)
        friction=.57 if k in TOMATOES else .48
        limit=2.6 if k in TOMATOES else 1.6
        preload=np.clip(shear/(2*friction)+.13,.32,limit)
        loads=np.clip([preload+axial*.5,preload-axial*.5],0,limit)
        total=float(loads.sum())
        traction=tangent*min(1.,friction*total/max(1e-8,shear))
        stiffness=1220. if k in TOMATOES else 68000.
        depths=self.pad_depth[k]
        depths+=(loads/stiffness-depths)*(1.-math.exp(-self.dt/.035))
        sites=self.pad_sites[k].copy()
        sites[:,1]+=[depths[0],-depths[1]]
        contact_points=frame.apply(sites)+self.p[k]
        for i,sign in ((0,1.),(1,-1.)):
            f=sign*axis*loads[i]+traction*(loads[i]/max(total,1e-9))
            self.force(k,f,contact_points[i],limit*math.sqrt(1+friction**2),'finger pad')
        if self.case=='hidden' and k in TOMATOES:
            # Turn the broad, recessed stem end down during the free transfer.
            # A bare side balances on a much narrower patch and rolls away.
            # Give the existing roll/twist brake a target rate. Leave the
            # translation and normal preload unchanged. The two existing
            # friction budgets also have to absorb the pad traction moment.
            remaining=loads*(friction-np.linalg.norm(traction)/max(total,1e-9))
            inertia=.4*self.mass_kg[k]*.029**2
            center=self.p[k]+frame.apply(self.local_com[k])
            skew=np.cross((loads@contact_points)/max(total,1.e-9)-center,traction)
            desired_rate=np.zeros(3)
            if self.p[k][2]>BASE[2]+.155 or self.leg>0:
                stem=frame.as_matrix()[:,2]
                axis_turn=np.cross(stem,[0.,0.,-1.])
                sine=np.linalg.norm(axis_turn)
                if sine<1.e-6 and stem[2]>0.:
                    axis_turn=frame.as_matrix()[:,0]
                else:axis_turn/=max(sine,1.e-9)
                desired_rate=axis_turn*min(5.0,5.5*math.atan2(sine,-stem[2]))
            moment=inertia*(1-math.exp(-self.dt/.080))/self.dt*(desired_rate-self.omega[k])-skew
            span=contact_points[1]-contact_points[0];unit=span/np.linalg.norm(span)
            pair=np.cross(moment,span)/(span@span)
            magnitude=np.linalg.norm(pair)
            pair*=min(1.,max(0.,remaining.min())/max(1e-10,magnitude))
            for i,sign in enumerate((-1.,1.)):
                self.force(k,sign*pair,contact_points[i],limit*friction,'finger roll restraint')
            remaining=np.maximum(0.,remaining-np.linalg.norm(pair))
            tangent=frame.as_matrix()[:,0];tangent-=unit*(tangent@unit);tangent/=np.linalg.norm(tangent)
            direction=np.cross(unit,tangent);twist=float(unit@moment)*.5
            for center,depth,budget in zip(contact_points,depths,remaining):
                radius=np.clip(math.sqrt(.029*depth),.0005,.005)
                shear=np.clip(twist/(2*radius),-.5*budget,.5*budget)*direction
                self.force(k,shear,center+tangent*radius,limit*friction*.5,'finger twist restraint')
                self.force(k,-shear,center-tangent*radius,limit*friction*.5,'finger twist restraint')
        self.grip_contact[k]=dict(normal_N=loads.tolist(),friction=friction,
            tangent_N=traction.tolist(),depth_m=depths.tolist(),points_m=contact_points.tolist())
    def rolling_resistance(self):
        for (k,vessel),(impulse,point_sum,normal_sum) in self.rolling_patches.items():
            point=point_sum/impulse;normal=normal_sum/max(1e-12,np.linalg.norm(normal_sum))
            relative=self.omega[k]-self.omega[vessel] if vessel in self.omega else self.omega[k]
            spin=relative-normal*(relative@normal);speed=np.linalg.norm(spin)
            if speed<1e-5:continue
            normal_load=impulse/self.rolling_patch_dt
            radius=np.clip(math.sqrt(.029*normal_load/1220.),.0006,.005)
            # Ripe pulp shifts the normal pressure forward within its contact
            # patch. The resisting couple dissipates rolling work on the oak or bowl.
            moment=min(normal_load*min(.0013,radius*.33),.4*self.mass_kg[k]*.029**2*speed/self.dt)
            torque=-spin*moment/speed
            arm=np.cross(normal,torque);arm*=radius/max(1e-12,np.linalg.norm(arm))
            f=normal*moment/(2*radius)
            for body,sign in ((k,1.),(vessel,-1.)):
                if body not in self.ids:continue
                self.force(body,sign*f,point+arm,2.,'rolling pulp')
                self.force(body,-sign*f,point-arm,2.,'rolling pulp')
    def containment(self):
        base=Rotation.from_quat(self.q['base']).inv()
        corners=np.array([[-DX,-DY],[DX,-DY],[DX,DY],[-DX,DY]])
        if not hasattr(self,'corner_names'):
            seq=[(('front' if sy<0 else 'back'),(sx*DX,0,BAND/2),('left' if sx<0 else 'right'),(0,sy*DY,BAND/2)) for sx,sy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
            self.corner_names=[v+str(lev) for lev in (0,1) for a,_,b,_ in seq for v in (a,b)]
            self.corner_offsets=np.array([v for lev in (0,1) for _,a,_,b in seq for v in (a,b)])
        q=Rotation.from_quat([self.q[k] for k in self.corner_names])
        joints=q.apply(self.corner_offsets)+[self.p[k] for k in self.corner_names]
        levels=base.apply(joints-self.p['base']).reshape(2,4,2,3).mean(axis=2)
        rings=np.concatenate((np.c_[corners,np.zeros(4)][None],levels))
        pts=base.apply(np.asarray([self.p[k] for k in FOOD])-self.p['base'])
        z=pts[:,2];zmid=max(.003,rings[1,:,2].mean());ztop=max(zmid+.001,rings[2,:,2].mean())
        j=(z>zmid).astype(int)
        f=np.clip((z-j*zmid)/np.where(j,ztop-zmid,zmid),0,1)[:,None,None]
        ring=(1-f)*rings[j,:,:2]+f*rings[j+1,:,:2]
        edge=np.roll(ring,-1,axis=1)-ring
        d=pts[:,None,:2]-ring
        sides=edge[:,:,0]*d[:,:,1]-edge[:,:,1]*d[:,:,0]
        self.inside=dict(zip(FOOD,(sides.min(axis=1)>=-.00012)&(z>=-.006)&(z<=ztop+.002)))
    def in_bag(self,k):
        return self.inside[k]
    def bagmass(self):
        return sum(self.mass_kg[k]*1000 for k in FOOD if self.in_bag(k))
    def angle(self):
        q=self.q['door'];return (math.degrees(2*math.atan2(q[2],q[3]))-90+180)%360-180
    def seal_gap(self):
        # Both ends and midpoint of each actual rail. Measure from the panel
        # backing to the mating face, conservatively including the rubber bulb.
        world=Rotation.from_quat(self.q['door']).apply(self.gasket_local)+self.p['door']
        return max(0.,float(np.max(world[:,0])-GASKET_FACE_X))*1000
    def seal_forces(self):
        self.gasket_contacts=[]
        frame=Rotation.from_quat(self.q['door'])
        # Local -Y is the frame normal at closure. Outside the mating angle
        # the gasket has no facing metal surface to compress against.
        if -frame.as_matrix()[0,1]<.94:return
        arm=frame.apply(self.gasket_local);points=arm+self.p['door']
        delta=points-self.gasket_frame
        speeds=self.v['door']+np.cross(self.omega['door'],arm)
        for i,point in enumerate(points):
            gap=delta[i,0]
            if gap>.016 or max(abs(delta[i,1:]))>.012:continue
            w=self.gasket_weights[i]
            pressure=max(0.,GASKET_BULB-gap)
            magnetic=4.5*w*math.exp(-(max(0.,gap)/.0042)**2)
            load=min(12.*w,max(0.,w*(4400.*pressure-3.1*speeds[i,0]))) if pressure else 0.
            if magnetic>1e-7:self.force('door',[-magnetic,0.,0.],point,4.5*w,'seal magnet')
            if load>0:self.force('door',[load,0.,0.],point,12.*w,'gasket compression')
            self.gasket_contacts.append([i,point.tolist(),self.gasket_frame[i].tolist(),float(gap),
                                         float(pressure),float(load),float(magnetic)])
    def compression(self):
        sep=self.axes['loaf'][:,2]@(self.p['loaf_top']-self.p['loaf'])
        return max(0.,(.046-sep)/.079*100)
    def local_fabric_corners(self):
        signs=np.array([(x,y,z) for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        corners=[]
        for k in self.fabric_keys:
            if 'strap' in k:
                i=int(k[-1])
                curve=[(-.085,0),(-.079,.035),(-.059,.072),(-.028,.093),(.027,.096),(.055,.077),(.075,.045),(.084,0)]
                delta=(np.array(curve[i+1])-curve[i])*.5
                along=np.array([delta[0],0.,delta[1]])
                normal=np.array([delta[1],0.,-delta[0]])*.006/np.linalg.norm(delta)
                corners.append(signs@np.array([along,[0.,.0013,0.],normal]))
            elif k in ('base','base_leaf'):
                center=(0.,-DY/2 if k=='base' else DY/2,0.)
                corners.append(signs*[DX,DY/2,.003]+center)
            else:
                half=(DX,.0025,BAND/2) if k.startswith(('front','back')) else (.001,.0045,BAND/2)
                corners.append(signs*half)
        return np.asarray(corners)
    def fabric_bounds(self):
        if self._fabric_bounds is None:
            rotation=np.asarray([self.axes[k] for k in self.fabric_keys])
            pts=np.einsum('nij,nkj->nki',rotation,self.fabric_corners)+np.array([self.p[k] for k in self.fabric_keys])[:,None,:]
            skin=self.fabric.positions(self.p,self.q,self.steps)
            cover=self.binding.points(self.p['base'],self.axes['base'],self.floor_angle())
            all_pts=np.concatenate([pts.reshape(-1,3),skin,cover]+[p['xyz'] for p in self.gussets.panels])
            self._fabric_bounds=all_pts.min(0),all_pts.max(0)
        return self._fabric_bounds
    def topheight(self):
        low,high=self.fabric_bounds()
        return (high[2]-low[2])*1000
    def floor_angle(self):
        if self._floor_angle is None:
            rel=(Rotation.from_quat(self.q['base']).inv()*Rotation.from_quat(self.q['base_leaf'])).as_quat()
            self._floor_angle=(math.degrees(2*math.atan2(rel[0],rel[3]))+180)%360-180
        return self._floor_angle
    def zones(self):
        if self._zones is not None:return self._zones
        z={}
        for k in (*EGGS,*TOMATOES,'loaf'):
            pt=self.p[k];z[k]='air'
            if self.in_bag(k):z[k]='bag';continue
            if k in EGGS:
                for i,c in enumerate(SOCKETS):
                    if (k,'socket%d'%i) in self.touch and c[2]+.010<pt[2]<c[2]+.054 and (pt[0]-c[0])**2+(pt[1]-c[1])**2<.021**2:z[k]='socket_%d'%i
            if k in TOMATOES and np.linalg.norm(pt[:2]-self.p['bowl'][:2])<.105 and abs(pt[2]-self.p['bowl'][2])<.083 and (k,'bowl') in self.touch:z[k]='tomato_bowl'
            if k not in EGGS and np.all(abs(pt[:2]-BIN[:2])<(.133,.078)) and (k,'bread_bin') in self.floor_support:z[k]='bread_bin'
        low,high=self.fabric_bounds();center=np.array(SLOT[:2]);inner=np.array([.168,.117])
        stored=np.all(low[:2]>=center-inner-.001) and np.all(high[:2]<=center+inner+.001)
        on_bottom=abs(low[2]-(SLOT[2]+.012))<=.003
        z['bag_fabric']='bag_slot' if stored and on_bottom and any((k,'bag_slot') in self.floor_support for k in ('base','base_leaf')) else 'worktop'
        self._zones=z
        return z
    def values(self):
        a=abs(self.angle());tilt=math.degrees(math.acos(np.clip(self.axes['bowl'][2,2],-1,1)))
        on_table=sum(self.mass_kg[k]*1000 for k in FOOD if (k,'dining') in self.touch)
        if any((k,'dining') in self.touch for k in self.bag_links):on_table+=self.fabric_mass*1000
        return dict(bag_load_g=self.bagmass(),bag_opening_mm=1000*np.linalg.norm(self.p['front1'][:2]-self.p['back1'][:2]),rim_support_N=self.reaction,door_deg=a,gasket_gap_mm=self.seal_gap(),fold_height_mm=self.topheight(),floor_fold_deg=self.floor_angle(),egg_fractures=len(self.cracks),loaf_compression_pct=self.compression(),unsupported_extractions=self.unsupported,counter_load_g=on_table,bowl_tilt_deg=tilt)
    def row(self):
        return dict(pose={k:[*self.p[k],*self.q[k]] for k in KEYS},velocity_world=dict(zip(KEYS,self.velocity6.tolist())),T_C=self.temperatures,core_C=self.heat_core,phase=self.phase,zones=self.zones(),values=self.values(),fracture=self.fracture_geometry,work_J=self.totalwork,gusset_boundary_J=self.gusset_work)
    def transition(self,phase):
        self.phase=phase;self.age=0.;self.dwell=0
        if phase=='inspect':self.inspection.clear()
    def command(self):
        if self.phase=='support' and self.hold>=.15:
            self.transition(self.case if self.case in ('whole','loaded') else 'unload')
        return self.phase
    def intent(self,cmd):
        plan={'operation':cmd,'substeps':self.substeps,'interval_s':self.substeps*self.dt}
        if cmd=='unload' and self.item<len(self.order):
            k=self.order[self.item];plan.update(actor=k,leg=self.leg,target_m=self.target(k).tolist())
        if cmd=='settle_piece':plan.update(released=self.release_key)
        if cmd=='close':plan.update(actor='door',target_deg=0.,torque_limit_Nm=15.)
        if cmd in ('stow','whole'):plan.update(actor='base',leg=self.stowleg)
        return plan
    def bend_seams(self):
        parent=Rotation.from_quat([self.q[k] for k in self.crease_parents])
        child=Rotation.from_quat([self.q[k] for k in self.crease_keys])
        joint=(parent.inv()*child).as_quat()
        indices=np.arange(len(self.crease_keys))
        angle=2*np.arctan2(joint[indices,self.crease_axes],joint[:,3])
        angle=(angle+math.pi)%(2*math.pi)-math.pi
        change=(angle-self.crease_prev+math.pi)%(2*math.pi)-math.pi
        speed=change/self.dt
        elastic=angle-self.crease_rest
        # Permanent bending of the sewn fold only progresses past its elastic range.
        yield_angle=.23
        set_change=elastic-np.clip(elastic,-yield_angle,yield_angle)
        self.crease_rest+=set_change
        yield_moment=self.crease_modulus*yield_angle
        self.crease_energy+=float(yield_moment@np.abs(set_change))
        moment=np.clip(-self.crease_modulus*(angle-self.crease_rest)-.00020*speed,-.015,.015)
        axis=parent.as_matrix()[indices,:,self.crease_axes]
        self.crease_couples=axis*moment[:,None]
        self.crease_prev=angle
        self.crease_sample=dict(links=self.crease_keys,parents=self.crease_parents,
            axis_world=axis.tolist(),angle_rad=angle.tolist(),rest_rad=self.crease_rest.tolist(),
            torque_Nm=moment.tolist(),limit_Nm=.015,dt_s=self.dt,
            preceding_work_J=(self.crease_prev_moment*change).tolist(),plastic_dissipation_J=self.crease_energy)
        self.crease_prev_moment=moment
    def pre(self,cmd):
        self.loads=[];self.handle_force=0.
        self.grip_contact={}
        for k in self.pad_depth:
            if cmd!='unload' or self.item>=len(self.order) or k!=self.order[self.item]:
                self.pad_depth[k]*=math.exp(-self.dt/.095)
        self.prev_vel=self.v.copy();self.prev_omega=self.omega.copy();self.prev_p=self.p.copy()
        self.bend_seams()
        self.gussets.apply(self)
        self._fabric_bounds=None;self._zones=None
        self.seal_forces()
        self.rolling_resistance()
        if cmd in ('support','unload','settle_piece','inspect','close','press','show_crack'):
            for side in ('front','back'):
                k=side+'_strap3'
                target=self.first[k]+[0,0,.014]
                elastic=(42*(target-self.p[k])-.31*self.v[k])/(1+.31*self.dt/.014+42*self.dt**2/.014)
                elastic[2]+=.285+np.clip(1.10*(.375-self.loop_reaction[side]),-.15,.41)
                f=self.force(k,elastic,self.p[k],1.25,'handle support')
                self.handle_force+=f[2]
        if cmd=='unload' and self.item<len(self.order):
            k=self.order[self.item]
            goal=self.target(k)
            if not (self.case=='cracked' and k=='egg0' and self.leg==self.finalleg):
                m=self.mass_kg[k]+(self.mass_kg['loaf_top'] if k=='loaf' else 0)
                if k=='loaf':
                    # Parallel forces on two flanks distribute the opposition to the palm.
                    self.drive(k,goal,m,18,'underhand lift',.65)
                    self.press_loaf(2.2,opposed=True)
                    self.orient_loaf()
                else:self.grip_produce(k,goal)
        if cmd=='close':
            # Door pivot-to-pull vector is expressed in the door local frame.
            arm=Rotation.from_quat(self.q['door']).apply([-.743,-.094,.16])
            omega=math.radians(self.angle()-self.prev_angle)/self.dt
            tau=np.clip(-27*math.radians(self.angle())-10*omega,-15.,15.)
            tangent=np.array([-arm[1],arm[0],0]);force=tau*tangent/(tangent@tangent)
            self.force('door',force,self.p['door']+arm,23.,'door pull')
        if cmd=='press':
            self.press_loaf(23.,opposed=False)
        if cmd=='show_crack':
            k=self.damaged_egg
            self.grip_produce(k,self.shell_target)
            if self.p[k][2]>self.shell_target[2]-.025:
                frame=Rotation.from_quat(self.q[k])
                normal=frame.apply(self.crack_local[k]);normal/=np.linalg.norm(normal)
                sight=SHELL_EYE-self.p[k];sight/=np.linalg.norm(sight)
                torque=.0017*np.cross(normal,sight)-.00019*self.omega[k]
                # Apply a couple across two actual equatorial fingertips.
                axes=frame.as_matrix().T
                arm=axes[np.argmin(np.abs(axes@torque))]*.017
                perpendicular=torque-arm*(arm@torque)/(arm@arm)
                force=np.cross(perpendicular,arm)/(2*(arm@arm))
                self.force(k,force,self.p[k]+arm,.18,'turn damaged shell')
                self.force(k,-force,self.p[k]-arm,.18,'turn damaged shell')
        # A loaded near miss never engages the empty-bag press, even after
        # the carrying palms let go in the drawer.
        self.jig.before('whole' if self.case=='whole' and cmd=='released' else cmd)
        if cmd in ('whole','stow'):
            if cmd=='whole':self.carry(True)
            else:self.jig.transfer()
            if self.unloading_palms:
                if any((k,'bag_slot') in self.floor_support for k in self.fabric_keys):
                    self.palm_fraction=max(0.,self.palm_fraction-self.dt/.35)
                for load in self.loads:
                    if load[0] in ('hold loaded handle','tuck handle','creasing finger','fold floor edge',
                                   'carry fabric floor','distributed level','brace loaded crease'):
                        load[3]=[self.palm_fraction*f for f in load[3]]
        if cmd=='inspect_hidden':
            # Drop the handle support as well. Only contact and internal
            # material reactions may persist during this unpowered witness.
            passive={'sewn gusset','gusset contact','rolling pulp','seal magnet','gasket compression'}
            self.palm_fraction=float(any(src not in passive and np.linalg.norm(force)>0.
                                         for src,_,_,force,_ in self.loads))
        self.apply_loads(hold=cmd=='released' and self.case=='positive')
        return self.loads.copy()
    def orient_loaf(self):
        k='loaf'
        frame=Rotation.from_quat(self.q[k])
        error=frame.inv().as_rotvec()
        torque=np.array([.105,.20,.14])*error-np.array([.012,.027,.023])*self.omega[k]
        axis=frame.as_matrix()[:,0]
        parallel=axis*np.dot(torque,axis)
        for arm,moment in [(axis*.072,torque-parallel),(frame.as_matrix()[:,1]*.03,parallel)]:
            force=np.cross(moment,arm)/(2*np.dot(arm,arm))
            self.force(k,force,self.p[k]+arm,2.65,'opposed palm couple')
            self.force(k,-force,self.p[k]-arm,2.65,'opposed palm couple')
    def level(self,k,cap):
        rot=self.axes[k]
        center=self.p[k]+rot@np.array([0.,(-1 if k=='base' else 1)*DY*.5,-.003])
        for d in (0,1):
            arm=rot[:,d]*(.100 if d==0 else .042)
            diff=arm[2];f=np.array([0.,0.,np.clip(-28*diff-1.3*np.cross(self.omega[k],arm)[2],-cap,cap)])
            self.force(k,f,center+arm,cap,'distributed level');self.force(k,-f,center-arm,cap,'distributed level')
    def brace_spread_floor(self):
        axis=self.axes['base'][:,0]
        speed=axis@(self.omega['base_leaf']-self.omega['base'])
        torque=np.clip(-.80*math.radians(self.floor_angle())-.075*speed,-.32,.32)
        for k,sign in [('base',-1.),('base_leaf',1.)]:
            rotation=self.axes[k]
            arm=rotation[:,1]*(sign*.085);origin=self.p[k]+rotation@np.array([0.,sign*.006,-.003])
            force=np.cross(sign*axis*torque,arm)/(arm@arm)
            self.force(k,force,origin+arm,4.,'brace loaded crease')
            self.force(k,-force,origin,4.,'brace loaded crease')
    def loaded_palms(self):
        # Support under each loaded half at its actual centre of pressure. This
        # preserves the very different moments of the loaf and loose groceries.
        keys=[*self.fabric_keys,*[k for k in FOOD if self.in_bag(k)]]
        rot=np.asarray([self.axes[k] for k in keys])
        centers=np.einsum('nij,nj->ni',rot,[self.local_com[k] for k in keys])+[self.p[k] for k in keys]
        masses=np.asarray([self.mass_kg[k] for k in keys])
        for panel in self.gussets.panels:
            panel_mass=panel['mass'].sum()
            centers=np.vstack((centers,panel['mass']@panel['xyz']/panel_mass))
            masses=np.append(masses,panel_mass)
        self.loaded_center=(masses@centers)/masses.sum()
        local=(centers-self.p['base'])@self.axes['base']
        fractions=np.clip(.5+local[:,1]/.012,0.,1.)
        result=[]
        for k,weights,sign in [('base',1-fractions,-1.),('base_leaf',fractions,1.)]:
            weights=weights*masses;mass=float(weights.sum())
            if mass<1e-6:continue
            center=(weights@centers)/mass;frame=self.axes[k]
            uv=frame.T@(center-self.p[k]);uv[0]=np.clip(uv[0],-.136,.136)
            uv[1]=sign*np.clip(sign*uv[1],.009,.097);uv[2]=-.003
            result.append((k,mass/masses.sum(),self.p[k]+frame@uv))
        return result
    def balance_loaded_palms(self):
        # Handle support is offset from the cargo's COM. The rolling moment
        # grows as the cargo moves. Balance it across the original pairs of
        # palm pads, including horizontal shear for yaw. Net force stays zero.
        moment=np.zeros(3)
        for source,k,point,f,cap in self.loads:
            if source in ('hold loaded handle','carry fabric floor'):
                moment+=np.cross(point-self.loaded_center,f)
        keys=('base','base_leaf')
        angle=Rotation.from_quat([self.q[k] for k in keys]).as_rotvec().mean(axis=0)
        rate=.5*(self.omega['base']+self.omega['base_leaf'])
        # Use the mean for the parcel. Leave relative folding to the crease
        # brace and the passive seam. Resolve a half moment per floor leaf.
        torque=-moment-np.array([.88,1.12,1.10])*angle-np.array([.13,.18,.20])*rate
        for k,sign in zip(keys,(-1.,1.)):
            rot=self.axes[k]
            center=self.p[k]+rot@np.array([0.,sign*DY*.5,-.003])
            x,y,z=rot.T@torque*.5
            # The level pads already form 200 and 84 mm couples. Resolve
            # paired loads along those same spans, still limited to 2.3 N.
            for arm,f in ((rot[:,0]*.100,rot@[0.,z/.200,-y/.200]),
                          (rot[:,1]*.042,rot@[0.,0.,x/.084])):
                self.force(k,f,center+arm,2.3,'distributed level')
                self.force(k,-f,center-arm,2.3,'distributed level')
    def carry(self,whole):
        p=self.p['base'];slot=np.array(SLOT)
        if not whole:slot[1]+=DY*.5
        pts=[np.array(BASE)+[0,0,.20],slot+[0,0,.20],slot+[0,0,.012]]
        target=pts[self.stowleg]
        mass=self.fabric_mass+(self.bagmass()/1000 if whole else 0)
        if whole:
            self.brace_spread_floor()
            for side in SIDES[:2]:
                k=side+'_strap3'
                supported=sum(self.strap_mass[side+'_strap'+str(h)] for h in range(7))
                self.drive(k,p+self.axes['base']@self.anchors[k]+[0,0,.012],supported,2.,'hold loaded handle',.32)
                share=min(.14*mass*9.81,.22*max(0.,self.carry_force[2]))
                self.force(k,[0.,0.,share],self.p[k],2.0,'hold loaded handle')
                if self.stowleg==2:
                    # Seat each carrying loop on the inward side of its
                    # existing six-degree tab stop before letting go. The
                    # leaf support compensates the applied pad force. Both
                    # taper with palm_fraction and stay off after release.
                    seam=side+'1'
                    inward=(1 if side=='front' else -1)*self.axes[seam][:,1]
                    # The tab stands 4 mm outside the rim. Reach 5 mm
                    # inside the rim, using the measured moving seam frame.
                    gap=float(inward@(self.p[k]-self.p[seam]))
                    speed=float(inward@(self.v[k]-self.v[seam]))
                    push=36.*(.005-gap)-.63*speed
                    self.force(k,inward*push,self.p[k],.39,'hold loaded handle')
        wanted=(target-p)*4.
        wanted*=min(1.,.32/max(1e-8,np.linalg.norm(wanted)))
        self.carry_velocity+=(self.v['base']-self.carry_velocity)*(1.-math.exp(-self.dt/.090))
        accel=np.clip(9.*(wanted-self.carry_velocity),[-1.15,-1.15,-2.0],[1.15,1.15,2.0])
        # The supporting palm carries the remainder of the load after the
        # simultaneously applied hold and crease forces on this very parcel.
        outer=np.zeros(3)
        for source,k,point,f,cap in self.loads:
            if source in ('hold loaded handle','tuck handle','creasing finger','fold floor edge'):outer+=f
        lift=mass*(accel+[0.,0.,9.81])-outer
        # The underhand support takes up the load progressively while native
        # contact moves from the tabletop onto the two supporting palms.
        if self.previous_carried_mass is not None and mass<self.previous_carried_mass:
            self.carry_force[2]=max(0.,self.carry_force[2]-(self.previous_carried_mass-mass)*9.81)
        self.previous_carried_mass=mass
        diff=lift-self.carry_force
        self.carry_force+=diff*min(1.,(7.5 if whole else 3.5)*self.dt/max(1e-8,np.linalg.norm(diff)))
        palms=self.loaded_palms() if whole else [(k,.5,self.p[k]+Rotation.from_quat(self.q[k]).apply([0,sgn*DY*.5,-.003]))
                                                  for k,sgn in [('base',-1),('base_leaf',1)]]
        for k,fraction,point in palms:
            self.force(k,self.carry_force*fraction,point,12.,'carry fabric floor')
        if whole:self.balance_loaded_palms()
        else:self.level('base',2.3)
        self.carry_target=target
    def target(self,k):
        start=self.pickup.setdefault(k,self.p[k].copy());dest=np.array(BIN if k=='loaf' else BOWL if k in TOMATOES else SOCKETS[EGGS.index(k)])
        if k=='loaf':
            if self.case=='hidden':dest=np.array(BIN)+[0.,0.,.053]
            else:dest[2]+=.011
        elif k in TOMATOES:
            i=TOMATOES.index(k)
            if self.case=='hidden':
                x,y=((-0.064,0.),(0.,-.030),(0.,.030),(.064,0.))[i]
                dest=np.array(BIN)+[x,y,.033]
            else:dest+=np.array([.041 if i%2 else -.036,.037 if i//2 else -.035,.036])
        else:dest[2]+=.023
        route=[start+[0,0,.25]]
        if k in EGGS:
            route.extend([np.array([-.98,dest[1],.92]),np.array([dest[0],dest[1],1.10 if self.case=='cracked' and k=='egg0' else .92])])
        else:route.append(dest+[0,0,.17])
        if k in EGGS and start[0]<-1.26:
            route=[np.array([start[0],start[1],.925]),np.array([dest[0],dest[1],.925])]
        route.append(dest)
        self.finalleg=len(route)-1
        return route[self.leg]
    def static_sockets(self):
        # Sleeping actors do not emit CONTACT_PERSISTS. Carry forward only
        # the last real contact with this fixed cup while the solver reports
        # sleep AND the shell transform remains identical. Never invent an
        # impulse, force, or acoustic event. A wake requires fresh contact.
        self.sleeping_pairs={}
        for k,cup in self.sockets.items():
            if (k,cup) in self.touch:
                self.socket_support[k]=(self.steps,self.p[k],self.q[k])
            elif k in self.socket_support:
                step,xyz,quat=self.socket_support[k]
                if (self.sim.is_sleeping(self.sid,self.ids[k])
                    and np.array_equal(xyz,self.p[k]) and np.array_equal(quat,self.q[k])):
                    self.touch.update(((k,cup),(cup,k)))
                    self.sleeping_pairs[k]=step
                else:
                    del self.socket_support[k]
    def post(self,loads,boundary,intermediate=()):
        strap_mass=self.strap_mass
        self.prev_angle=self.angle();self.refresh();self.steps+=1;self.age+=self.dt
        self.gussets.fetch(self,self.dt)
        self.containment()
        contacts=self.meter.read()
        applied={'front':0.,'back':0.}
        for _,k,_,f,_ in loads:
            if k in strap_mass:applied[self.loop_side[k]]+=f[2]
        self.handle_force=sum(applied.values())
        seam={s:force-self.loop_weight[s] for s,force in applied.items()}
        for k,m in strap_mass.items():
            seam[self.loop_side[k]]-=m*(self.v[k][2]-self.prev_vel[k][2])/self.dt
        self.floor_N=0.
        for _,_,c,d,_,_,J,_ in contacts:
            colliders=(c,d)
            if colliders not in self.contact_pairs:
                pair=owner(c),owner(d)
                ca,cb=pair
                seam_sign=int(ca in strap_mass and cb not in self.bag_links)-int(cb in strap_mass and ca not in self.bag_links)
                floor_sign=int(ca in ('base','base_leaf') and cb=='dining')-int(cb in ('base','base_leaf') and ca=='dining')
                self.contact_pairs[colliders]=(pair,pair[::-1],tuple(sorted(colliders)),tuple(sorted(pair)),seam_sign,floor_sign)
            info=self.contact_pairs[colliders]
            if info[4]:
                link=info[0][0 if info[4]>0 else 1]
                seam[self.loop_side[link]]+=info[4]*J[2]/self.dt
            self.floor_N+=info[5]*J[2]/self.dt
        self.seam_raw=float(sum(seam.values()))
        response=1-math.exp(-self.dt/.025)
        self.reaction+=(max(0.,self.seam_raw)-self.reaction)*response
        for side,force in seam.items():
            self.loop_reaction[side]+=(max(0.,force)-self.loop_reaction[side])*response
        cloth_work=self.jig.after()
        handled=set();source_work={}
        for source,k,p,f,cap in loads:
            if source in ('finger pad','underhand lift','palm pressure','lower grip'):handled.add(k)
            x,y,z=self.p[k];ax,ay,az=p[0]-x,p[1]-y,p[2]-z
            wx,wy,wz=self.omega[k];vx,vy,vz=self.v[k]
            work=(f[0]*(vx+wy*az-wz*ay)+f[1]*(vy+wz*ax-wx*az)+f[2]*(vz+wx*ay-wy*ax))*self.dt
            source_work[source]=source_work.get(source,0.)+work
            if source in ('sewn gusset','gusset contact'):
                self.gusset_work+=work
                if source=='gusset contact' and k in FOOD:cloth_work+=max(0.,-work)
            else:self.totalwork+=work
            if source in ('handle support','hold loaded handle','tuck handle','creasing finger','fold floor edge','carry fabric floor'):
                cloth_work+=abs(work)
                self.temperatures[k]+=(31.-self.temperatures[k])*min(2.,np.linalg.norm(f))*.025*self.dt
        for k in self.anchors:self.temperatures[k]+=(21.-self.temperatures[k])*self.dt/110
        self.fabric.surface_means(self.temperatures)
        if self.phase=='support':
            self.hold=self.hold+self.dt if self.reaction>=.2 and self.bagmass()>=500 else 0.
        self.touch=set();self.floor_support=set();self.rolling_patches={};self.rolling_patch_dt=self.dt;slot_force=0.
        acoustic={};shell_hits={};vessel_impulses={};shell_breaks=[]
        for source,k,point,force,_ in loads:
            if source=='gusset contact' and k in EGGS:
                impulse=float(np.linalg.norm(force))*self.dt
                hit=shell_hits.setdefault((k,(k,'canvas')),[0.,np.zeros(3)])
                hit[0]+=impulse;hit[1]+=np.asarray(point)*impulse
        for k in TOMATOES:self.indent[k]*=math.exp(-self.dt/.10)
        for a,b,c,d,p,n,imp,gap in contacts:
            pair,reverse,key,bodies,_,_=self.contact_pairs[c,d]
            self.touch.add(pair);self.touch.add(reverse)
            if abs(n[2])>.7 and abs(imp[2])>1e-6:
                for collider,other in ((c,pair[1]),(d,pair[0])):
                    floor=self.compartment_floors.get(collider)
                    if floor and abs(p[2]-floor[1])<=.0015:
                        self.floor_support.add((other,floor[0]))
                        if floor[0]=='bag_slot' and other in self.bag_links:slot_force+=abs(imp[2])/self.dt
            strength=math.sqrt(imp[0]**2+imp[1]**2+imp[2]**2)
            for food,vessel in (pair,reverse):
                if vessel in self.vessel_capacity and food in FOOD:
                    key_heat=(food,vessel)
                    vessel_impulses[key_heat]=vessel_impulses.get(key_heat,0.)+strength
                    if food in TOMATOES:
                        normal=np.asarray(n)*np.sign(n[2]);load=abs(np.dot(imp,normal))
                        if load>1e-7:
                            patch=self.rolling_patches.setdefault(key_heat,[0.,np.zeros(3),np.zeros(3)])
                            patch[0]+=load;patch[1]+=load*np.asarray(p);patch[2]+=load*normal
            if strength>.00015:
                if key not in acoustic:
                    speed=0.
                    for sign,name in zip((1,-1),pair):
                        if name not in self.prev_vel:continue
                        wx,wy,wz=self.prev_omega[name];x,y,z=self.prev_p[name]
                        ax,ay,az=p[0]-x,p[1]-y,p[2]-z
                        vx,vy,vz=self.prev_vel[name]
                        speed+=sign*((vx+wy*az-wz*ay)*n[0]+(vy+wz*ax-wx*az)*n[1]+(vz+wx*ay-wy*ax)*n[2])
                    acoustic[key]=[0.,max(0.,-float(speed)),float(p[0])]
                acoustic[key][0]+=strength
            for k in pair:
                if k in EGGS:
                    hit=shell_hits.get((k,bodies))
                    if hit is None:hit=shell_hits[k,bodies]=[0.,np.zeros(3)]
                    hit[0]+=strength
                    if k not in self.cracks and strength:
                        weighted=hit[1]
                        weighted[0]+=p[0]*strength;weighted[1]+=p[1]*strength;weighted[2]+=p[2]*strength
                if k in TOMATOES and strength*(1+len(intermediate))>.001:
                    radial=np.array(p)-self.p[k];radial/=max(1e-9,np.linalg.norm(radial))
                    delta=max(0.,-gap,strength*(1+len(intermediate))/(self.dt*1220.))
                    self.indent[k]=(self.axes[k].T@radial)*min(.0035,delta)
        self.static_sockets()
        self.slot_normal+=(slot_force-self.slot_normal)*(1.-math.exp(-self.dt/.045))
        for (k,pair),(impulse,weighted) in shell_hits.items():
            if impulse>.078 and k not in self.cracks:
                self.cracks.add(k)
                self.shell_impacts[k]={'bodies':list(pair),'impulse_Ns':impulse,'native_step':self.steps}
                self.fracture_energy[k]=.036*impulse**2/(2*self.mass_kg[k])
                self.crack_local[k]=Rotation.from_quat(self.q[k]).inv().apply(weighted/impulse-self.p[k])
                shell_breaks.append([k,self.fracture_energy[k],(weighted/impulse).tolist()])
        if boundary and self.phase=='unload' and self.item<len(self.order):
            k=self.order[self.item]
            goal=self.target(k)
            final=self.leg==self.finalleg
            receiver='socket%d'%EGGS.index(k) if k in EGGS else 'bread_bin' if k=='loaf' or self.case=='hidden' else 'bowl'
            touched=(k,receiver) in self.touch
            if k=='loaf' and self.case=='hidden':touched=any((k,t) in self.touch for t in TOMATOES)
            reached=np.linalg.norm(self.p[k]-goal)<(.006 if final else .013)
            if reached and self.case=='hidden' and k in TOMATOES and self.leg==1:
                # Stay supported in free space until the broad end is down.
                reached=self.axes[k][2,2]<-math.cos(math.radians(3.)) and np.linalg.norm(self.omega[k])<.45
            seated=final and touched and np.linalg.norm(self.p[k][:2]-goal[:2])<.018
            if seated and self.case=='hidden' and k in TOMATOES:
                seated=np.linalg.norm(self.p[k][:2]-goal[:2])<.004 and np.linalg.norm(self.v[k])<.020 and np.linalg.norm(self.omega[k])<.8
            if (not final and reached) or seated or (self.case=='cracked' and k in self.cracks):
                if self.leg==self.finalleg:
                    self.release_key=k;self.release_strain=self.compression() if k=='loaf' else 0.
                    self.transition('press' if self.case=='crushed' and k=='loaf' else 'settle_piece')
                else:self.leg+=1
        for vessel,C in self.vessel_capacity.items():
            self.temperatures[vessel]+=self.dt*.21*(21.-self.temperatures[vessel])/C
        for (k,vessel),impulse in vessel_impulses.items():
            conductance=(.30 if vessel=='bowl' else .12)*min(2.,math.sqrt(impulse/self.dt))
            heat=conductance*(self.temperatures[vessel]-self.temperatures[k])*self.dt
            self.temperatures[k]+=heat/self.skin_capacity[k]
            self.temperatures[vessel]-=heat/self.vessel_capacity[vessel]
        # Lumped refrigerator. The open aperture admits room air as a function
        # of the measured hinge angle. Heat exchanges appear on both finite bodies.
        T=self.temperatures
        opening=math.sin(min(math.pi/2,abs(math.radians(self.angle()))))
        end_air=T['fridge_air']
        room_heat=(.30+23.*opening)*(21.-end_air)*self.dt
        coil_heat=11.*(4.-end_air)*self.dt
        shelf_heat=2.4*(end_air-T['shelf'])*self.dt
        inner_air=2.0*(1.-opening)*(end_air-T['door'])*self.dt
        inner_room=2.0*opening*(21.-T['door'])*self.dt
        through_door=.52*(T['door_outer']-T['door'])*self.dt
        T['fridge_air']+=(room_heat+coil_heat-shelf_heat-inner_air)/610.
        T['shelf']+=shelf_heat/1800.
        T['door']+=(inner_air+inner_room+through_door)/1520.
        T['door_outer']+=(3.6*(21.-T['door_outer'])*self.dt-through_door)/1950.
        thickness=max(.012,.036-.5*self.compression()*.00079)
        q_crumb=.11*self.crumb_area/thickness*(self.heat_core['loaf_top']-self.heat_core['loaf'])*self.dt
        self.heat_core['loaf']+=q_crumb/self.core_capacity['loaf']
        self.heat_core['loaf_top']-=q_crumb/self.core_capacity['loaf_top']
        for k in FOOD:
            if not self.in_bag(k) and k not in self.ejected:
                self.ejected.add(k)
                if self.reaction<.2:self.unsupported+=1
            x,y,z=self.p[k]
            inside_fridge=-1.87<x<-1.235 and -2.423<y<-1.672 and .079<z<1.21
            air=end_air if inside_fridge else 21.
            cold=any((k,'socket%d'%i) in self.touch for i in range(6))
            surf=self.temperatures[k];core=self.heat_core[k]
            food_capacity=self.skin_capacity[k]
            core_heat=food_capacity*(core-surf)*self.dt/66.
            self.heat_core[k]-=core_heat/self.core_capacity[k]
            air_heat=food_capacity*(air-surf)*self.dt/135.
            seat_heat=food_capacity*(T['shelf']-surf)*self.dt*.028 if cold else 0.
            self.temperatures[k]+=(air_heat+seat_heat+core_heat)/food_capacity+self.dt*(31-surf)*(.012 if k in handled and k not in self.pad_T else 0)
            T['shelf']-=seat_heat/1800.
            if inside_fridge:T['fridge_air']-=air_heat/610.
            if k in self.pad_T:
                pads=self.pad_T[k]
                flow=(surf-pads)*.021*self.dt
                self.temperatures[k]-=float(flow.sum())/self.skin_capacity[k]
                if k in self.grip_contact:
                    normal=np.asarray(self.grip_contact[k]['normal_N'])
                    flow+=.036*np.sqrt(normal)*(31.-pads)*self.dt
                pads+=flow/.28
        if self.phase=='settle_piece':
            k=self.release_key
            goal='bread_bin' if k=='loaf' else 'tomato_bowl' if k in TOMATOES else 'socket_'+str(EGGS.index(k))
            if self.case=='hidden' and k in TOMATOES:goal='bread_bin'
            seated=self.zones()[k]==goal
            if seated and self.case=='hidden' and k in TOMATOES:
                seated=np.linalg.norm(self.p[k][:2]-self.target(k)[:2])<.007
            if k=='loaf' and self.case=='hidden':seated=any((k,t) in self.touch for t in TOMATOES)
            recovered=k!='loaf' or self.compression()<max(3.5,self.release_strain-1.25)
            stable=seated and recovered and np.linalg.norm(self.v[k])<.035
            self.dwell=self.dwell+self.dt if stable else 0.
            if boundary and self.dwell>=(.3 if k=='loaf' else .15):
                self.item+=1;self.leg=0;self.release_key=None
                if self.case=='hidden' and k=='loaf':self.transition('inspect_hidden')
                else:self.transition('inspect' if self.item==len(self.order) else 'unload')
            elif boundary and self.age>1.2 and not seated and self.retries.get(k,0)<2:
                self.retries[k]=self.retries.get(k,0)+1
                self.pickup[k]=self.p[k].copy();self.leg=0;self.transition('unload')
        if boundary and self.phase=='inspect' and self.age>=1.4:
            expected={k:'socket_'+str(i) for i,k in enumerate(EGGS)}
            expected.update({k:'tomato_bowl' for k in TOMATOES})
            expected['loaf']='bread_bin'
            zones=self.zones()
            missing=[k for k,dest in expected.items() if zones[k]!=dest]
            if not missing and self.bagmass()<=5 and {'bag','sockets'}<=self.inspection.keys():self.transition('close')
            elif missing:
                k=missing[0]
                if self.retries.get(k,0)<2:
                    self.retries[k]=self.retries.get(k,0)+1
                    self.order.append(k);self.pickup[k]=self.p[k].copy();self.leg=0
                    self.transition('unload')
        if self.phase=='close':
            self.dwell=self.dwell+self.dt if self.seal_gap()<=1.95 and abs(self.angle())<=2 else 0.
            if boundary and self.dwell>=.11:self.transition('fold')
        if self.phase=='fold':
            self.dwell=self.dwell+self.dt if self.jig.squeezed>=.10 and self.topheight()<44.7 and self.floor_angle()>150. else 0.
            if boundary and self.dwell>=.12:self.transition('stow')
        if boundary and self.phase in ('whole','stow') and hasattr(self,'carry_target'):
            aligned=np.linalg.norm(self.p['base']-self.carry_target)<(.008 if self.stowleg==2 else .017 if self.phase=='whole' else .006)
            if self.phase=='whole' and self.stowleg==1:
                # The loaded bag has only 12 mm clearance to either long
                # wall. Finish braking and squaring it before descending.
                aligned=(aligned and np.linalg.norm(self.p['base'][:2]-self.carry_target[:2])<.005
                         and np.linalg.norm(self.carry_velocity[:2])<.040
                         and abs(self.axes['base'][1,0])<.025)
            supported=self.stowleg<2 or any((k,'bag_slot') in self.floor_support for k in ('base','base_leaf'))
            if aligned and supported:
                if self.stowleg<2:self.stowleg+=1
                else:self.unloading_palms=True
        if self.unloading_palms and self.phase in ('whole','stow'):
            weight=9.81*(self.fabric_mass+(self.bagmass()*.001 if self.phase=='whole' else 0.))
            on_floor=self.palm_fraction==0. and self.slot_normal>.70*weight and self.zones()['bag_fabric']=='bag_slot'
            self.supported_release=self.supported_release+self.dt if on_floor else 0.
            if boundary and self.supported_release>=.10:self.transition('released')
        if self.phase=='released':
            v=self.values();zones=self.zones()
            correct=all(zones[k]=='socket_'+str(i) for i,k in enumerate(EGGS)) and all(zones[k]=='tomato_bowl' for k in TOMATOES) and zones['loaf']=='bread_bin' and zones['bag_fabric']=='bag_slot'
            velocities=np.stack((*intermediate,self.velocity6))
            speeds=np.linalg.norm(velocities[:,:,:3],axis=2)+self.speed_radii*np.linalg.norm(velocities[:,:,3:],axis=2)
            self.exchange_peak=speeds.max(axis=0)
            quiet=bool(np.all(self.exchange_peak<self.speed_limits)) and all(p['metrics'][3]<.045 for p in self.gussets.panels)
            stable=correct and quiet and v['gasket_gap_mm']<=2 and v['door_deg']<=2 and v['fold_height_mm']<=45 and self.floor_angle()>150. and v['bowl_tilt_deg']<=8 and v['counter_load_g']<=5 and v['bag_load_g']<=5 and not self.cracks and self.max_compression<=15 and self.unsupported==0
            self.dwell=self.dwell+self.dt if stable else 0.
            self.done=self.dwell>=1.0
            if self.case!='positive' and self.age>=1.1:
                self.done=False
        if self.case!='positive':
            if self.case=='cracked' and 'egg0' in self.cracks and self.damaged_egg is None and boundary and any(
                    name.startswith('socket') or name in ('tray','cold_storage') for name in self.shell_impacts['egg0']['bodies']):
                self.damaged_egg='egg0'
                self.shell_target=self.p[self.damaged_egg].copy()
                self.shell_target[2]=.918
                self.transition('show_crack')
            miss=self.failure_witness()
            if miss is not None:
                self.last_miss=miss
                self.neg_dwell+=self.dt
                self.negative_complete=self.neg_dwell>=1.
                if self.negative_complete:self.neg_witness=miss
            else:self.neg_dwell=0.
        self.max_compression=max(self.max_compression,self.compression())
        return dict(step=self.steps,dt_s=self.dt,sleeping_socket_pairs=self.sleeping_pairs,fold_press=self.jig.sample,contacts=contacts,loads=loads,source_work_J=source_work,finger_contacts=self.grip_contact,shell_breaks=shell_breaks,
            wall_contact=self.gussets.measures(),
            gasket_contacts=self.gasket_contacts,gasket_loading_J=max(0.,-source_work.get('gasket compression',0.)),
            slot_contact_N=slot_force,slot_filtered_N=self.slot_normal,hand_load_fraction=self.palm_fraction,
            handle_pad_N=applied,handle_to_rim_N=seam,
            creases=self.crease_sample,gussets={p['name']:{'xyz_m':p['xyz'].tolist(),'temperature_C':p['temperature'].tolist(),'stretch_contactN_penetrationM':p['metrics'][:3].tolist(),'max_node_speed_m_s':float(p['metrics'][3])} for p in self.gussets.panels},acoustic=[[c,d,*v] for (c,d),v in acoustic.items() if v[1]>.012],cloth_work_J=cloth_work,handle_z_N=self.handle_force,seam_z_N=self.seam_raw,table_normal_N=self.floor_N,cracks=sorted(self.cracks),crumb_pct=self.compression(),rim_N=self.reaction)
    def failure_witness(self):
        if self.phase=='loaded' and self.reaction<.05 and self.floor_N>0. and all(self.in_bag(k) for k in FOOD):
            return dict(left_loaded_g=self.bagmass(),counter_support_N=self.floor_N,
                        rim_reaction_N=self.reaction,zones=self.zones())
        if self.case=='cracked' and self.damaged_egg is not None and self.cracks=={'egg0'}:
            k=self.damaged_egg
            n=Rotation.from_quat(self.q[k]).apply(self.crack_local[k]);sight=SHELL_EYE-self.p[k]
            facing=float(n@sight/(np.linalg.norm(n)*np.linalg.norm(sight)))
            film=self.shell_view
            if facing>.65 and self.p[k][2]>self.shell_target[2]-.012 and k in self.fracture_geometry and film and film['visible_membrane_pixels']>=2 and self.steps-film['step']<=3*self.substeps:
                return {'fractured_shell':sorted(self.cracks),'impact':self.shell_impacts[k],
                        'surface_to_camera_cosine':facing,'shell_z_m':float(self.p[k][2]),'optical_fissure':film}
        if self.case=='crushed' and not self.cracks and self.phase=='press' and ('loaf','bread_bin') in self.floor_support and self.compression()>15:
            return {'loaf_strain_pct':self.compression(),'receiver':'bread_bin','loaded_body':'loaf_top'}
        if self.case=='whole' and not self.cracks and self.max_compression<=15 and self.phase=='released' and self.palm_fraction==0. and self.slot_normal>.70*9.81*(self.fabric_mass+self.bagmass()*.001) and self.zones()['bag_fabric']=='bag_slot' and all(self.in_bag(k) for k in FOOD):
            view=self.parcel_view
            if view and view['visible'] and self.steps-view['step']<=3*self.substeps:
                return {'stored_bag_load_g':self.bagmass(),'contained':list(FOOD),'visible_contents':view}
        if self.case=='hidden' and self.phase=='inspect_hidden' and self.palm_fraction==0. and not self.cracks and self.max_compression<=15 and self.hidden_view:
            local=Rotation.from_quat(self.q['loaf']).inv()
            rel={k:local.apply(self.p[k]-self.p['loaf']) for k in TOMATOES}
            under=[k for k,r in rel.items() if (r[0]/.105)**2+(r[1]/.04)**2<1. and -.084<r[2]<0]
            support=[k for k in TOMATOES if (k,'loaf') in self.touch]
            floor=all((k,'bread_bin') in self.floor_support for k in TOMATOES)
            covered=all(self.hidden_view['rays'][k]['bread_in_front'] for k in TOMATOES)
            if len(under)==4 and floor and support and covered and self.steps-self.hidden_view['step']<=3*self.substeps:
                return {'centres_under_bread':under,'bread_supported_by':support,'relative_m':{k:p.tolist() for k,p in rel.items()},'observed_rays':self.hidden_view}
        return None
    def surface(self):
        from pxr import Vt,Gf
        frame=Rotation.from_quat(self.q['door']);rubber=np.zeros(6)
        if -frame.as_matrix()[0,1]>=.94:
            delta=frame.apply(self.gasket_local)+self.p['door']-self.gasket_frame
            mating=np.max(np.abs(delta[:,1:]),axis=1)<=.012
            rubber[mating]=np.clip(GASKET_BULB-delta[mating,0],0.,GASKET_BULB)
        if not np.array_equal(rubber,self.published_gasket):
            for i,(g,rest) in enumerate(self.rubber):
                depth=np.interp(rest[:,2],GASKET_Z,rubber[3*i:3*i+3])
                points=rest.copy();points[:,1]-=depth*np.clip((rest[:,1]-GASKET_Y)/GASKET_BULB,0.,1.)
                g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype('f')))
            self.published_gasket=rubber
        self.fabric.update(self.p,self.q,self.temperatures,self.steps)
        self.gussets.display()
        self.binding.publish(self)
        strain=self.compression()*.01
        if self.last_strain is None or abs(strain-self.last_strain)>1.e-6:
            for g,rest,profile in self.loaf_layers:
                points=rest.copy();points[:,2]-=strain*profile
                g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype('f')))
            self.last_strain=strain
        for k,(g,rest) in self.skin_state.items():
            if k in TOMATOES:
                dent=self.indent[k];m=np.linalg.norm(dent)
                depths=self.pad_depth[k]
                if max(m,float(depths.max()))<1e-9:
                    points=rest
                else:
                    dot=rest@dent/(.029*max(m,1e-12))
                    points=rest-np.maximum(0,dot)[:,None]**5*dent
                    points[:,1]+=self.pad_normals[k]@np.array([depths[0],-depths[1]])
            elif k in self.crack_local:
                if k not in self.fracture_geometry:
                    from appearance import fissure
                    self.fracture_geometry[k]=fissure(g,rest,self.crack_local[k],self.fracture_energy[k])
                continue
            else:continue
            points=points.astype('f')
            if not np.array_equal(self.published_skin.get(k),points):
                g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
                self.published_skin[k]=points
                if k in self.scars:
                    scar,initial,ids,weights=self.scars[k]
                    shifted=initial+np.einsum('nij,ni->nj',(points-rest)[ids],weights)
                    scar.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(shifted.astype('f')))
    def camera(self):
        if self.phase in ('support','loaded'):return 'bag'
        if self.phase=='press':return 'crumb'
        if self.phase=='show_crack':return 'shell'
        if self.phase=='inspect_hidden':return 'bin_top'
        if self.phase=='settle_piece':
            if self.release_key=='loaf':return 'bin_top' if self.case=='hidden' else 'crumb'
            return 'sockets' if self.release_key in EGGS else 'crumb' if self.case=='hidden' else 'bowl'
        if self.phase=='inspect':return 'bag' if self.age<.65 or 'bag' not in self.inspection else 'sockets'
        if self.phase=='close':return 'shelf'
        if self.phase=='fold':return 'handles' if not self.turn_floor else 'press_side'
        if self.phase=='released':
            if self.case=='whole':return 'slot_top'
            return 'slot_top' if .45<=self.age<.70 else 'fold_detail'
        if self.phase=='stow':return 'transfer' if self.stowleg!=2 else 'fold_detail'
        if self.phase=='whole':return ('lift','transfer','storage')[self.stowleg]
        if self.phase=='unload' and self.item<len(self.order):
            k=self.order[self.item]
            if self.case=='hidden' and self.leg and k in TOMATOES:
                return 'crumb' if self.leg==self.finalleg else 'transfer'
            if self.leg==0:return 'lift' if k=='loaf' else 'handles'
            if k in EGGS:return 'sockets' if self.p[k][0]<-.9 else 'overview'
            return ('crumb' if self.leg==self.finalleg and self.case!='hidden' else 'storage') if k=='loaf' else 'bowl'
        return 'overview'
