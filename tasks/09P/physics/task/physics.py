from spec import *
from pxr import PhysicsSchemaTools
from scipy.spatial.transform import Rotation
import carb
from math import sqrt
from measurement import Geometry
from region import PaperBonds
from handling import SPRIG_SOLVES, PAD_LIMIT_N, CLOSING_SPEED, refine_sprigs, sprig_steps

def bounded(v,limit):
    return v*min(1.,limit/max(1e-12,np.linalg.norm(v)))

class Contacts:
    def __init__(self,sim,eng):
        self.paths={};self.collider_pairs={};self.groups={};self.error=None;self.breaks=set()
        # carb.Float3 exposes all three floats together. Verify that binding
        # before using it on every contact point, including opposing impulses.
        probe=carb.Float3(.125,-.5,.75)
        extract=getattr(type(probe),'__getstate__',None)
        self.xyz=extract if extract and extract(probe)==(.125,-.5,.75) else lambda v:(v[0],v[1],v[2])
        from omni.physx.bindings._physx import SimulationEvent
        self.break_type=int(SimulationEvent.JOINT_BREAK)
        # Contact detail has its own subscription below. Only joint breaks
        # need to cross the simulation-event bridge into Python.
        self.break_sub=eng.get_simulation_event_stream_v2().create_subscription_to_pop_by_type(self.break_type,self.broken)
        self.sub=sim.subscribe_contact_report_events(self.read)
    def broken(self,event):
        if event.type!=self.break_type:return
        p=str(PhysicsSchemaTools.decodeSdfPath(*event.payload['jointPath']))
        if p.startswith(ROOT+'/') and p.endswith('/Pedicel'):self.breaks.add(p.split('/')[3])
    def name(self,code):
        if code not in self.paths:
            p=str(PhysicsSchemaTools.intToSdfPath(code));self.paths[code]=p.split('/')[3] if p.startswith(ROOT+'/') else p
        return self.paths[code]
    def read(self,headers,data):
        try:
            xyz=self.xyz
            deepest={}
            for h in headers:
                count=h.num_contact_data
                if not count:continue
                colliders=(h.collider0,h.collider1)
                pair=self.collider_pairs.get(colliders)
                if pair is None:
                    a,b=map(self.name,colliders)
                    pair=((a,b),1.) if a<=b else ((b,a),-1.)
                    self.collider_pairs[colliders]=pair
                key,sign=pair
                group=self.groups.get(key)
                if group is None:
                    group=self.groups[key]=[0.,0.,None,0.,None,[0.,0.,0.]]
                first=h.contact_data_offset
                # All hulls of an actor share a pair. Sum every point in
                # report order, but cross the position/normal binding only
                # once, for the same deepest witness in this report.
                first_point=group[2] is None and key not in deepest
                vector=group[5]
                for i in range(first,first+count):
                    d=data[i];x,y,z=xyz(d.impulse)
                    group[0]+=sqrt(x*x+y*y+z*z);group[1]+=abs(z)
                    vector[0]+=sign*x;vector[1]+=sign*y;vector[2]+=sign*z
                    separation=d.separation
                    if first_point or separation<group[3]:
                        group[3]=min(group[3],separation)
                        deepest[key]=(d,sign)
                        first_point=False
            for key,(d,sign) in deepest.items():
                group=self.groups[key]
                group[2]=xyz(d.position)
                x,y,z=xyz(d.normal)
                group[4]=(sign*x,sign*y,sign*z)
        except Exception as e:self.error=e
    def take(self):
        if self.error:raise self.error
        groups,self.groups=self.groups,{}
        return groups

class Plant:
    def __init__(self,sim,eng,sid,meter,stage,cooked):
        from pxr import UsdPhysics,UsdGeom
        self.sim,self.eng,self.sid,self.meter=sim,eng,sid,meter
        self.masses={k:UsdPhysics.MassAPI(stage.GetPrimAtPath(path(k))).GetMassAttr().Get() for k in NAMES}
        self.keys={k:PhysicsSchemaTools.sdfPathToInt(path(k)) for k in NAMES}
        self.body_view=None;self.tensor_parent=None;self.pose=self.poses();self.prev=self.pose.copy()
        self.index={k:i for i,k in enumerate(NAMES)};self.rate=np.zeros((len(NAMES),3))
        self.spin=self.rate.copy()
        upper=[47.+(i%4)*.6 if k in RICE else 38.+(i%3)*.5 if k in FLORETS+CROWNS else AMBIENT for i,k in enumerate(NAMES)]
        self.material_t=np.array([[t-(1.1 if k in FOOD else 0.),t] for k,t in zip(NAMES,upper)]+[[AMBIENT,AMBIENT]])
        self.region_boundary=np.array([.022 if k in BOXES else 0. for k in NAMES]+[0.])
        self.heat_capacity=np.array([.5*MASS[k]*(3400 if k in FOOD else 1400) for k in NAMES])
        self.food_indices=np.array([k in FOOD for k in NAMES]+[False])
        self.groups={};self.n=0;self.loads=[];self.work=0.;self.previous_impulses={}
        self.load_g=0.;self.indicated_g=0.;self.tares={};self.net={};self.packed_gross={};self.latches={};self.lock_offsets={}
        self.geometry=Geometry(self,stage,cooked);self.inside=self.geometry.inside
        self.stems=np.array([self.index[k] for k in FLORETS])
        self.sprigs=np.array([self.index[k] for k in FLORETS+CROWNS])
        self.stock_areas={};self.stock_reference={};self.stock_conductance_scale={}
        self.held_box=None;self.rim_acceleration=np.zeros(3)
        self.air_conductance=np.full(len(NAMES)+1,.013)
        self.internal_conductance=np.full(len(NAMES),.19)
        self.contact_area_cap=np.full(len(NAMES)+1,.004)
        self.contact_pressure=np.full(len(NAMES)+1,18000.)
        for k in FOOD:
            i=self.index[k];area=self.geometry.surface_area[k]
            self.air_conductance[i]=7.5*.5*area
            self.internal_conductance[i]=2.*.56*self.geometry.volume[k]/self.geometry.thickness[k]**2
            self.contact_area_cap[i]=.14*area
            self.contact_pressure[i]=1800. if k in RICE else 3500.
        self.pedicel_conductance=[]
        from scipy.spatial import ConvexHull
        for k,crown in zip(FLORETS,CROWNS):
            joint=UsdPhysics.Joint.Get(stage,path(k)+'/Pedicel')
            neck=joint.GetLocalPos1Attr().Get()[2]
            v=self.geometry.hulls[crown];tri=v[ConvexHull(v).simplices]
            low=tri.reshape(-1,3);high=np.roll(tri,-1,axis=1).reshape(-1,3)
            z=neck+.0014
            cross=(low[:,2]<z)!=(high[:,2]<z)
            lo,hi=low[cross],high[cross]
            section=lo+(hi-lo)*((z-lo[:,2])/(hi[:,2]-lo[:,2]))[:,None]
            area=ConvexHull(section[:,:2]).volume
            stem_region=int(joint.GetLocalPos0Attr().Get()[2]>0)
            self.pedicel_conductance.append((k,self.index[k],self.index[crown],
                                             stem_region,int(neck>0),.56*area/.0028))
        self.grip_patches={}
        for group,com_z,patch_z,half in ((BOXES,.024,.044,(.080,.052,0.)),
                (LIDS,0.,.003,(.078,.051,0.)),(TAGS,0.,.0005,(.019,.011,0.)),
                (JAWS,.052,.090,(0.,.0105,.020))):
            along=np.flatnonzero(half);points=np.zeros((4,3))
            points[:,along]=np.asarray([(1,1),(-1,1),(-1,-1),(1,-1)])*np.asarray(half)[along]
            denominators=(np.sum(points*points,axis=1)[:,None]-points*points).sum(axis=0)
            for k in group:self.grip_patches[k]=(com_z,patch_z,points,denominators)
        self.bond_patches={};self.press_impulses={};self.paper_seats={}
        self.hook_tips={};self.catch_faces={};self.clip_witness={}
        for box in BOXES:
            faces=[]
            for j in range(2):
                catch=stage.GetPrimAtPath(path(box)+'/Catch'+str(j))
                center=np.asarray(catch.GetAttribute('xformOp:translate').Get())
                half=.5*np.asarray(catch.GetAttribute('xformOp:scale').Get())
                faces.append((center,half))
            self.catch_faces[box]=faces
        for lid,clips in LID_CLIPS.items():
            for j,name in enumerate(clips):
                hook=stage.GetPrimAtPath(path(name)+'/Hook')
                local=np.asarray(UsdGeom.Xformable(hook).GetLocalTransformation())
                points=np.asarray(hook.GetAttribute('points').Get())@local[:3,:3]+local[3,:3]
                across=(2*j-1)*points[:,0]
                self.hook_tips[name]=points[np.isclose(across,across.min())].mean(0)
        for top in TAGS:
            patch=np.array([(x,y,-.0005) for x in (-.018,.018) for y in (-.009,.009)])
            centroid=patch.mean(axis=0);arms=patch-centroid
            matrix=np.eye(3)*(arms*arms).sum()-arms.T@arms
            self.bond_patches[top]=(centroid,arms,np.linalg.inv(matrix))
        self.stabilize_clips=False
        self.paper_bonds=PaperBonds(self,TAGS,LID_CLIPS,MASS)
        self.compliance={k:0. for k in FOOD};self.peak_compression=self.compliance.copy()
        self.clamp_effort=0.;self.dt=CONTROL_DT/FREE_SUBSTEPS;self.tick=0;self.cruise_samples=0
        self.contact_dt=self.dt
        self.peak_sliding=self.compliance.copy();self.contacts_local={};self.bridges={};self.adhesion_work=0.
    def configure_readback(self):
        # A complete named view avoids 53 Python-to-PhysX calls per solve.
        # Fall back to the original source if even one initial float differs.
        parent=None
        try:
            import omni.physics.tensors as tensors
            paths=[path(k) for k in NAMES]
            parent=tensors.create_simulation_view('numpy',stage_id=self.sid)
            view=parent.create_rigid_body_view(paths)
            order=list(view.prim_paths)
            if len(order)!=len(paths) or set(order)!=set(paths):raise RuntimeError('partial rigid view')
            indices=np.array([order.index(p) for p in paths])
            if not np.array_equal(view.get_transforms()[indices],self.pose):
                raise RuntimeError('tensor origins/orientations differ at reset')
            self.tensor_parent=parent;self.body_view=view;self.order=indices
            print('Readback verified',len(paths),'bodies',flush=True)
        except Exception as exc:
            if parent is not None:parent.invalidate()
            print('Individual rigid body readback',repr(exc),flush=True)
    def close_readback(self):
        if self.tensor_parent is not None:
            self.body_view=None
            self.tensor_parent.invalidate()
            self.tensor_parent=None
    def poses(self):
        if self.body_view is not None:
            result=np.ascontiguousarray(self.body_view.get_transforms()[self.order],dtype=np.float64)
            # The entire named view was compared at reset. Check it again
            # after the first actual solve and every 1000 solves thereafter.
            if self.n%1000:return result
            individual=self.individual_poses()
            if np.array_equal(individual,result):return result
            self.close_readback()
            print('Restored individual readback at solve',self.n,flush=True)
            return individual
        return self.individual_poses()
    def individual_poses(self):
        rows=[]
        for k in NAMES:
            d=self.eng.get_rigidbody_transformation(path(k))
            if not d.get('ret_val'):raise RuntimeError('missing actor '+k)
            rows.append((*d['position'],*d['rotation']))
        return np.array(rows)
    def xyz(self,k):return self.pose[self.index[k],:3]
    def parts(self,item):
        if item in FLORETS and item not in self.meter.breaks:
            return (item,'Crown'+item[-2:])
        return (item,)
    def pad_contacts(self):
        touching=[set(),set()]
        for pair,value in self.groups.items():
            if value[0]/self.contact_dt<=.015:continue
            a,b=pair
            if b not in JAWS or a not in FOOD:continue
            if a in CROWNS:
                a='Floret'+a[-2:]
                if a in self.meter.breaks:continue
            touching[JAWS.index(b)].add(a)
        return touching
    def substeps(self,commands,action):
        self.step_basis='selected contact logic'
        self.service_lower=action.startswith('carry_') and action.endswith('4')
        parcel=action.startswith(('carry_','seat_','deliver_','stage_carry','released'))
        # The clip flexure on a loaded support can be close to the ledge
        # even when the next control is moving a different package. Check
        # all six live spring tips. Once a supported hook approaches the
        # edge use at least 60 Hz through subsequent transfer and release.
        if parcel:
            fragile=any(lid not in self.latches or lid not in self.clip_witness or
                        min(self.clip_witness[lid]['under_catch_mm'])<.040 for lid in LIDS)
            # A second load-bearing bay couples two independent spring
            # assemblies to the deck. Keep the finer integration from the
            # first observed pair of bearing impulses through full release.
            supported=sum(box in contacts for box,contacts in zip(BOXES,self.bay_contacts))
            if supported>=2 or fragile:self.stabilize_clips=True
            if not commands:
                self.cruise_samples=0
                self.step_basis='unassisted spring bearing'
                return 3
        if refine_sprigs(self,commands):
            self.cruise_samples=0
            steps,self.step_basis=sprig_steps(self,commands,action)
            return steps
        if not commands:
            self.cruise_samples=0
            return FREE_SUBSTEPS
        command=commands[0];box=command[0]
        if len(commands)==1 and box in BOXES and command[2]>MASS[box]+.003:
            self.cruise_samples=0
            i=self.index[box];food=self.geometry.food_ids
            arm=self.pose[food,:3]-self.xyz(box)
            local=arm@self.geometry.frames[i]
            near=(np.max(abs(local[:,:2]),axis=1)<.087)&(local[:,2]>-.012)&(local[:,2]<.070)
            relative=self.rate[food]-self.rate[i]-np.cross(self.spin[i],arm)
            peak=np.max(np.linalg.norm(relative[near],axis=1),initial=0.)
            # Keep the original open-box controls and packing contacts.
            # On the sealed route, bound the next step using the downward
            # edge speed, including rotation at the corners of the foot.
            if action.startswith(('carry_','seat_')):
                down=max(0.,-self.rate[i,2])+.12*np.linalg.norm(self.spin[i,:2])
                gap=self.xyz(box)[2]-BAY_TOP-.12*np.linalg.norm(self.geometry.frames[i,2,:2])
                deck=self.service_lower or action.startswith('seat_')
                if deck and gap-down*CONTROL_DT<.003 and down>.09:
                    self.step_basis='fast closing foot'
                    return 8
                if peak>.035:
                    self.step_basis='sealed slip'
                    return 6
                if deck and gap-down*CONTROL_DT<.003 and down>.012:
                    self.step_basis='approaching deck'
                    return 4
                if action.startswith('seat_') or self.stabilize_clips:
                    self.step_basis='spring bearing'
                    return 3
                if peak>.014 or (action.endswith('0') and self.xyz(box)[2] < LOW+.018):
                    self.step_basis='sealed load transfer'
                    return 3
                self.step_basis='sealed low slip'
                return 2
            if peak>.035:
                self.step_basis='parcel slip'
                return 6
            # Preserve the fine sequence for scale pickup, high-bay seating
            # and transients. In free transport, solve the actual box,
            # hooks, ticket and payload together with the original CCD.
            has_support=any(box in pair and any(k=='ScalePlate' or k.startswith('Bay')
                            or k.startswith('/') for k in pair) for pair in self.groups)
            if len(command)>=7 or has_support or peak>.014:
                self.step_basis='parcel contact'
                return 4
            self.step_basis='steady parcel'
            return 3
        if len(commands)==1 and len(commands[0])>=4:
            self.cruise_samples=0
            return PRESS_SUBSTEPS
        if len(commands)!=2 or [v[0] for v in commands]!=JAWS:
            self.cruise_samples=0
            return FREE_SUBSTEPS
        closed=np.linalg.norm(np.subtract(commands[1][1],commands[0][1]))<.045
        contacts=self.pad_contacts()
        food_load=sum(v[2]-MASS[v[0]] for v in commands)
        if not any(contacts) and (not closed or food_load<.00001):
            self.cruise_samples=0
            return FREE_SUBSTEPS
        common=contacts[0]&contacts[1]
        velocity=.5*(self.rate[self.index[JAWS[0]]]+self.rate[self.index[JAWS[1]]])
        steady=False
        if closed and len(common)==1:
            carried=next(iter(common))
            item=self.index[carried]
            level=np.linalg.norm(velocity[:2])>.22 and abs(velocity[2])<.035
            high=self.pose[item,2]>LOW+.129
            rising=velocity[2]>.065 and np.linalg.norm(self.rate[item]-velocity)<.012
            steady=(level or high or rising) and np.linalg.norm(self.rate[item]-velocity)<.020
            steady=steady and np.linalg.norm(self.spin[self.index[JAWS[0]]])<.30
            if steady and not level:
                assembly={*JAWS,*self.parts(carried)}
                steady=not any((a in assembly)!=(b in assembly) and c[0]>.004*self.contact_dt
                               for (a,b),c in self.groups.items())
        self.cruise_samples=self.cruise_samples+1 if steady else 0
        return FREE_SUBSTEPS if self.cruise_samples>=4 else CONTACT_SUBSTEPS
    def force(self,k,F,pos):
        self.sim.apply_force_at_pos(self.sid,self.keys[k],carb.Float3(*F),carb.Float3(*pos),'Force')
        i=self.index[k]
        x,y,z=pos-self.xyz(k);fx,fy,fz=F;wx,wy,wz=self.spin[i]
        power=F@self.rate[i]+wx*(y*fz-z*fy)+wy*(z*fx-x*fz)+wz*(x*fy-y*fx)
        work=float(power)*self.dt
        self.loads.append([self.source,k,pos.tolist(),F.tolist(),work])
        self.work+=work
    def wrench(self,k,F,tau):
        # Resolve the external wrench onto four material points of the box rim,
        # lid, ticket face or silicone handle. Equal sums recover the specified
        # force and moment about the physical centre of mass.
        i=self.index[k];frame=self.geometry.frames[i]
        com_z,patch_z,offsets,denominators=self.grip_patches[k]
        com_to_patch=frame[:,2]*(patch_z-com_z)
        anchor=self.xyz(k)+frame[:,2]*patch_z
        F=bounded(F,9.)
        moment=(tau-np.cross(com_to_patch,F))@frame
        forces=.25*F+np.cross(moment/denominators,offsets)@frame.T
        points=anchor+offsets@frame.T
        for point,force in zip(points,forces):self.force(k,force,point)
    def move(self,k,target,mass=None,press=0.,side=-1,assist=0.,support=None):
        i=self.index[k];d=np.array(target)-self.xyz(k)
        mass=MASS[k] if mass is None else mass
        laden=k in BOXES and mass>MASS[k]+.003
        if laden and support is None:
            # A loaded fibre tray is accelerated through its rim. Ramp the
            # horizontal and vertical effort as a handler would at a turn.
            v=bounded(4.2*d,.34)
            # Keep the 7 mm waypoint above the deck. Ease the commanded
            # descent before the rim's limited acceleration has to reverse.
            # The deck bearing and six-reading force handoff still control
            # release. No pose or velocity is imposed on the parcel.
            if self.service_lower and d[2]<0:
                v[2]=max(v[2],-.145,2.9*d[2])
            desired=bounded((v-self.rate[i])*11.,1.3)
            self.rim_acceleration+=bounded(desired-self.rim_acceleration,8.*self.dt)
            acceleration=self.rim_acceleration
        else:
            v=bounded(9*d,.46 if laden else .57)
            acceleration=bounded((v-self.rate[i])*23.,2.1 if laden else 5.5)
        gravity_support=1. if support is None else support
        F=mass*(acceleration+np.array([0.,0.,9.81*gravity_support]))
        R=Rotation.from_quat(self.pose[i,3:])
        if press:
            up=R.apply((0.,0.,1.))
            reaction=0.
            held={k,*LID_CLIPS.get(k,[]),*(p for p in TAGS if self.latches.get(p)==k)}
            for (a,b),c in self.groups.items():
                if (a in held)!=(b in held):
                    reaction+=(1. if a in held else -1.)*np.dot(c[5],up)/self.contact_dt
            speed=np.dot(self.rate[i],up)
            unloaded=np.dot(F-mass*np.array([0.,0.,9.81]),up)
            approach=.020 if k in TAGS else .030
            minimum_normal=-reaction-mass*(speed+approach)/self.dt
            normal=max(unloaded-min(press,2.),minimum_normal)
            pressure=up*(normal-unloaded)
        inertia=np.array([.000095,.000095,.000005]) if k in JAWS else np.full(3,mass*(.076 if k in BOXES+LIDS else .02)**2*.5)
        torque=bounded((-320*R.as_rotvec()-30*self.spin[i])*inertia,.19)
        if laden:
            supported=self.inside(k)
            supported += [top for top,base in self.latches.items() if base==k or self.latches.get(base)==k]
            supported += [clip for lid in LIDS if lid in supported for clip in LID_CLIPS[lid]]
            box_com=self.xyz(k)+R.apply((0.,0.,.024))
            lever=sum((MASS[v]*(self.xyz(v)-box_com) for v in supported),np.zeros(3))/mass
            torque+=np.cross(lever,F)
        self.source='tong handle' if k in JAWS else 'external rim or face grip'
        self.wrench(k,F,torque)
        if press:
            self.source='external finger press on '+k
            if k in LIDS:
                indices=(0,1) if side<0 else (side,)
                for j in indices:
                    point=self.xyz(k)+R.apply(((2*j-1)*.081,KEYS[LIDS.index(k)][j],.0046))
                    self.force(k,pressure/len(indices),point)
                if assist and side in (0,1):
                    # A fingertip on a stalled clip can flex the exposed leaf
                    # outward while the opposing hand supports the lid rim.
                    clip=LID_CLIPS[k][side];sign=2*side-1
                    cr=Rotation.from_quat(self.pose[self.index[clip],3:])
                    finger=self.xyz(clip)+cr.apply((sign*.0013,0.,-.0112))
                    direction=R.apply((float(sign),0.,0.))
                    speed=(self.rate[self.index[clip]]-self.rate[i])@direction
                    force=np.clip(assist-.70*speed,0.,.60)*direction
                    self.source='external fingertip on '+clip
                    self.force(clip,force,finger)
                    self.force(k,-force,self.xyz(k)+R.apply((sign*.078,KEYS[LIDS.index(k)][side],.0046)))
            else:self.force(k,pressure,self.xyz(k)+R.apply((0.,0.,.0005)))
    def drive(self,commands):
        held=commands[0][0] if commands and commands[0][0] in BOXES else None
        if held!=self.held_box:
            self.rim_acceleration.fill(0.);self.held_box=held
        if not commands or commands[0][0] not in JAWS:
            for command in commands:self.move(*command)
            return
        if [k for k,_,_ in commands]!=JAWS:raise ValueError('incomplete tong command')
        desired=np.asarray([target for _,target,_ in commands])
        actual=self.pose[[self.index[k] for k in JAWS],:3]
        speed=self.rate[[self.index[k] for k in JAWS]]
        payload=sum(mass-MASS[k] for k,_,mass in commands)
        tender=.001<payload<.012
        common=bounded(9*(desired.mean(0)-actual.mean(0)),.46 if tender else .55)
        acc=bounded(25*(common-speed.mean(0)),2.5 if tender else 5.)
        slide_axis=Rotation.from_quat(self.pose[self.index[JAWS[0]],3:]).apply((1.,0.,0.))
        half_gap_error=((desired[1,0]-desired[0,0])-(actual[1]-actual[0])@slide_axis)*.5
        relative_rate=((speed[1]-speed[0])@slide_axis)*.5
        # Speed-limit the free approach. Once both actual pads meet the same
        # portion, build squeeze smoothly on the measured contact patches.
        left,right=self.pad_contacts()
        opposed=bool(left & right)
        desired_effort=min(PAD_LIMIT_N if tender else .85,-70.*half_gap_error) if opposed and half_gap_error<0. else 0.
        self.clamp_effort+=np.clip(desired_effort-self.clamp_effort,-5.*self.dt,(1.2 if tender else 2.5)*self.dt)
        slide_rate=np.clip(12.*half_gap_error,-CLOSING_SPEED if tender else -.060,.15)
        # Ease off the approach servo on opposed contact. Retain a light
        # preload as the measured-contact squeeze builds, with a shared cap.
        if tender and opposed:slide_rate=max(slide_rate,-.005)
        slide=np.clip(MASS[JAWS[0]]*(slide_rate-relative_rate)/self.dt-self.clamp_effort,
                      -PAD_LIMIT_N if tender else -1.05,.65)
        self.source='tong carriage and opposing pad drive'
        for j,(k,_,mass) in enumerate(commands):
            i=self.index[k]
            pad_force=(2*j-1)*slide*slide_axis
            force=mass*(acc+[0,0,9.81])+pad_force
            R=Rotation.from_quat(self.pose[i,3:])
            # Account for each jaw's changing distance from the shared slide
            # centre. Implicit damping prevents a narrow free pair from spinning.
            offset2=(.5*np.linalg.norm(actual[1]-actual[0]))**2
            inertia=np.array([.000095,.000095+MASS[k]*offset2,.000005+MASS[k]*offset2])
            w=R.inv().apply(self.spin[i])
            kp,kd=230.,26.
            angular=(-kp*R.as_rotvec()-(kd+kp*self.dt)*w)/(1.+kd*self.dt+kp*self.dt**2)
            tau=R.apply(inertia*angular)
            # An opposed drive is at the pad height. Its moment compensates
            # the jaw contact while translating the carriage through its centre.
            tau+=np.cross(R.apply((0.,0.,-.052)),pad_force)
            self.wrench(k,force,bounded(tau,.13))
    def clip_clearances(self,lid,box):
        frames=self.geometry.frames
        box_frame=frames[self.index[box]]
        errors=[]
        for name,(center,half) in zip(LID_CLIPS[lid],self.catch_faces[box]):
            tip_world=self.xyz(name)+frames[self.index[name]]@self.hook_tips[name]
            tip=(tip_world-self.xyz(box))@box_frame
            errors.append(tip-center+[0.,0.,half[2]])
        return np.asarray(errors)
    def sense_clips(self):
        # Lid retention comes from collisions between the spring-loaded
        # moulded hooks and the actual box catches. This is an observation.
        self.clip_witness={}
        for lid in LIDS:
            candidates=[self.latches[lid]] if lid in self.latches else [
                b for b in BOXES if any(tuple(sorted((b,part))) in self.groups
                                        for part in [lid,*LID_CLIPS[lid]])]
            for box in candidates:
                e=self.clip_clearances(lid,box)
                half=np.array([w[0] for _,w in self.catch_faces[box]])
                overlap=half-np.array([-1.,1.])*e[:,0]
                up=self.geometry.frames[self.index[box]][:,2]
                reactions=[]
                for clip in LID_CLIPS[lid]:
                    pair=tuple(sorted((clip,box)));c=self.groups.get(pair)
                    sign=1. if pair[0]==clip else -1.
                    reactions.append(float(sign*np.dot(c[5],up)/self.contact_dt) if c else 0.)
                self.clip_witness[lid]=dict(box=box,under_catch_mm=(-1000.*e[:,2]).tolist(),
                    lateral_overlap_mm=(1000.*overlap).tolist(),clip_vertical_reaction_N=reactions)
                under=np.all(abs(e[:,0])<half+.00005) and np.all(overlap>=.00015) and np.all(abs(e[:,1])<.003)
                under=under and e[:,2].min()>-.0019 and e[:,2].max()<=0.
                if under:self.latches[lid]=box;break
                self.latches.pop(lid,None)
    def closures(self):
        self.source='paper adhesive'
        for top in TAGS:
            if top not in self.latches:
                for base in LIDS:
                    pair=tuple(sorted((top,base)));contact=self.groups.get(pair)
                    if contact is None:
                        self.press_impulses.pop(pair,None);continue
                    off=self.geometry.local(base,[top])[0]
                    if np.linalg.norm(off[:2])>=.0029 or abs(off[2]-.006)>=.0015:
                        self.press_impulses.pop(pair,None);continue
                    normal=Rotation.from_quat(self.pose[self.index[base],3:]).apply((0.,0.,1.))
                    impulse=(1. if top==pair[0] else -1.)*np.dot(contact[5],normal)
                    excess=max(0.,impulse-self.masses[top]*9.81*self.contact_dt)
                    self.press_impulses[pair]=self.press_impulses.get(pair,0.)+excess
                    if self.press_impulses[pair]>=.00045 and excess>0.:
                        self.latches[top]=base;self.lock_offsets[top]=off.copy()
                        self.paper_seats[top]=dict(lid=base,native_step=self.n,
                            excess_normal_impulse_Ns=float(self.press_impulses.pop(pair)),
                            normal_force_N=float(impulse/self.contact_dt))
                        break
        self.paper_bonds.update(self)
    def adhesion(self):
        self.source='wet grain meniscus'
        for (grain,jaw),(g,j) in list(self.bridges.items()):
            p=self.xyz(grain)+Rotation.from_quat(self.pose[self.index[grain],3:]).apply(g)
            q=self.xyz(jaw)+Rotation.from_quat(self.pose[self.index[jaw],3:]).apply(j)
            d=q-p;l=np.linalg.norm(d)
            if l>=.0012:
                del self.bridges[grain,jaw];continue
            if l<=1e-6:continue
            limit=.023+.010*RICE_WETNESS[grain]
            f=min(limit,70*l)*(1-l/.0012)*d/l
            self.force(grain,f,p);self.force(jaw,-f,q)
            self.adhesion_work+=float(f@(self.rate[self.index[grain]]-self.rate[self.index[jaw]]))*self.dt
    def post(self):
        last=self.pose;prior_v=self.rate;prior_w=self.spin
        self.pose=self.poses();self.rate=(self.pose[:,:3]-last[:,:3])/self.dt
        self.spin=(Rotation.from_quat(self.pose[:,3:])*Rotation.from_quat(last[:,3:]).inv()).as_rotvec()/self.dt
        self.groups=self.meter.take();self.contact_dt=self.dt;self.n+=1
        self.sense_clips()
        return self.material_contacts(last,prior_v,prior_w)

    def material_contacts(self,last,prior_v,prior_w):
        pairs=list(self.groups)
        contacts=list(self.groups.values())
        count=len(NAMES)
        # The final array row is the static kitchen at ambient temperature.
        ids=np.asarray([(self.index.get(a,count),self.index.get(b,count)) for a,b in pairs],dtype=int).reshape(-1,2)
        points=np.asarray([v[2] for v in contacts]).reshape(-1,3)
        normals=np.asarray([v[4] for v in contacts]).reshape(-1,3)
        loads=np.asarray([v[0] for v in contacts])
        compression=np.maximum(0.,[-v[3] for v in contacts])
        frames=self.geometry.frames
        centers=np.vstack((self.pose[:,:3],np.zeros(3)))
        local=np.einsum('cai,caij->caj',points[:,None,:]-centers[ids],frames[ids])
        side=(local[:,:,2]>self.region_boundary[ids]).astype(int)
        # Exchange equal and opposite heat at both measured contact regions.
        temp=self.material_t
        energy=(AMBIENT-temp)*(self.air_conductance*self.dt)[:,None]
        active=loads>=1e-8
        a,b=ids[active].T
        r,t=side[active].T
        impulses=np.asarray([c[5] for c in contacts]).reshape(-1,3)
        normal_impulse=np.maximum(0.,np.einsum('ij,ij->i',impulses,normals))
        normal_force=normal_impulse[active]/self.dt
        patch=np.minimum(normal_force/np.minimum(self.contact_pressure[a],self.contact_pressure[b]),
                         np.minimum(self.contact_area_cap[a],self.contact_area_cap[b]))
        flow=(temp[b,t]-temp[a,r])*(650.*patch*self.dt)
        np.add.at(energy,(a,r),flow)
        np.add.at(energy,(b,t),-flow)
        # PhysX can put stock resting on a static countertop to sleep. With
        # no fresh pair impulse, measure the wet contact area directly from
        # the current cooked hulls versus the real counter surface. This
        # contributes only to the material field, never to a load cell.
        stock={};counter=self.geometry.counter_name
        lo,hi=self.geometry.counter_bounds;fid=self.geometry.food_ids
        xyz=self.pose[fid,:3]
        quiet=(np.sum(self.rate[fid]**2,axis=1)<.002**2)&(np.sum(self.spin[fid]**2,axis=1)<.08**2)
        near=(abs(xyz[:,2]-hi[2])<.040)&np.all((xyz[:,:2]>=lo[:2])&(xyz[:,:2]<=hi[:2]),axis=1)
        other_contacts={name for pair,c in self.groups.items() if counter not in pair and c[0]>1e-8 for name in pair}
        for j in np.flatnonzero(quiet&near):
            k=FOOD[j];i=fid[j];c=self.groups.get((counter,k))
            if k in other_contacts:continue
            if c and c[0]>1e-8:
                force=max(0.,float(np.dot(c[5],c[4])))/self.dt
                if force>0.:
                    area=min(force/self.contact_pressure[i],self.contact_area_cap[i])
                    self.stock_reference[k]=(self.pose[i].copy(),area,self.n)
                    self.stock_conductance_scale.pop(k,None)
                continue
            patch=self.geometry.stock_patch(k)
            if patch is None:continue
            point,normal,depth,footprint=patch
            ref=self.stock_reference.get(k)
            if ref is not None:
                old,measured,step=ref
                same_patch=np.linalg.norm(old[:3]-self.pose[i,:3])<.00025 and abs(old[3:]@self.pose[i,3:])>.99999
                if not same_patch:self.stock_conductance_scale.pop(k,None)
                elif k not in self.stock_conductance_scale:
                    reference_patch=self.geometry.stock_patch(k,old)
                    if reference_patch is not None:
                        self.stock_conductance_scale[k]=(measured/reference_patch[3],step)
            ratio,step=self.stock_conductance_scale.get(k,(1.,None))
            area=min(footprint*ratio,self.contact_area_cap[i])
            region=int(point[2]>self.region_boundary[i])
            energy[i,region]+=(AMBIENT-temp[i,region])*650.*area*self.dt
            stock[k]=(point,normal,depth,footprint,area,step)
        self.stock_areas={k:dict(footprint_m2=v[3],effective_area_m2=v[4],calibration_native_step=v[5])
                          for k,v in stock.items()}
        for stem,i,j,stem_region,bud_region,conductance in self.pedicel_conductance:
            if stem not in self.meter.breaks:
                through=(temp[j,bud_region]-temp[i,stem_region])*conductance*self.dt
                energy[i,stem_region]+=through;energy[j,bud_region]-=through
        internal=(temp[:-1,1]-temp[:-1,0])*(self.internal_conductance*self.dt)
        energy[:-1,0]+=internal
        energy[:-1,1]-=internal
        temp[:-1]+=energy[:-1]/self.heat_capacity[:,None]

        self.contacts_local={}
        for k,(point,normal,depth,footprint,area,step) in stock.items():
            self.contacts_local[k]={counter:(point,normal,depth)}
            self.peak_compression[k]=max(self.peak_compression[k],depth)
        rows,sides=np.where(self.food_indices[ids]&(loads[:,None]>0.))
        local_points=local[rows,sides]
        inward=np.einsum('ni,nij->nj',normals[rows],frames[ids[rows,sides]])
        inward*=np.where(sides==0,1.,-1.)[:,None]
        inward[np.einsum('ij,ij->i',inward,local_points)>0]*=-1.
        for j,(row,side_idx) in enumerate(zip(rows,sides)):
            k=pairs[row][side_idx];other=pairs[row][1-side_idx];depth=compression[row]
            self.peak_compression[k]=max(self.peak_compression[k],depth)
            self.contacts_local.setdefault(k,{})[other]=(local_points[j],inward[j],depth)
            if other in JAWS:
                slip=np.linalg.norm(self.rate[self.index[k]]-self.rate[self.index[other]])
                self.peak_sliding[k]=max(self.peak_sliding[k],slip)
                if k in RICE:self.bridges[k,other]=(local_points[j],local[row,1-side_idx])

        # Normal closing velocity uses the velocities preceding the same contact.
        hits=normal_impulse-np.array([self.previous_impulses.get(p,0.) for p in pairs])>=.00030
        incident=np.zeros(len(pairs))
        if hits.any():
            moving=ids[hits]
            arms=points[hits,None,:]-np.vstack((last[:,:3],np.zeros(3)))[moving]
            velocities=np.vstack((prior_v,np.zeros(3)))[moving]
            velocities+=np.cross(np.vstack((prior_w,np.zeros(3)))[moving],arms)
            incident[hits]=np.maximum(0.,-np.einsum('ij,ij->i',velocities[:,0]-velocities[:,1],normals[hits]))
        self.previous_impulses=dict(zip(pairs,normal_impulse))
        return list(zip(pairs,normal_impulse,points,incident))
    def scale(self):
        return sum(self.downward_impulse('ScalePlate',pair,data) for pair,data in self.groups.items() if 'ScalePlate' in pair)/self.dt/9.81*1000
    @staticmethod
    def downward_impulse(support,pair,data):
        return -data[5][2] if pair[0]==support else data[5][2]
