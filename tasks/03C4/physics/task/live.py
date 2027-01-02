def centroid(body):
    """Combined centroid of the closed convex contact partitions in the body frame."""
    vol=0.
    moment=np.zeros(3)
    for part in body.GetChildren():
        if not part.HasAPI(UsdPhysics.CollisionAPI):continue
        g=UsdGeom.Mesh(part)
        verts=np.array(g.GetPointsAttr().Get(),float)
        a,b,c=verts[np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)].transpose(1,0,2)
        v=(a*np.cross(b,c)).sum(1)
        vol+=v.sum()
        moment+=v@(a+b+c)
    if not vol>0.:raise ValueError(body.GetPath())
    return moment/(4*vol)

def prepare(stage):
    """Reset-only, before sim.attach_stage(). Persist changes in the anonymous session."""
    from pxr import PhysxSchema
    from .service_surface import install
    install(stage)
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        for key,path in PATHS.items():
            prim=stage.GetPrimAtPath(path)
            if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError(path)
            if not key.startswith('plate_') and key not in ('oil_bowl','seasoning_bowl','knife','OvenDoor','Dial3'):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            # Sleeping bodies no longer stream persistent measured support reactions.
            if key in NAMES+['dish','OvenDoor','Dial3']:
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
            if key in ('dish','fork'):
                rigid=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                rigid.CreateSolverPositionIterationCountAttr(12)
                rigid.CreateSolverVelocityIterationCountAttr(2)
            if key in KEYS:
                for c in prim.GetChildren():
                    if c.HasAPI(UsdPhysics.CollisionAPI):
                        PhysxSchema.PhysxCollisionAPI.Apply(c).CreateContactOffsetAttr(.00135 if key=='fork' else .00065)
                offset=centroid(prim)
                UsdPhysics.MassAPI(prim).CreateCenterOfMassAttr(Gf.Vec3f(*map(float,offset)))

        for p in stage.Traverse():
            path=str(p.GetPath())
            if path.startswith(('/World/Lab/west0','/World/Lab/top0_','/World/Range/grate')) and p.HasAPI(UsdPhysics.CollisionAPI):
                # Bar radius is 2.4 mm. A downward step at rest covers up
                # to 1.53 mm in a 12.5 ms semi-implicit solve. Generate rack
                # contacts over that travel before a convex foot ends up past
                # the centre of a bar. This leaves restOffset and weight unchanged.
                lead=.00230 if path.startswith('/World/Range/grate') else .00065
                PhysxSchema.PhysxCollisionAPI.Apply(p).CreateContactOffsetAttr(lead)

def cross(a,b):
    # Three-vectors only. Same lever and cross product as the array form.
    x,y,z=a
    u,v,w=b
    return np.array((y*w-z*v,z*u-x*w,x*v-y*u))
def couple(tau,radius):
    """Balanced pair at ±radius. The pair has zero resultant force about any origin."""
    n=np.linalg.norm(tau)
    if n<1.e-12:return ()
    arm=cross(tau,AXES[np.abs(tau).argmin()])
    arm*=radius/np.linalg.norm(arm)
    f=cross(tau,arm)/(2*radius*radius)
    return ((f,arm),(-f,-arm))

def name(path):
    if path.startswith('/World/Range/grate'):return 'rack'
    if path.startswith('/World/Lab/west'):return 'prep'
    if path.startswith('/World/Lab/top'):return 'serve'
    return NAMES_BY_PATH.get(path,path)

def xyz(v):return float(v[0]),float(v[1]),float(v[2])

class Live(Host):
    """Kit calls pre_substep before each solve and post_substep after fetch.
    The recipe thread can only issue references between complete 20 Hz intervals.
    The calling thread owns simulation, stage I/O, effects and all observations.
    """
    dial_bias_deg=0.0
    def reset_readings(self):
        self.total={}
        self.tool_contacts=[]
        self.touches=[]
        self.forces=[]
        self.callback_error=None
        self.headers=0
        self.point_count=0
    def get(self,key):return self.positions[key].copy()
    def R(self,key):return self.Rs[key]
    def read_bodies(self,dt):
        data=[]
        for key,path in PATHS.items():
            result=self.eng.get_rigidbody_transformation(path)
            if not result.get('ret_val'):raise RuntimeError('no pose '+path)
            p=result['position']
            q=result['rotation']
            data.append((*xyz(p),*xyz(q),float(q[3])))
        rows=np.array(data)
        if not np.isfinite(rows).all():raise ValueError('invalid physics readback')
        quat=Rotation.from_quat(rows[:,3:])
        R=quat.as_matrix()
        if not hasattr(self,'previous_rotations'):
            self.previous_rotations=np.stack(list(self.Rs.values()))
            self.previous_positions=np.stack(list(self.positions.values()))
        old=self.previous_rotations
        linear=(rows[:,:3]-self.previous_positions)/dt
        self.previous_rotations=R
        self.previous_positions=rows[:,:3]
        # Both factors came from normalized, finite, measured quaternions.
        w=Rotation.from_matrix(R@old.transpose(0,2,1),assume_valid=True).as_rotvec()/dt
        for j,key in enumerate(PATHS):
            self.v[key]=linear[j]
            self.positions[key]=rows[j,:3]
            self.Rs[key]=R[j]
            self.omega[key]=w[j]
        for k,(body,axis) in JOINTS.items():
            q=self.joints[k]
            q.qpos[0]=float(Rotation.from_matrix(self.Rs[body],assume_valid=True).as_rotvec()[axis])
            q.qvel[0]=float(self.omega[body][axis])
        return rows
    def lookup(self,ptr):
        if ptr not in self.cache:self.cache[ptr]=str(self.path_for(ptr))
        return self.cache[ptr]
    def on_contacts(self,headers,data):
        """PhysX reports impulses in N s. Accumulate support over the full 50 ms."""
        tic=time.monotonic_ns()
        try:
            if not self.inflight:raise RuntimeError('unexpected contact outside step')
            for h in headers:
                if not h.num_contact_data:continue
                left,right=self.lookup(h.actor0),self.lookup(h.actor1)
                a,b=name(left),name(right)
                if a not in PATHS and b not in PATHS:continue
                tool=a if a in ('fork','brush') else b if b in ('fork','brush') else None
                fish=a if a in NAMES else b if b in NAMES else None
                pair='|'.join(sorted((a,b)))
                val=self.total.setdefault(pair,[0.,0.,0.,0.,0.,0,0.,None])
                self.headers+=1
                self.point_count+=int(h.num_contact_data)
                if tool and fish:
                    collider=self.lookup(h.collider0 if a==tool else h.collider1)
                for j in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    c=data[j]
                    ix,iy,iz=xyz(c.impulse)
                    if ix==0. and iy==0. and iz==0.:continue
                    nx,ny,nz=xyz(c.normal)
                    jn=ix*nx+iy*ny+iz*nz
                    n=abs(jn)
                    if n<=1.e-12:continue
                    x,y,z=xyz(c.position)
                    tang=(ix-jn*nx,iy-jn*ny,iz-jn*nz)
                    if val[7] is None:val[7]=self.d.time
                    val[0]+=n
                    val[1]+=math.hypot(*tang)
                    val[2]+=x*n
                    val[3]+=y*n
                    val[4]+=z*n
                    val[5]+=1
                    val[6]=min(val[6],float(c.separation))
                    if tool and fish:
                        self.tool_contacts.append((tool,fish,collider,(x,y,z),n,tang,(nx,ny,nz)))
        except BaseException as exc:self.callback_error=exc
        self.timing=getattr(self,"timing",0.)+(time.monotonic_ns()-tic)*1e-6
    def material_contacts(self):
        h=self.dt
        if np.linalg.norm(self.get('brush')-self.get('oil_bowl'))<.127:
            tip=self.world('brush',self.front)
            e=self.kitchen.dip(self.local('oil_bowl',tip),h)
            if e and e.moved_kg>1.e-11:self.collect(e,"oil_bowl")
        for tool,fish,collider,point,impulse,tangent,normal in self.tool_contacts:
            if not collider.startswith(PATHS[tool]+'/contact_'):raise RuntimeError('tool collider '+collider)
            if collider.endswith('_00'):continue
            point=np.array(point)
            def at(key):return self.v[key]+cross(self.omega[key],point-self.positions[key])
            index=NAMES.index(fish)
            local=self.R(fish).T
            delta=local@(at(tool)-at(fish))*h
            load=impulse/h
            shear=abs(float((local@tangent)[1])/h)
            touch=self.local(fish,point)
            self.face_pressure=max(self.face_pressure,load)
            row=dict(t_s=self.d.time,tool=collider,fish=fish,point_m=point.tolist(),normal=normal,normal_N=load,
                     tangential_report_Ns=tangent,slip_m=delta.tolist(),local_m=touch.tolist(),shear_report_N=shear)
            self.touches.append(row)
            if tool=='brush':
                slip=float(np.linalg.norm(delta[:2]))
                if load<=2 and slip<=.022:
                    self.collect(self.kitchen.stroke(index,touch-[0,0,load/230],slip,load,h),fish)
                    continue
            else:
                slip=abs(float(delta[1]))
                # PhysX reports the normal impulse only on some builds. In that case
                # infer sliding work with a regularised tissue friction law. Record
                # raw and modelled shear separately. Never open a seam without slip.
                if math.hypot(*tangent)<impulse*1.e-5:
                    shear=.42*load*math.tanh(slip/(h*.010))
                    row['shear_model_N']=shear
                if load<=4 and slip<=.008 and shear<=1.2:
                    f=self.kitchen.fish[index]
                    compliance=min(.007,load/190.)
                    tip=touch-[0,0,compliance]
                    old_work=float(f.work.sum())
                    event=f.pry(tip,slip,load,shear,h)
                    row.update(tissue_tip_m=tip.tolist(),deflection_m=compliance,
                        used_shear_N=float(shear),friction_limit_N=.42*load,
                        incident_J=float(shear*slip),deposited_J=float(f.work.sum())-old_work,
                        fracture_J=float(event.released_J) if event else 0.,
                        open_mm=float(1.e3*f.gap.max()))
                    self.collect(event,fish)
                    continue
            self.missed[tool+'_excess']=self.missed.get(tool+'_excess',0)+1
        self.tool_contacts=[]
