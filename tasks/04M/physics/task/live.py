from .spec import *
from .matter import Water,Soil,basin_level
def prepare(stage):
    from pxr import PhysxSchema as X,UsdPhysics as P
    sc=X.PhysxSceneAPI.Apply(stage.GetPrimAtPath("/World/Gravity"))
    sc.CreateEnableGPUDynamicsAttr(False);sc.CreateBroadphaseTypeAttr("MBP")
    for p in stage.Traverse():
        if p.HasAPI(P.RigidBodyAPI) and str(p.GetPath()) not in PATHS.values():
            P.RigidBodyAPI(p).CreateStartsAsleepAttr(False)
        if p.HasAPI(P.CollisionAPI):
            api=X.PhysxCollisionAPI.Apply(p)
            # The rim underside sits 1.4 mm above the worktop. The sole
            # carries the weight. Keep the search envelope below that gap.
            api.CreateContactOffsetAttr(.00025 if str(p.GetPath())=='/World/Shell/Panel_38' else .00075)
            api.CreateRestOffsetAttr(0.)
    for path in PATHS.values():
        p=stage.GetPrimAtPath(path)
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        api=X.PhysxRigidBodyAPI.Apply(p)
        api.CreateSleepThresholdAttr(0.)
        api.CreateEnableSpeculativeCCDAttr(True)
        api.CreateSolverPositionIterationCountAttr(12)
        api.CreateSolverVelocityIterationCountAttr(3)
def xyz(v):
    return (v[0],v[1],v[2])
class Contacts:
    def __init__(self,sim):
        from pxr import PhysicsSchemaTools
        self.path=PhysicsSchemaTools.intToSdfPath
        self.data=[];self.ids={}
        self.sub=sim.subscribe_contact_report_events(self.collect)
        if self.sub is None:raise RuntimeError('contact subscription')
    def name(self,h):
        if h not in self.ids:self.ids[h]=str(self.path(h))
        return self.ids[h]
    def collect(self,headers,data):
        for h in headers:
            a=self.name(h.actor0);b=self.name(h.actor1)
            for i in range(h.num_contact_data):
                z=data[h.contact_data_offset+i]
                self.data.append((a,b,xyz(z.position),xyz(z.normal),xyz(z.impulse),float(z.separation)))
def poses(eng):
    result=[]
    for path in PATHS.values():
        d=eng.get_rigidbody_transformation(path)
        if not d['ret_val']:raise RuntimeError(path)
        p=d['position'];r=d['rotation'];result.append((p[0],p[1],p[2],r[0],r[1],r[2],r[3]))
    return A(result)
def limit(a,cap):
    return a*min(1.,cap/max(np.linalg.norm(a),1.e-10))
def cross(a,b):return A([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])
class Live:
    def __init__(self,stage,sid,sim,eng,meter):
        from pxr import PhysicsSchemaTools,UsdGeom as G,Gf
        import carb
        self.F=carb.Float3
        self.ids=[PhysicsSchemaTools.sdfPathToInt(p) for p in PATHS.values()]
        self.stage=stage;self.sid=sid;self.sim=sim;self.eng=eng;self.meter=meter
        self.pose=poses(eng);self.p=self.pose[:,:3];self.rot=Rot.from_quat(self.pose[:,3:]).as_matrix()
        if np.max(abs(self.p-A(P0)))>.001:raise RuntimeError(self.pose)
        self.v=np.zeros_like(self.p);self.w=self.v.copy();self.n=0
        self.T=np.repeat(A([33.,24.,24.5,25.,22.,22.,22.,22.,22.,22.])[:,None],2,axis=1)
        self.fixed={'receiver':22.,'caddy':22.,'grip':23.}
        self.water=Water();self.water.geometry(self);self.soil=Soil(stage)
        self.press=np.zeros(3);self.reaction=np.zeros(10)
        self.work=np.zeros(10);self.support=np.full(10,-999);self.imp=np.zeros(10)
        self.roster={k:i for i,k in enumerate(PATHS.values())}
        self.deposits=[G.Xform(stage.GetPrimAtPath('/World/'+soil(i))).GetOrderedXformOps() for i in range(18)]
        self.mesh={k:G.Mesh(stage.GetPrimAtPath('/World/'+k)) for k in ['pool','jet','recovered']}
        self.prev={}
        self.active={}
        self.pool_attrs = {
            name: (mesh.GetPointsAttr(), mesh.GetFaceVertexCountsAttr(),
                   mesh.GetFaceVertexIndicesAttr(), mesh.CreateVisibilityAttr())
            for name, mesh in self.mesh.items()
        }
        self.visibility = {}
        self.orientations = {}
        self.surface_points = {}
        self.optics = {n: G.PrimvarsAPI(g).GetPrimvar('st') for n,g in self.mesh.items()}
        self.surface_normals = {name: mesh.GetNormalsAttr() for name, mesh in self.mesh.items()}
    def force(self,i,f,pt):
        self.sim.apply_force_at_pos(self.sid,self.ids[i],self.F(*f),self.F(*pt),'Force')
    def wrench(self,i,f,m,point,kind):
        if np.linalg.norm(f)>1e-10:self.force(i,f,point)
        length=np.linalg.norm(m)
        couple=None
        if length>1.e-8:
            ax=m/length
            lever=cross(ax,[1,0,0] if abs(ax[0])<.8 else [0,1,0])
            lever*=([.07,.05,.05,.05,.035,.18,.05,.33,.11,.07][i]/np.linalg.norm(lever))
            df=cross(m,lever)/(.000000001+2*(lever@lever))
            self.force(i,df,point+lever);self.force(i,-df,point-lever)
            couple=(lever,df)
        self.loads.append((i,kind,point,f,m,couple))
    def pre(self,cmd):
        self.loads=[]
        if self.water.ml>0:
            # Pool weight at the centroid of the wetted bottom. Reaction to ejection.
            r=self.rot[0]
            lever=min(1.,self.water.a/18)
            pt=self.p[0]+r@np.r_[self.water.down*.067*lever,.005+.064*max(0.,(self.water.a-65)/30)]
            f=A([0,0,-.00981*self.water.ml])
            if self.water.out and self.water.parcels:f-=self.water.parcels[-1][1]*self.water.out*.001/H
            self.wrench(0,f,np.zeros(3),pt,'water')
        # Bistable spring at the tine pivot, equal and opposite reaction on rack.
        angle=np.arctan2(self.rot[6,2,1],self.rot[6,1,1])
        spring=.018*np.cos(2*angle)
        for j,sign in ((6,1),(5,-1)):
            self.wrench(j,np.zeros(3),A([sign*spring,0.,0.]),self.p[6],'hinge')
        if self.n%SUB==0:
            self.targets={}
            for i,(p,r) in cmd.items():
                if i<=4:
                    old,orot=self.active.get(i,(self.p[i],self.rot[i]))
                    self.targets[i]=old,orot,Rot.from_matrix(r@orot.T, assume_valid=True).as_rotvec()
            self.active=cmd.copy()
        for i,(goal,rot) in cmd.items():
            r=self.rot[i];pt=self.p[i]+r@COM[i];w=self.w[i]
            if i<=4:
                a=(self.n%SUB+1)/SUB
                old,orot,axis=self.targets[i]
                goal=old+(goal-old)*a
                rot=Rot.from_rotvec(axis*a).as_matrix()@orot
                k=42 if i!=4 else 45
                f=M[i]*(k*k*(goal-self.p[i])-1.74*k*self.v[i]+[0,0,9.81])
                if i==0:f[2]+=.00981*self.water.ml
                f=limit(f,65 if i==0 else 26)
                err=Rot.from_matrix(rot@r.T, assume_valid=True).as_rotvec()
                torque=r@(J[i]*(r.T@(k*k*err-1.76*k*w)))
                torque=limit(torque,4 if i==0 else 1.1)
            elif i==5:
                f=A([0,np.clip(1200*(goal-self.p[i,1])-92*self.v[i,1],-32,32),0]);torque=np.zeros(3)
                pt=self.p[i]+[0,-.24,.09]
            elif i in [6,7]:
                angle=np.arctan2(r[2,1],r[1,1])
                lever=r@A([0,0,.098 if i==6 else .659])
                pt=self.p[i]+lever
                t=M[i]*9.81*(r@COM[i])[1]+(J[i,0]+M[i]*COM[i,2]**2)*(200*(goal-angle)-26*w[0])
                f=limit(cross([t,0,0],lever)/(lever@lever),4 if i==6 else 56)
                torque=np.zeros(3)
            else:
                f=np.zeros(3);torque=A([0,0,np.clip(.012*(goal-w[2]),-.04,.04)])
            self.wrench(i,f,torque,pt,'assist')
    def post(self):
        before=self.p
        self.pose=poses(self.eng);self.p=self.pose[:,:3];old=self.rot
        self.rot=Rot.from_quat(self.pose[:,3:]).as_matrix()
        self.v=(self.p-before)/H
        self.w=Rot.from_matrix(self.rot@old.transpose(0,2,1), assume_valid=True).as_rotvec()/H
        self.n+=1
        self.press.fill(0.);self.imp.fill(0.)
        contacts=self.meter.data;self.meter.data=[]
        friction=0.
        for a,b,p,n,f,sep in contacts:
            i=self.roster.get(a,-1);j=self.roster.get(b,-1)
            normal=abs(f[0]*n[0]+f[1]*n[1]+f[2]*n[2])
            if normal<1.e-9:continue
            for k,l in ((i,j),(j,i)):
                if k<0:continue
                self.imp[k]+=normal
                if l==5 and abs(n[2])>.45:self.support[k]=self.n
                if k==4 and 1<=l<=3:
                    self.press[l-1]+=normal/H
                    slip=self.v[k]-self.v[l]
                    friction+=normal*max(0.,float(slip@slip)-(slip@n)**2)**.5
            if i>=0 and j>=0:
                heat=(self.T[i,1]-self.T[j,1])*min(.002,normal*.06)
                self.T[i,1]-=heat/(M[i]*175);self.T[j,1]+=heat/(M[j]*175)
        for i,kind,pt,f,m,_ in self.loads:
            self.work[i]+=H*(f@(self.v[i]+cross(self.w[i],pt-before[i]))+m@self.w[i])
        # Conductive metal to polymer bridge and localized dissipative heating.
        grip_heat=.18*(self.T[0,1]-self.fixed['grip'])*H
        self.fixed['grip']+=grip_heat/106+(22-self.fixed['grip'])*.002*H
        self.T[0,1]-=grip_heat/221
        self.T[4,1]+=.25*friction/52
        self.T+=(22-self.T)*H*.0015
        d=(self.T[:,0]-self.T[:,1])*H*.14
        self.T[:,0]-=d;self.T[:,1]+=d
        water=self.water
        self.T[0,0]+=(water.temp-self.T[0,0])*H*1.7/235 if water.ml else 0
        self.fixed['receiver']+=(water.dest-self.fixed['receiver'])*H*1.3/290 if water.caught else 0
        water.advance(self);self.soil.advance(self)
        return dict(n=self.n,pose=self.pose,v=self.v,w=self.w,loads=self.loads,work=self.work.copy(),contacts=contacts,
            T=self.T.copy(),impulse=self.imp.copy(),scrape=self.press.copy(),friction=friction,
            soil=self.soil.p.copy(),soil_quat=self.soil.quat.copy(),soil_spin=self.soil.spin.copy(),
            soil_v=self.soil.v.copy(),soil_C=self.soil.C.copy(),adhesion=self.soil.energy.copy(),
            shear_J=self.soil.shear.copy(),sliding_J=self.soil.slide_heat.copy(),
            deposit=self.soil.state.copy(),waste_hit=self.soil.hit,seats=self.soil.seats,
            stream=[[*p,*v,m,t] for p,v,m,t,birth in water.parcels],stream_ids=[b[4] for b in water.parcels],receiver_crossings=water.crossings,ml=[water.ml,water.flight,water.caught,water.lost],water_C=[water.temp,water.dest],lip=water.lip,crest=water.crest,emission_head=water.emission_head,head=water.level+self.p[0,2]-water.crest[2],flux=water.out,impact=water.hit)
    def values(self):
        w=self.water;s=self.soil.state
        rack=self.p[5];pos=self.p[:4]-rack
        fit=(abs(pos[:,0])<.255)&(abs(pos[:,1])<.24)&(pos[:,2]>0)&(pos[:,2]<.225)&(self.n-self.support[:4]<20)
        # Separating-axis lower bounds including full rim, handles and previously loaded plate.
        lo=[];hi=[]
        for i in [0,1,2,3,9]:
            r=self.rot[i];p=self.p[i];a=[.0887,*R,.096][min(i,4)]
            z=.1495 if i==0 else (.032 if i==9 else .0116)
            extent=a*np.linalg.norm(r[:,:2],axis=1)
            l=p-extent+np.minimum(0,r[:,2]*z);h=p+extent+np.maximum(0,r[:,2]*z)
            if i==0:
                handle=p+r@[0,-.109,.113];e=abs(r)@[.041,.031,.016]
                l=np.minimum(l,handle-e);h=np.maximum(h,handle+e)
            lo.append(l);hi.append(h)
        gap=min(max(np.maximum(lo[i]-hi[j],lo[j]-hi[i])) for i in range(5) for j in range(i))
        clearance=handle[1]-e[1]-.079
        return dict(liquid_ml=w.ml,dirty_plates=sum(int(np.any(s[ids]<2)) for ids in GROUPS),receiver_ml=w.caught,pot_tilt_deg=w.a,
            caddy_g=float(MASS_G[s==3].sum()),residue_g=float(MASS_G[s<2].sum()),drain_solids_g=float(MASS_G[s==4].sum()),stray_g=float(MASS_G[s==5].sum()),rack_items=int(sum(fit)),
            fit=fit,min_spacing_mm=gap*1000,spray_gap_mm=(min(a[2] for a in lo)-.197)*1000,handle_clearance_mm=clearance*1000,
            lost_liquid_ml=w.lost,balance_error_ml=abs(120-w.ml-w.flight-w.lost-w.caught),scraper_N=max(self.press),
            fold_deg=np.degrees(np.arctan2(self.rot[6,2,1],self.rot[6,1,1])),door_deg=np.degrees(np.arctan2(self.rot[7,2,1],self.rot[7,1,1])),rack_y=rack[1])
    def fields(self):
        return dict(T=self.T.copy(),soil=self.soil.C.copy(),water=[self.water.temp,self.water.dest],fixed=self.fixed.copy())
    def publish(self):
        from pxr import Vt, Gf, Sdf
        from .scene import faces
        # A single USD notice covers all changes belonging to this exposure.
        with Sdf.ChangeBlock():
            for i, (op, orient) in enumerate(self.deposits):
                p = self.soil.p[i]
                if i not in self.prev or not np.array_equal(self.prev[i], p):
                    op.Set(Gf.Vec3d(*p))
                    self.prev[i] = p.copy()
                quat = tuple(self.soil.quat[i])
                if self.orientations.get(i) != quat:
                    x, y, z, w = quat
                    orient.Set(Gf.Quatf(w, x, y, z))
                    self.orientations[i] = quat
            visible = set()
            for name, a, wrap in self.water.pools(self):
                visible.add(name)
                points, counts, indices, _ = self.pool_attrs[name]
                m, n = a.shape[:2]
                if self.prev.get(name) != (m, n):
                    f = faces(n, m).reshape(m - 1, n, 4)
                    if not wrap:
                        f = f[:, :-1]
                    f = np.ascontiguousarray(f.reshape(-1, 4), np.int32)
                    sizes = np.full(len(f), 4, np.int32)
                    corners = f.ravel()
                    if wrap:
                        lower = np.arange(n-1, -1, -1, dtype=np.int32)
                        upper = np.arange((m-1)*n, m*n, dtype=np.int32)
                        sizes = np.r_[sizes, np.int32(n), np.int32(n)]
                        corners = np.concatenate([corners, lower, upper])
                    counts.Set(Vt.IntArray.FromNumpy(sizes))
                    indices.Set(Vt.IntArray.FromNumpy(corners))
                    self.prev[name] = (m, n)
                coords = np.ascontiguousarray(a.reshape(-1, 3), np.float32)
                if not np.array_equal(self.surface_points.get(name), coords):
                    points.Set(Vt.Vec3fArray.FromNumpy(coords))
                    uv=np.zeros((len(coords),2),np.float32)
                    uv[:,0]=self.water.optical_depth[name].ravel()
                    self.optics[name].Set(Vt.Vec2fArray.FromNumpy(uv))
                    if name == 'jet':
                        along = np.gradient(a, axis=0)
                        around = np.roll(a,-1,axis=1) - np.roll(a,1,axis=1)
                        normals = np.cross(around, along)
                        norms = np.linalg.norm(normals, axis=2, keepdims=True)
                        normals /= np.maximum(norms,1.e-15)
                        if self.water.jet_landed:
                            # Smooth the dielectric's shading into the local wave
                            # over two capillary lengths. Leave vertices untouched.
                            level,r = basin_level(self.water.caught)
                            span = 2*np.sqrt(.055/(1000*9.81))
                            near = a[:,:,2] < BOWL[2]+level+span+.004
                            xy = a[near,:2]
                            def height(offset):
                                return self.water.receiver_z(xy+offset,self.n,level,r)
                            h = .0005
                            slope = np.column_stack((height([-h,0])-height([h,0]),
                                                     height([0,-h])-height([0,h]),
                                                     np.full(len(xy),2*h)))
                            slope /= np.linalg.norm(slope,axis=1,keepdims=True)
                            t = np.clip((a[near,2]-height([0,0]))/span,0.,1.)[:,None]
                            w = .85*(1-t*t*(3-2*t))
                            joined = (1-w)*normals[near]+w*slope
                            normals[near] = joined/np.maximum(np.linalg.norm(joined,axis=1,keepdims=True),1.e-12)
                        self.surface_normals[name].Set(Vt.Vec3fArray.FromNumpy(
                            np.ascontiguousarray(normals.reshape(-1,3),np.float32)))
                    self.surface_points[name] = coords
            for name, (_, _, _, visibility) in self.pool_attrs.items():
                enabled = name in visible
                if self.visibility.get(name) != enabled:
                    visibility.Set('inherited' if enabled else 'invisible')
                    self.visibility[name] = enabled
