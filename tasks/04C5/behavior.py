"""04C5 fish110. Private physical station. The mobile robot alone issues actuator targets."""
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
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_') or '/World/SauceJug' in (a,b)):continue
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
            if not any(task==p or task.startswith(p+'/') for p in paths):
                continue
            J=math.hypot(*impulse)
            if not math.isfinite(gap+J):
                raise ValueError('invalid robot contact')
            if J>0.:
                total+=J
                events.append(dict(step=row['step'],pair=[a,b],point_m=list(pos),impulse_Ns=list(impulse),gap_m=float(gap)))
    return events,total/.05


def snapshot(data):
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
        ns='_en26_04C5_644'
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
        if host.task!='04C5':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('model')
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
        if self.touch is not None:raise RuntimeError("repeated attach")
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

    def bridge(self):
        # Instantiate the same native equations in this run's own directory.
        # Interleave 12 PhysX jug measurements with 12 mechanical substeps.
        # The jug is driven by contacts, never by the native recipe servo.
        from tempfile import mkdtemp
        import ctypes as ct
        root=Path(mkdtemp(prefix='jug652.',dir=self.host.root))
        src=(self.code.HERE/'contact.cpp').read_text()
        pos='  a.fx=a.fy=a.fz=a.tau=0;'
        if src.count(pos)!=1:raise ValueError('unexpected contact source')
        # Keep the aggregate initializer used by tick compatible.
        if src.count(' void move(int j){')!=1:raise ValueError('unexpected mechanical interface')
        src=src.replace(
            ' void move(int j){',' const double *jug_sample=nullptr;\n void move(int j){',1)
        src=src.replace(pos,pos+"""
  if(j==10 && jug_sample) {
    auto p=jug_sample;
    a.x=p[0]; a.y=p[1]; a.z=p[2]; a.a=p[3];
    a.vx=p[4]; a.vy=p[5]; a.vz=p[6]; a.w=p[7];
    a.J+=p[8]; a.travel+=h*hypot(hypot(a.vx,a.vy),a.vz);
    return;
  }""",1)
        src+="""
static thread_local Sim* sim652=nullptr;
extern "C" void measure652(Body*b,int m,Part*p,int n,double*u,int i,Foot*foot,Sample*out,Mode*mode,Pair*pairs,int count,Load*load,double*pose) {
  if(i==0){
    delete sim652;
    sim652=new Sim{b,m,p,n,u,foot,out,mode,pairs,count,load};
    sim652->index();
    for(int j=1;j<m;j++)b[j].J=b[j].S=b[j].F=0;
  }
  Sim &s=*sim652;
  s.loads=load+n*i;fill(s.loads,s.loads+n,Load{});
  s.trace=out+2*i;s.trace[0]=s.trace[1]=Sample{};
  s.jug_sample=pose;
  s.mechanical();s.jug_sample=nullptr;
  if(i==11){s.thermal(.05);s.load();delete sim652;sim652=nullptr;}
}
"""
        (root/'contact.cpp').write_text(src)
        saved=self.code.HERE,self.code.WORK
        self.code.HERE=self.code.WORK=root
        try:self.state=s=self.code.Model()
        finally:self.code.HERE,self.code.WORK=saved
        ptr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        self.advance=s.lib.measure652
        self.advance.argtypes=[ptr,ct.c_int,ptr,ct.c_int,ptr,ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr,ptr]
        self.advance.restype=None
        self.material=self.load('surfaces').build_meshes(s)
        self.deposit=self.load('film').deposit
        self.water=(s.p[:,7]==12)
        if int(self.water.sum())!=26 or s.names[10]!='jug':raise ValueError('invalid sauce water')
        self.origin=s.b[10,:3].copy()
        self.mass=float(s.b[10,13]+s.p[self.water,8].sum())
        self.meshes={}
        self.contact_impulses={}
        from pxr import Gf, PhysxSchema as X
        st=self.host.stage
        # The kitchen template has a second frying pan embedded in the
        # sauce-water jug. Leave the selected task pan (body 3) in place.
        old=st.GetPrimAtPath('/World/Skillet')
        if old and old.IsActive():old.SetActive(False)
        def solid(o):
            prim=o.GetPrim()
            o.CreateVisibilityAttr('invisible')
            P.CollisionAPI.Apply(prim)
            c=X.PhysxCollisionAPI.Apply(prim)
            c.CreateContactOffsetAttr(.0005);c.CreateRestOffsetAttr(0.)
        def hull(path,v):
            from scipy.spatial import ConvexHull
            mesh=UsdGeom.Mesh.Define(st,path)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v,'f')))
            h=ConvexHull(v)
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(h.simplices.ravel(),'i')))
            mesh.CreateFaceVertexCountsAttr([3]*len(h.simplices))
            solid(mesh)
            P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        def disc(path,r,h,z):
            q=UsdGeom.Cylinder.Define(st,path)
            q.CreateRadiusAttr(r);q.CreateHeightAttr(h)
            q.AddTranslateOp().Set(Gf.Vec3d(*map(float,z)))
            solid(q)
        for j,name in [(10,'SauceJug'),(3,'SaucePan')]:
            path='/World/'+name
            obj=UsdGeom.Xform.Define(st,path)
            obj.AddTranslateOp().Set(Gf.Vec3d(*map(float,s.b[j,:3])))
            batch=self.material['metal']
            v=batch.v[batch.ids==-j]
            sleeve=self.material['silicone']
            handle=sleeve.v[sleeve.ids==-j]
            ring=v[:-160].reshape(11,-1,3)
            disc(path+'/Floor',s.b[j,14]*.97,.006,[0,0,-.003])
            for k in range(0,ring.shape[1],2):
                points=ring[1:10,[k,k+1,(k+2)%ring.shape[1]]].reshape(-1,3)
                hull(path+'/Wall%d'%k,points)
            hull(path+'/Stem',v[-160:])
            hull(path+'/Grip',handle)
            self.paths.append(path)
            if j==10:
                prim=obj.GetPrim()
                P.RigidBodyAPI.Apply(prim)
                mass=P.MassAPI.Apply(prim)
                mass.CreateMassAttr(self.mass)
                mass.CreateCenterOfMassAttr(Gf.Vec3f(-.006,0.,.031))
                rb=X.PhysxRigidBodyAPI.Apply(prim)
                rb.CreateLockedRotAxisAttr(5)
                rb.CreateSleepThresholdAttr(0.)
                X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                # Native substrate, below the visible jug by its base thickness.
                disc('/World/SauceGrate',.111,.003,self.origin-[0,0,.0075])
        self.tracked=('metal','silicone','jet','water_pool','cream_pool')
        for i,k in enumerate(self.material):
            if k not in self.tracked:continue
            path='/World/Reset_04C5/Group%03d_%s'%(i,k)
            mesh=UsdGeom.Mesh.Get(st,path)
            if not mesh:
                if k!='jet':raise ValueError('missing reset mesh '+path)
                mesh=UsdGeom.Mesh.Define(st,path)
                mesh.CreateSubdivisionSchemeAttr('none')
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateDisplayOpacityAttr([.24])
            elif k in ('metal','silicone'):
                points=np.asarray(mesh.GetPointsAttr().Get())
                ref=self.material[k].update(s,k)[0]
                if points.shape!=ref.shape or np.max(abs(points-ref))>2.e-5:
                    raise ValueError(('selected geometry mismatch',k))
            self.meshes[k]=mesh

    def publish(self):
        from pxr import Sdf
        s=self.state
        s.wetting=self.deposit(s,self.material)
        with Sdf.ChangeBlock():
            for name,mesh in self.meshes.items():
                batch=self.material[name]
                pts,c,T=batch.update(s,name)
                f=batch.F
                if not len(f):
                    mesh.CreateVisibilityAttr('invisible')
                    continue
                mesh.CreateVisibilityAttr('inherited')
                mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
                mesh.CreateExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([pts.min(0),pts.max(0)],'f')))
                if name not in ('metal','silicone'):
                    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(),'i')))
                    mesh.CreateFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(f),3,'i')))
                    mesh.CreateDisplayColorPrimvar('vertex').Set(Vt.Vec3fArray.FromNumpy(c))

    def pose(self):
        raw=self.jug.get_transforms()[0].copy()
        vel=self.jug.get_velocities()[0].copy()
        off=2*math.asin(min(1.,math.hypot(raw[3],raw[5])))
        a=math.atan2(2*(raw[3]*raw[5]+raw[4]*raw[6]),1-2*(raw[3]**2+raw[4]**2))
        # Body velocities are measured at the centre of mass. Convert
        # to velocity of the native inner-floor origin used by spill().
        cx=-.006*math.cos(a)+.031*math.sin(a)
        cz=.006*math.sin(a)+.031*math.cos(a)
        # Ring on impact, not on steady compression between the two pads.
        # The assist and motion channels retain every signed contact.
        pairs={}
        for l,r,_,_,v,_ in self.hand[-1]['contacts']:
            if l.startswith('/World/SauceJug/'):other=r
            elif r.startswith('/World/SauceJug/'):other=l
            else:continue
            key=other.split('/')[2]
            pairs[key]=pairs.get(key,0.)+math.hypot(*v)
        impulse=sum(max(0.,j-self.contact_impulses.get(key,0.)) for key,j in pairs.items())
        self.contact_impulses=pairs
        return np.array([*raw[:3],a,vel[0]-vel[4]*cz,vel[1],vel[2]+vel[4]*cx,vel[4],impulse,off],dtype=float)

    def install(self):
        self.names=['Knob1','Knob2','Knob4','OvenDial']
        self.paths=['/World/'+n for n in self.names]
        self.mic=self.load('sensors').Mic()
        self.memory={}
        self.toss=[]
        self.steam=[]
        self.bridge()

    def attach(self):
        self.zero={n:self.host.read(n)[1].copy() for n in self.names}
        import omni.physics.tensors as tensors
        self.view=tensors.create_simulation_view('numpy',self.host.sid)
        self.jug=self.view.create_rigid_body_view('/World/SauceJug')
        if self.jug.count!=1:raise RuntimeError('bad measured jug')

    def read_dials(self):
        from scipy.spatial.transform import Rotation
        return {n:float(np.linalg.norm(Rotation.from_matrix(
                    self.host.read(n)[1]@r.T).as_rotvec())) for n,r in self.zero.items()}

    def passive(self,i,dt):pass
    def release(self):self.mic=None

    def observe(self,i,dt):
        s=self.state
        d=self.read_dials()
        if i==self.steps_per_tick-1:
            s.u[2]=220.*min(1.,d['OvenDial']/math.radians(129))
            s.u[4]=1950.*min(1.,d['Knob4']/math.radians(147))
            s.u[5]=228.*min(1.,d['Knob2']/math.radians(147))
            s.u[6]=98.*min(1.,d['Knob1']/math.radians(147))
        q=self.pose()
        self.advance(s.b,len(s.b),s.p,len(s.p),s.u,i,s.foot,s.strip,s.mode,s.pairs,len(s.pairs),s.loadpath,q)
        m=float(s.b[10,13]+s.p[s.p[:,6]==10,8].sum())
        if abs(m-self.mass)>1.e-8:
            self.jug.set_masses(np.array([[m]],'f'),np.array([0],'i'))
            self.mass=m
        d['jug_sample']=q
        if i==self.steps_per_tick-1:
            s.k+=1;s.elapsed+=.05
            if self.tick+1!=s.k:raise RuntimeError('material clock')
        return d

    def project(self):
        s=self.state
        p=s.p
        b=s.b
        packet=dict(tick=s.k,names=s.names,lots=s.lots,bodies=b[:,[0,1,2,3,4,5,6,7,12,18,19,20,21,23,22,24,25]].copy(),
            particles=p[:,[0,1,2,3,4,5,6,7,8,9,10,13,15,17,18,19,20,self.code.pkeys.index("roast"),self.code.pkeys.index("grill")]].copy(),
            sensors=s.u.tolist(),thermal_steps=int(s.k>0),elapsed=s.elapsed,contact=s.strip.max(axis=(0,2)))
        d=_solver(packet,self.memory)
        v=d['values']
        # First roll is an event clock. No displacement contributes no
        # elapsed time. Only off-water evaporation after draining qualifies.
        if 'toss'in self.memory and not self.toss:self.toss.append(self.memory['toss'])
        v['potato_toss_at_s']=sum(self.toss)
        if 'steam'in self.memory:self.steam.append(self.memory['steam'])
        v['steam_dry_g']=math.fsum(self.steam[-1:])
        oil=(p[:,7]==5)&(p[:,6]==4)
        if oil.any():raise RuntimeError('oil on tray requires surface integration')
        v['oil_on_potato_g']=float(p[oil,8].sum()*1000.)
        d['max_speed_m_s']=max(d['max_speed_m_s'] if len(d['served_ids']) else np.max(np.linalg.norm(p[:,3:6],axis=1)),
                np.max(np.linalg.norm(b[5:7,4:7],axis=1)))
        self.assist+=d['assist_N']
        w=p[self.water]
        d['jug']=dict(pose=b[10,:4],speed=b[10,4:8],tare_g=1000*b[10,13],mass_kg=self.mass,
                water_g=1000*w[:,8].sum(),water_by_support_g={str(int(j)):1000*w[w[:,6]==j,8].sum() for j in np.unique(w[:,6])},
                water_C=w[:,15].mean(),native_flow_count=int(np.count_nonzero(w[:,26])),pan_C=b[3,25])
        d.update(finger_m=[self.host.read('robot_fl_link'+j)[0] for j in ('7','8')],sensors=s.u,body_C=b[:,25],substeps=self.rows)
        return d

    def surface(self):
        self.ready()
        s=self.state
        path='/World/Reset_04C5/'
        temps={'Group005_element':s.u[1],'Group006_water':s.p[0,15]}
        for i,k in enumerate(('Group008_potato','Group009_leek','Group010_salmon','Group011_leaves'),1):
            temps[k]=np.mean(s.p[s.kinds==i,16])
        for name,i in [('water_pool',12),('jet',12),('cream_pool',6)]:
            m=self.meshes[name]
            if m.GetVisibilityAttr().Get()=='invisible':continue
            key=m.GetPrim().GetName()
            if name=='jet':
                mask=self.water&((s.p[:,6]<0)|(s.p[:,26]>0))
            elif name=='cream_pool':
                mask=(((s.p[:,7]==6)&(s.p[:,6]>0))|(self.water&np.isin(s.p[:,6],[3,4,5,6,21,22])))&(s.p[:,26]==0)
            else:mask=self.water&(s.p[:,6]==10)&(s.p[:,26]==0)
            if mask.any():temps[key]=np.average(s.p[mask,16],weights=s.p[mask,8])
        return {path+k:273.15+v for k,v in temps.items()}
    def listen(self):return self.mic.capture(self.state)


ISSUE = {'baby potato': ('g', 250.0), 'leek': ('count', 1.0), 'double cream': ('ml', 70.0), 'salmon fillet': ('count', 2.0), 'rocket': ('g', 40.0), 'potato water': ('ml', 750.0), 'sauce water': ('ml', 75.0), 'olive oil': ('tbsp', 2.0), 'capers': ('tbsp', 1.0), 'chives': ('tbsp', 1.0), 'salt': ('g', 1.0), 'black pepper': ('g', 0.2), 'extra capers': ('tsp', 1.0), 'extra chives': ('tsp', 1.0), 'garlic clove': ('count', 1.0)}

def num(x):
    if type(x) not in (int,float) or not math.isfinite(x):raise ValueError('non-numeric observation '+repr(x)[:50])
    return x


# Same material reductions as the selected 638 fish110 sensor projection.
def _solver(r,m):
    import numpy as np
    k=r['tick'];b=np.asarray(r['bodies']);p=np.asarray(r['particles']);u=r['sensors']
    dt=num(r['thermal_steps'])*.05
    if abs(r['elapsed']-m.get('elapsed',0.)-dt)>1.e-6:raise ValueError('thermal grid')
    m['elapsed']=r['elapsed']
    if k==0:
        if dt or r['names'][:7]!=['catch','pot','colander','pan','tray','plate0','plate1']:raise ValueError('invalid kitchen reset')
        m.update(names=np.array(r['lots']),initial=p[:,9]*1000,home=p[:,6],boil=0.,near=0.,garlic=0.,
                 roll=p[1:27,11],boiled=False,used=np.zeros(len(p),bool))
    if 'names'not in m:raise ValueError('need raw solver origin')
    kind=p[:,7];seat=p[:,6];mass=p[:,8]*1000;plate=np.isin(seat,[5,6])
    potato=kind==1;fish=kind==3
    if potato.sum()!=26 or fish.sum()!=2 or len(p)!=len(m['names']):raise ValueError('plant identity')
    # contact.cpp: immersion in previously boiling water, burner engaged. Include
    # recovery following cold food insertion. Near-boiling endpoints are separate.
    if p[0,12]>=99.9:m['boiled']=True
    submerged=b[2,2]<b[1,2]+u[11]and max(abs(b[2,:2]-b[1,:2]))<.02
    if submerged and m['boiled'] and u[4]>0 and (seat[potato]==2).all():
        m['boil']+=dt
        if p[0,12]>=99.9:m['near']+=dt
        m['drain_start']=float(p[potato,15].sum())
    if not submerged and u[21]>0 and (seat[potato]==2).all()and 'drain_start'in m:
        m['steam']=float(p[potato,15].sum()-m['drain_start'])*1000
    roast=num(u[17])-num(u[18])
    if roast>0 and np.max(np.abs(p[potato,11]-m['roll']))>.01 and (seat[potato]==4).any():
        m.setdefault('toss',roast)
    m['roll']=p[potato,11]
    if b[3,16]>58 and ((kind==11)&(seat==3)).any() and not ((kind==6)&(seat==3)).any():
        m['garlic']+=dt
    # Oil-only coat from film.deposit applied to actual tray potato area.
    if 'potato_oil_film_m'in r:
        oil=float(np.dot(np.asarray(r['potato_oil_film_m']),np.pi*2.9*p[potato&(seat==4),10]**2)*910000)
        if oil>0:m['coat']=oil
    ok=fish&(p[:,13]>=.99)
    plated=ok&plate
    v=dict(raw_salmon=int((fish&(p[:,13]==0)).sum()),cooked_salmon=int(ok.sum()),
           cooked_potato_g=float(mass[potato]@p[potato,13]),raw_fish_g=float(mass[fish&~ok].sum()),
           potato_boil_s=m['boil'],potato_roast_s=roast,garlic_fry_s=m['garlic'],drain_ml=1000*num(u[21]),
           # contact.cpp 525–526 updates this only on the oven tray below the grill onset.
           fish_roast_J=float(p[fish,17].sum()),fish_on_tray=int((seat[fish]==4).sum()),
           oven_s=float(u[17]),grill_s=float(u[18]),grill_heat_J=float(p[fish,18].sum()),softened_leek_g=float(mass[kind==2]@p[kind==2,13]),
           cooked_salmon_servings=len(set(seat[plated])))
    if 'toss'in m:v['potato_toss_at_s']=m['toss']
    if 'steam'in m:v['steam_dry_g']=m['steam']
    if 'coat'in m:v['oil_on_potato_g']=m['coat']
    for key,kinds in [('leek_sauce_g',[2,6,12]),('plated_chives_g',[8]),('plated_capers_g',[7]),('plated_rocket_g',[4])]:
        v[key]=float(mass[plate&np.isin(kind,kinds)].sum())
    lots={};m['used']|=seat!=m['home']
    if submerged:m['used']|=kind==0
    scale={'leek':129.6,'double cream':.99,'olive oil':13.65,'capers':10.,'chives':3.1,
           'extra capers':3.4,'extra chives':1.15,'garlic clove':4.6}
    for name,(unit,q)in ISSUE.items():
        mask=m['names']==name.replace(' ','_')
        g=m['initial'] if name!='salmon fillet' else np.ones(len(p))
        issued=float(g[mask].sum())/scale.get(name,1.)
        used=float(g[mask&m['used']].sum())/scale.get(name,1.)
        lots[name]=dict(unit=unit,issued=issued,used=used,remaining=issued-used)
    e=dict(material_s=r['elapsed'],solver='fish110 C++',near_boil_endpoints_s=m['near'],water_C=p[0,12].item(),
           fish_roast_J=p[fish,17].tolist(),core_C=p[fish,12].tolist(),fish_set=p[fish,13].tolist(),
           plate_load_N=b[5:7,13].tolist(),strip_contacts=r['contact'])
    d=dict(tick=k,values=v,lots=lots,served_ids=['fish'+str(i) for i in np.flatnonzero(plated)],evidence=e,
       min_support_N=float(b[5:7,13].min()))
    d['assist_N']=float(np.linalg.norm(b[b[:,8]>0,9:12],axis=1).sum())
    if plate.any():d['max_speed_m_s']=float(np.linalg.norm(p[plate,3:6]+b[seat[plate].astype(int),4:7],axis=1).max())
    return d
