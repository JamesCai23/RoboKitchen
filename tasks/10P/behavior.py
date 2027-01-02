"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='10P'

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
        # Compile the two native extensions from the selected source in a new episode.
        import shutil,subprocess,mujoco
        base=Path(h.root)/'native-orchard110'
        shutil.copytree(self.folder,base,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        opts=['g++','-O3','-fPIC','-ffp-contract=off','-shared','-std=c++17']
        mj=Path(mujoco.__file__).resolve().parent
        assert mujoco.__version__=='3.8.0'
        subprocess.run(opts+['surface.cpp','-o','surface.so'],cwd=base,check=True)
        subprocess.run(opts+['-I'+str(mj/'include'),'loads.cpp','-L'+str(mj),'-Wl,-rpath,'+str(mj),
                             '-l:libmujoco.so.3.8.0','-o','loads.so'],cwd=base,check=True)
        self.folder=base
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

from collections import deque
import mujoco as mj
def require(test, what):
    if not test:
        raise ValueError("10P " + what)


def array(value, shape):
    a = np.asarray(value)
    require(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
            f"invalid measurement (expected {shape})")
    return a


def floors(samples):
    """Normal impulse per 50 ms on each food body, in N after division by dt."""
    loads = np.zeros((2, 30))
    for contacts in samples:
        for box, actor, normal, up, separation in contacts:
            require(box in (0, 1) and 0 <= actor < 30 and 0 <= normal < math.inf
                    and abs(up) <= 1.000001 and math.isfinite(separation), "floor contact")
            loads[box, actor] += normal * max(up, 0.)
    return loads / len(samples)


def force_norm(loads):
    return sum(math.hypot(*force) for _, _, force in loads)


def loads_at_tick(m, r, tick, cpu):
    if not tick:
        require(not m["grips"] and (not any(m["torque_Nm"]) if cpu else not m["applied"]),
                "actuated reset")
        assist = sum(math.hypot(*f) for f in array(m["F"], (36, 3)))
        return assist, floors([m["floor"]]), array(m["support"], (2,))
    require(len(m["food_floor"]) == len(m["grip_N"]) == 24, "missing substep")
    grip = [sum(math.hypot(x, y, z) for _, x, y, z in step) for step in m["grip_N"]]
    require(all([i for i, *_ in sample] == r["grip"] for sample in m["grip_N"]),
            "fixture receipt mismatch")
    if cpu:
        # Bench applies torque directly. Use the selected appliance lever
        # arms (Native.Appliances.step) to express the loads in newtons.
        trace = array(m["bench_trace"], (24, 6))
        require(np.array_equal(trace[-1, 2:4], r["door_valve"]) and
                np.array_equal(trace[-1, :2], r["hinge_Nm"]), "appliance receipt mismatch")
        hinge = abs(trace[:, 0]) / .30 + abs(trace[:, 1]) / .09
    else:
        require(len(m["hinge_loads"]) == 12 and m["hinge_loads"][-1] == r["applied"],
                "appliance receipt mismatch")
        # Each applied PhysX force spans two payload substeps.
        hinge = [force_norm(sample) for sample in m["hinge_loads"] for _ in range(2)]
    assist = float(max(g + h for g, h in zip(grip, hinge)))
    shelf = array(m["liner_N"], (24, 2))
    require(np.array_equal(shelf[-1], r["liner_N"]) and
            np.array_equal(array(m["pad_N"], (24, 2))[-1], r["N"]), "support timing")
    return assist, floors(m["food_floor"]), shelf.mean(axis=0)



# Observer from work/judge601/candidate/task/meter601.py, bound only to the native hinge backend.
class Meter:
    def __init__(self, t):
        self.bottom = t.m.body_geomadr[t.ii[30:32]].copy()
        self.force = np.empty(6)
        self.hinge = []
        self.grips = []
        self.feet = []
        self.plates = []
        self.reaction = []

    def geometry(self, t):
        return dict(revision='orchard110', task='10P', origins=[a['lot'] for a in t.food],
                    actors=t.order, tray_m=TRAY, marks_m=MARK, core_m=DRAIN, pan_m=PAD,
                    waiting_m=WAIT, offsets_m=[a['offset'] for a in t.food],
                    bottom_geoms=self.bottom, gravity=t.m.opt.gravity,
                    bonds=t.jointIds, dt_s=t.m.opt.timestep)

    def before_loads(self, t):
        # C++ prepare has just applied bounded grip forces. Gaskets, pan,
        # water jet and cutting reactions have not been added to ext yet.
        self.grips.append([[int(i), *t.ext[i].tolist()] for i in t.grip])

    def contact(self, t):
        # Unrounded normal load on food from each actual box floor.
        c=t.d.contact
        geom=c.geom
        rows=[]
        for j,bottom in enumerate(self.bottom):
            for k in np.flatnonzero((geom[:,0]==bottom)|(geom[:,1]==bottom)):
                side=int(geom[k,0]==bottom)
                i=int(t.actor[geom[k,side]])
                if i>=30:continue
                mj.mj_contactForce(t.m,t.d,int(k),self.force)
                rows.append([j,i,float(self.force[0]),float(c.frame[k,2])*(2*side-1),
                             float(c.dist[k])])
        return rows

    def after_solve(self, t):
        self.feet.append(t.padN.tolist())
        self.plates.append(t.worker.support[:,0].tolist())
        self.reaction.append(self.contact(t))

    def read(self, t):
        row=dict(tick=t.tick, time_s=t.d.time, substeps=t.sample,
                 actual_kg=t.m.body_mass[t.ii], mixed_wash_g=t.mix, error_g=t.error,
                 bonds_active=t.d.eq_active[np.asarray(sum(t.jointIds,[]))],
                 pan_z_m=t.d.qpos[t.panQ], pan_m_s=t.d.qvel[t.panQ],
                 speed_m_s=t.d.qvel[t.ix], rotation_rad_s=t.d.qvel[t.ri],
                 hinge_loads=self.hinge, grip_N=self.grips, pad_N=self.feet,
                 liner_N=self.plates, food_floor=self.reaction,
                 seal_compression_m=t.compression, blade_J=[a[:,1] for a in t.fracture])
        cpu=False
        if cpu:
            row['hinge_steps']=self.hinge_count
            row['bench_trace']=row.pop('hinge_loads')
        if t.tick:
            assert all(len(x)==24 for x in (self.feet,self.plates,self.grips,self.reaction))
            assert len(self.hinge)==(24 if cpu else 12)
            row['pan_samples_g']=t.load_history[(t.sample-24+np.arange(24))%240]
        else:
            row.update(reset=self.geometry(t), F=t.ext, grips=list(t.grip),
                       floor=self.contact(t), contacts=t.contacts(), support=t.shelfN,
                       pad=t.padN, display=t.reading(), tare_g=t.tares, gross_g=t.gross,
                       net_g=t.net, dose=t.dose, film_g=t.wet, supply_ml=t.water,
                       drain_g=t.ran, evap_g=t.evap, thermal_box=t.tbox,
                       physical_steps=t.sample)
            if cpu:
                row['torque_Nm']=t.torque
            else:
                row.update(applied=t.dr.load,tensor_steps=t.dr.tensor_steps,
                           scene_fetches=t.dr.fetches,sim_hinges=t.dr.t)
        self.grips,self.hinge,self.feet,self.plates,self.reaction=[],[],[],[],[]
        return row


class FingerContacts:
    """Partitioned contact solve using the mobile robot's actual fingertip boxes.
    One short-interval free body per measured fingertip. The payload owns
    contacts with food and tools, PhysX owns joints, drives and kitchen.
    """
    keys=tuple('robot_'+side+'_link'+str(i) for side in ('fl','fr') for i in (7,8))
    def __init__(self,h):
        from pxr import UsdGeom as G,PhysicsSchemaTools as T
        from scipy.spatial.transform import Rotation
        import carb
        self.host=h;self.vec=carb.Float3;self.Rotation=Rotation
        self.ident=[T.sdfPathToInt('/World/'+s) for s in self.keys]
        self.xml=''
        self.rows=[];self.impulses=[]
        def fmt(v):return ' '.join(str(float(x)) for x in v)
        for key in self.keys:
            body=h.stage.GetPrimAtPath('/World/'+key)
            mass=P.MassAPI(body).GetMassAttr().Get()
            boxes=[]
            for p in body.GetAllChildren():
                if not p.HasAPI(P.CollisionAPI) or not P.CollisionAPI(p).GetCollisionEnabledAttr().Get():continue
                if not p.IsA(G.Cube):raise ValueError('unexpected finger collider '+str(p.GetPath()))
                mat=np.asarray(G.Xformable(p).GetLocalTransformation())
                if not np.allclose(mat[:3,:3],np.diag(np.diag(mat)[:3])):raise ValueError('rotated finger shape')
                boxes.append((mat[3,:3],abs(np.diag(mat)[:3])*G.Cube(p).GetSizeAttr().Get()))
            if not boxes or mass<=0:raise ValueError('finger collision geometry or mass missing')
            weights=np.array([np.prod(size) for _,size in boxes]);weights*=mass/weights.sum()
            center=sum(m*x for (x,s),m in zip(boxes,weights))/mass
            I=np.zeros((3,3))
            for (x,s),m in zip(boxes,weights):
                r=x-center
                I+=m*(np.diag((s@s-s*s)/12)+np.eye(3)*(r@r)-np.outer(r,r))
            inertia=fmt([*np.diag(I),I[0,1],I[0,2],I[1,2]])
            self.xml+=f'<body name="{key}" pos="0 0 -10" gravcomp="1"><freejoint/><inertial mass="{mass}" pos="{fmt(center)}" fullinertia="{inertia}"/>'
            for x,size in boxes:
                self.xml+=f'<geom type="box" size="{fmt(size/2)}" pos="{fmt(x)}" contype="0" conaffinity="2"/>'
            self.xml+='</body>'
    def bind(self,m,d,actors):
        self.m,self.d=m,d
        self.bid=np.array([m.body(key).id for key in self.keys])
        self.q=m.jnt_qposadr[m.body_jntadr[self.bid],None]+np.arange(7)
        self.v=m.jnt_dofadr[m.body_jntadr[self.bid],None]+np.arange(6)
        self.owners=np.full(m.ngeom,-1,dtype=int)
        for i,bid in enumerate(self.bid):self.owners[m.geom_bodyid==bid]=i
        self.targets={m.body(key).id:key for key in actors}
        self.names=[self.targets.get(int(b)) for b in m.geom_bodyid]
        self.last=None
    def update(self,dt):
        p,R=map(np.array,zip(*(self.host.read(x) for x in self.keys)))
        q=self.Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
        self.d.qpos[self.q]=np.c_[p,q]
        if self.last is None:self.d.qvel[self.v]=0.
        else:
            a,U=self.last
            omega=self.Rotation.from_matrix(U.transpose(0,2,1)@R).as_rotvec()/dt
            self.d.qvel[self.v]=np.c_[(p-a)/dt,omega]
        self.last=p,R
    def record(self,substep):
        c=self.d.contact;owners=self.owners[c.geom]
        for k in np.flatnonzero((owners>=0).any(axis=1)):
            side=int(owners[k,1]>=0)
            i=owners[k,side]
            key=self.names[c.geom[k,1-side]]
            if key is None:raise RuntimeError('unexpected gripper contact')
            f=np.empty(6);mj.mj_contactForce(self.m,self.d,int(k),f)
            if f[0]<=0:continue
            # MuJoCo local contact force is on geom2, rows are the world basis.
            J=(2*side-1)*self.m.opt.timestep*(f[:3]@c.frame[k].reshape(3,3))
            pos=c.pos[k].copy()
            if not np.all(np.isfinite(J)):raise ValueError('nonfinite impulse')
            self.impulses.append((i,key,pos,J))
            self.rows.append([int(substep),self.keys[i],key,*pos,*J])
    def flush(self,dt):
        h=self.host
        for i,key,p,J in self.impulses:
            h.sim.apply_force_at_pos(h.sid,self.ident[i],self.vec(*(J/dt).tolist()),self.vec(*p.tolist()),'Force')
            pair=tuple(sorted((self.keys[i],key)))
            prior=h.hits.get(pair,(0.,None))[0]
            h.hits[pair]=float(prior+np.linalg.norm(J)),tuple(p.tolist())
        self.impulses.clear()

class Adapter(Station):
    def contact_model(self,xml):
        import xml.etree.ElementTree as et
        tree=et.fromstring(xml)
        world=tree.find('worldbody')
        # Add a bit to payload contype for finger-only collision pairs.
        for b in world.findall('body'):
            key=b.get('name')
            if key in ('pan0','pan1'):continue
            for geom in b.findall('geom'):geom.set('contype','3')
            if key in ('comb','punch'):
                z,width=(.052,.162) if key=='comb' else (.102,.102)
                # Bridge and handle follow look.py. They contact fingertips
                # only. The native end feet, blade equations and stops remain.
                et.SubElement(b,'geom',type='box',pos=f'0 0 {z+.004}',size=f'{width/2} .021 .004',contype='2',conaffinity='0')
                et.SubElement(b,'geom',type='cylinder',pos=f'0 0 {z+.035}',size='.012 .0565',quat='.7071067811865476 0 .7071067811865476 0',contype='2',conaffinity='0')
        for b in et.fromstring('<root>'+self.fingers.xml+'</root>'):world.append(b)
        return mj.MjModel.from_xml_string(et.tostring(tree,encoding='unicode'))

    steps_per_tick=12
    def install(self):
        from scipy.signal import lfilter
        import cv2
        cv2.setNumThreads(1)
        h=self.host
        M=self.module('model')
        self.fingers=FingerContacts(h)
        import inspect,textwrap
        # Rebind only the episode-local model constructor. No writes to source.
        src=textwrap.dedent(inspect.getsource(M.Kitchen.__init__))
        marker="mj.MjModel.from_xml_string(xml)"
        assert src.count(marker)==1
        scope=dict(vars(M),coupled654=self.contact_model)
        exec(compile(src.replace(marker,'coupled654(xml)'),M.__file__,'exec'),scope)
        M.Kitchen.__init__=scope['__init__']
        globals().update((k,getattr(M,k)) for k in ('TRAY','MARK','DRAIN','PAD','WAIT'))
        self.t=self.module('drive').State(M.make(),'robot')
        self.t.permit=False
        t=self.t
        self.fingers.bind(t.m,t.d,t.order)
        # Check both physical cutters against every corresponding lot, using
        # the native XY, depth, axial speed and positive work conditions.
        # No blade selection by the controller and no blade phase.
        w=type(t.worker)
        src=textwrap.dedent(inspect.getsource(w.step))
        old='if t.blade is not None:t.edge(self.pos,t.ext,sub)'
        assert src.count(old)==1
        scope=dict(w.step.__globals__)
        src=src.replace(old,'for lot in range(4):t.edge654(self.pos,t.ext,sub,lot)')
        exec(compile(src,w.step.__code__.co_filename,'exec'),scope)
        w.step=scope['step']
        src=textwrap.dedent(inspect.getsource(type(t).edge))
        assert src.count('l=self.blade')==1
        scope=dict(type(t).edge.__globals__)
        exec(compile(src.replace('def edge(self,p,f,sub):','def edge654(self,p,f,sub,l):').replace('l=self.blade',''),type(t).edge.__code__.co_filename,'exec'),scope)
        type(t).edge654=scope['edge654']
        self.meter=Meter(self.t)
        self.eye=self.module('look').Scene(h.stage,self.t,Path(h.root))
        self.sound=self.subset('sensors',{'Microphone'},dict(np=np,math=math,lfilter=lfilter)).Microphone()
    def attach(self):
        # One shared 240 Hz PhysX kitchen. The unactuated aperture and paddle
        # are read back after the original appliance step. No target torques.
        h=self.host
        native=self.subset('native',{'Appliances'},dict(np=np,math=math))
        self.t.dr=native.Appliances(h.stage)
        assert self.t.dr.sid==h.sid
    def start(self):
        t=self.t
        self.fingers.update(1/240)
        mj.mj_forward(t.m,t.d)
        if np.any(self.fingers.owners[t.d.contact.geom]>=0):raise RuntimeError('finger intersects stock at reset')
        self.seen=set()
        self.archive=deque(maxlen=240)
        self.hit=np.zeros(30)
        self.previous=None
        self.geom=None
        self.cal={'actors':t.order,'parts':[a['lot'] for a in t.food],'fresh_kg':t.startmass,
                  'prep_hinge_probe_s':t.dr.t}
        self.snapshot()
    def scale(self):
        # Keep readings by identity. All 240 pan samples must be stable.
        t=self.t
        if t.sample<240:return
        p=t.pos()
        for j,mark in enumerate(PAD):
            rel=p[:30]-p[30+j]
            inside=(abs(rel[:,0])<.122)&(abs(rel[:,1])<.098)&(rel[:,2]>.003)&(rel[:,2]<TRAY)
            if math.dist(p[30+j],mark)>.02 or np.ptp(t.load_history[:,j])>1. or t.padN[j]<=0:continue
            g=t.reading()[j]
            food=t.m.body_mass[t.ii[:30]][inside].sum()*1000.
            empty=t.m.body_mass[t.ii[30+j]]*1000.
            if abs(g-empty-food)>1.:continue
            if not np.any(inside):
                t.tares[j]=g
            elif t.tares[j]>0:
                t.gross[j]=g
                t.net[j]=g-t.tares[j]
                t.error[j]=abs(t.net[j]-food)
    def advance(self):
        t=self.t
        if t.grip or t.permit or t.curve or t.hold is not None or t.blade is not None:
            raise RuntimeError('external actuator')
        self.scale()
        t.interval=self
        t.step()
        eye,rot=self.host.base_pose()
        self.pcm=self.sound.sample(t,(self.ears().mean(axis=0),np.stack([-rot[:,1],rot[:,2],rot[:,0]]),None))
    def run(self,t,ids):
        assert not len(ids)
        g=self.fingers
        g.rows.clear()
        # Explicit partition. Each pair of real 480 Hz solves
        # is followed by one 240 Hz PhysX update with the exact reaction.
        for i in range(24):
            if not i%2:t.hinges()
            self.meter.before_loads(t)
            t.worker.step(i,t.dr.angle[1],t.dr.speed[0])
            g.record(i)
            self.meter.after_solve(t)
            if i%2:
                g.flush(1/240)
                t.hinges()
                g.update(1/240)
                self.meter.hinge.append(t.dr.load)
            if t.dr.load or t.grip or np.any(t.torque):raise RuntimeError('appliance load')
        t.peak=float(t.worker.peak[0])
        t.maxv=float(t.worker.peaks[0])
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.t.tick
        self.snapshot()
    def target_pose(self):
        a=self.t.dr.angle[0]
        # Centre of the vertical handle on the selected FreshDoor rigid actor.
        return [2.707-.112*math.cos(a)-.309*math.sin(a),-3.239-.112*math.sin(a)+.309*math.cos(a),1.113]
    def surface(self):
        t=self.t
        return {'/World':273.15+t.ambient,'/Prep':273.15+t.ambient,
                **{'/Prep/'+name:273.15+float(t.temp[i,0]) for i,name in enumerate(t.order[:30])},
                **{'/Prep/box'+str(i):273.15+t.tbox[i] for i in range(2)}}
    def sync_display(self):
        if self.display!=self.tick:
            self.eye.publish(self.t)
            self.display=self.tick
    def close(self):
        if hasattr(self.t.dr,'view'):self.t.dr.view.invalidate()
    def snapshot(self):
        # Synchronous equivalent of the 638 t10P projection: no branch or command phase labels.
        state=self.t
        tick=self.tick
        m=plain(self.meter.read(state))
        r=plain(dict(tick=tick,p=state.pos(),thermal=state.temp,v=state.d.qvel[state.ix],
            initial=state.startmass,angle=state.dr.angle,t_s=state.d.time,door_valve=state.dr.angle,
            applied=state.dr.load,grip=list(state.grip),liner_N=state.shelfN,N=state.padN,
            display=state.reading(),jet_steps=state.jet_tick,physical_steps=state.sample,
            tensor_steps=state.dr.tensor_steps,scene_fetches=state.dr.fetches,sim_hinges=state.dr.t,
            film_g=state.wet,contacts=state.contacts(),dose=state.dose,supply_ml=state.water,
            evap_g=state.evap,drain_g=state.ran,tare_g=state.tares,gross_g=state.gross,net_g=state.net))
        cal=self.cal
        task,revision=TASK,'orchard110'
        cpu=False
        names,origins=cal["actors"],cal["parts"]
        groups = [list(range(8)), list(range(8, 16)), list(range(16, 23)), list(range(23, 30))]
        lots = ["cucumber1", "cucumber2", "pear1", "pear2"]
        expected = [f"C{j}_{k}" for j in range(2) for k in range(8)]
        for j in range(2):
            expected.extend([f"P{j}_{k}" for k in range(6)] + [f"K{j}"])
        require(names == expected + ["box0", "box1", "lid0", "lid1", "comb", "punch"]
                and origins == [lot for lot, group in zip(lots, groups) for _ in group],
                "material lineage")
        cores = (names.index("K0"), names.index("K1"))
        edible = [i for i in range(30) if i not in cores]
        fresh = array(cal["fresh_kg"], (30,))

        retrieved,history,hit,previous=self.seen,self.archive,self.hit,self.previous
        lot_index = [lots.index(origin) for origin in origins]
        if tick:geom=self.geom
        if tick:
            marks = array(geom["marks_m"], (2,3))
            drain = array(geom["core_m"], (2,3))
            tare_diff=self.tare_diff
        require(type(r["tick"]) is int and tick == r["tick"] == m["tick"]
                and m["substeps"] == tick * 24 and abs(m["time_s"] - tick / 20) < 1e-7,
                f"control gap or clock at {tick}")
        p = array(r["p"], (36, 3))
        temperature = array(r["thermal"], (30, 4))
        v = array(m["speed_m_s"], (36, 3))
        mass = array(m["actual_kg"], (36,))
        require((mass > 0).all(), "material mass")
        bonds = np.asarray(m["bonds_active"])
        require(bonds.shape == (26, 3) and np.isin(bonds, (0, 1)).all()
                and (bonds == bonds[:, :1]).all(), "broken constraint receipt")
        joined = bonds[:, 0].astype(bool)
        work = np.concatenate(m["blade_J"])
        require(work.shape == (26,) and np.isfinite(work).all()
                and (work[~joined] > 0).all(), "no fracture work for opened bond")
        if not tick:
            geom = m["reset"]
            require((geom["task"], geom["revision"]) == (task, revision)
                    and geom["actors"] == names and geom["origins"] == origins
                    and geom["dt_s"] == 1/480, "reset calibration")
            require(joined.all() and not work.any() and not v.any()
                    and np.array_equal(r["initial"], fresh)
                    and np.array_equal(mass[:30], fresh) and not any(m["dose"])
                    and not any(m["tare_g"] + m["net_g"] + m["gross_g"])
                    and (p[:30, 0] > 2.865).all() and (p[:30, 1] < -2.90).all(),
                    "expected intact cold stock at reset")
            marks = array(geom["marks_m"], (2, 3))
            drain = array(geom["core_m"], (2, 3))
            tare_diff = float(abs(mass[30] - mass[31]) * 1000)
            door = r["angle"][0]
            data = m
        else:
            require(r["t_s"] == m["time_s"] and np.array_equal(v, r["v"]),
                    f"solver mismatch at {tick}")
            door = r["door_valve"][0]
            data = r
            samples = array(m["pan_samples_g"], (24, 2))
            pan_z = array(m["pan_z_m"], (2,))
            require(np.allclose(samples[-1], -3400*pan_z/9.81*1000-185, rtol=0, atol=1e-8),
                    f"pan compression at {tick}")
            history.extend(samples)
            for jet in r["jet_steps"]:
                require(len(jet["hit_ml"]) == len(jet["ids"]), "spray receipt")
                for i, ml in zip(jet["ids"], jet["hit_ml"]):
                    require(0 <= i < 30 and ml >= 0, "jet contact")
                    hit[i] += ml
            if len(history) == 240:
                require(np.allclose(np.mean(history, axis=0), r["display"], atol=1e-8, rtol=0),
                        f"load cell history at {tick}")
        require(data["physical_steps"] == 24*tick, f"payload clock at {tick}")
        if cpu:
            require(m["hinge_steps"] == 24*tick and cal["dt_s"] == 1/480,
                    f"bench clock at {tick}")
        else:
            require(data["tensor_steps"] + data["scene_fetches"] == 12*tick and
                    abs(data["sim_hinges"] - cal["prep_hinge_probe_s"] - tick/20) < 1e-7,
                    f"appliance clock at {tick}")
        assist, support, shelf = loads_at_tick(m, r, tick, cpu)
        require(math.isfinite(assist) and np.allclose(
            fresh * 1000 + array(data["film_g"], (30,)), mass[:30] * 1000,
            atol=1e-9, rtol=0), "film or actuator receipt")
        on_board = {x if y == "board" else y for x, y, force, *_ in data["contacts"]
                    if (x == "board" or y == "board") and force > 0}
        attached = set()
        for lot, group, links in zip(lots, groups, np.split(joined, (7, 14, 20))):
            if (p[group, 0] < 2.707).all() and any(names[i] in on_board for i in group):
                retrieved.add(lot)
            for i, j, live in zip(group, group[1:], links):
                if live:
                    attached.update((i, j))
        # Same envelope and divider faces as Kitchen and State.result.
        rel = p[None, :30, :] - p[30:32, None, :]
        inside = ((abs(rel[:, :, 0]) < .122) & (abs(rel[:, :, 1]) < .098)
                  & (rel[:, :, 2] > .003) & (rel[:, :, 2] < geom["tray_m"]))
        items = {}
        for i in edible:
            zone = "-"
            reaction = support[:, i].sum()
            for j, label in enumerate("ab"):
                if inside[j, i] and i not in attached:
                    x = rel[j, i, 0]
                    if x < -.033 or x > -.029:
                        reaction = support[j, i]
                        zone = f"box_{label}_" + ("cucumber" if x < -.033 else "pear")
            items[names[i]] = dict(kind="round" if names[i][0] == "C" else "pear_wedge",
                                   origin=origins[i], zone=zone, support_N=float(reaction))
        dose = array(data["dose"], (4,))
        require(np.allclose(np.bincount(lot_index, weights=hit), dose, rtol=0, atol=1e-8),
                f"rinse dose at {tick}")
        water_error = abs(data["supply_ml"] + fresh.sum() * 1000 - data["drain_g"]
                          - data["evap_g"] - mass[:30].sum() * 1000)
        values = dict(pears=len(set(origins[i] for i in cores)),
                      cucumbers=len(set(origins[i] for i in edible if names[i][0] == "C")),
                      max_food_C=float(temperature.max()), min_food_C=float(temperature.min()),
                      min_tare_difference_g=tare_diff, retrieved_count=len(retrieved),
                      door_deg=abs(math.degrees(door)), joined_cuts=int(joined.sum()),
                      removed_cores=sum(i not in attached and math.dist(p[i, :2], drain[j, :2]) < .026
                                        for j, i in enumerate(cores)),
                      core_on_food_g=sum(float(mass[i]*1000) for i in cores if inside[:, i].any()),
                      cucumber_rinse_ml=float(dose[:2].sum()), pear_rinse_ml=float(dose[2:].sum()),
                      balance_error_g=float(water_error), mixed_wash_g=m["mixed_wash_g"],
                      scale_error_g=float(array(m["error_g"], (2,)).max()))
        # The controller latches a real 240-sample pan reading between
        # controls. Verify the preceding sample and retain the actual
        # registers, including their unissued reset state.
        for j, label in enumerate("ab"):
            tare, net, gross = (data[field][j] for field in ("tare_g", "net_g", "gross_g"))
            if previous is not None:
                for field, reading in (("tare_g", tare), ("gross_g", gross)):
                    if reading != previous[field][j]:
                        require(len(history) == 240 and abs(previous["display"][j]-reading) < 1e-8,
                                f"unsubstantiated pan reading at {tick}")
                if net != previous["net_g"][j] or gross != previous["gross_g"][j]:
                    require(abs(gross-tare-net) < 1e-8, "net register mismatch")
            lid = p[32+j] - p[30+j]
            # Vertical gap per State.result and separate lateral seat error.
            values[f"lid_{label}_gap_mm"] = 1000*max(0., float(lid[2])-geom["tray_m"])
            values[f"lid_{label}_offset_mm"] = 1000*math.hypot(lid[0], lid[1])
            values[f"shelf_offset_{label}_mm"] = 1000*math.dist(p[30+j], marks[j])
            values[f"tare_{label}_g"] = tare
            values[f"net_{label}_g"] = net
        previous = data

        self.tare_diff=tare_diff
        self.geom=geom
        self.previous=data
        arm=self.contacts()
        self.packet=plain(dict(tick=tick,values=values,items=items,assist_N=assist+sum(arm.values()),
                          support_N=float(shelf.min()),max_speed_m_s=float(np.linalg.norm(v[:34],axis=1).max()),
                          robot_contact_N=arm,finger_impulses_Ns=self.fingers.rows,
                          payload_names=state.order,payload_m=p,blade_work_J=work,hinge_angle_rad=state.dr.angle,hinge_speed=state.dr.speed,
                          physical_steps=state.sample,hinge_steps=state.dr.tensor_steps+state.dr.fetches))
