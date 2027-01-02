"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='07C5'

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

import json,subprocess

def require(valid,msg):
    if not valid:raise ValueError(msg)
import mujoco as mj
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

class FoodInterface:
    """At each native 240 Hz substep solve normal and friction impulses
    for a set of translation-only collision shapes with native masses.
    No second gravity field, floor, actuator or pose servo in this solve.
    """
    def __init__(self,h,names,masses,shapes,assets=''):
        self.g=FingerContacts(h)
        self.names=names
        self.mass=np.array(masses)
        body=''
        for key,mass,shape in zip(names,masses,shapes,strict=True):
            body+=f'<body name="{key}"><inertial mass="{mass}" pos="0 0 0" diaginertia=".001 .001 .001"/>'
            for axis in ('1 0 0','0 1 0','0 0 1'):body+=f'<joint type="slide" axis="{axis}"/>'
            body+=shape+'</body>'
        xml=f"""<mujoco><compiler inertiafromgeom="false"/>
        <option timestep="{1/240}" gravity="0 0 0" solver="Newton" iterations="30" tolerance="1e-9" impratio="2">
        <flag autoreset="disable"/></option>
        <default><geom solref=".013 1" solimp=".966 .989 .0005" friction=".73 .002 .0001" condim="3" contype="3" conaffinity="1"/></default>
        <asset>{assets}</asset><worldbody>{body}{self.g.xml}</worldbody></mujoco>"""
        self.m=m=mj.MjModel.from_xml_string(xml)
        self.d=mj.MjData(m)
        self.g.bind(m,self.d,names)
        self.n=len(names)
        self.q=self.d.qpos[:3*self.n].reshape(self.n,3)
        self.v=self.d.qvel[:3*self.n].reshape(self.n,3)
    def start(self,pos):
        self.g.update(1/240)
        self.q[:]=pos
        mj.mj_forward(self.m,self.d)
        if np.any(self.g.owners[self.d.contact.geom]>=0):raise RuntimeError('finger overlap on reset')
        if self.d.ncon and min(self.d.contact.dist)<-.0001:
            raise RuntimeError(('shape intersection',self.d.contact.geom.tolist(),self.d.contact.dist.tolist()))
    def solve(self,index,pos,vel):
        self.q[:]=pos
        self.v[:]=vel
        mj.mj_step(self.m,self.d)
        self.g.record(index)
        if self.d.warning.number.any():raise RuntimeError('collision solve warning')
        return self.mass[:,None]*(self.v-vel)

class Adapter(Station):
    steps_per_tick=4
    links=['BakeDoor','BakeSelect','WaterValve']
    def install(self):
        subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(self.folder/'skin.cpp'),'-o','skin.so'],check=True)
        sys.path.insert(0,str(self.folder))
        import stage,workflow
        stage.ROOM=self.refs/'runtime/scenes/kitchen_07'
        self.src=workflow
        self.batch=b=workflow.Batch()
        b.name='reset'
        b.force=0.
        b.live=self
        self.scene=stage.Stage(self.host.stage,b)
        self.sound=self.subset('capture',{'Mic'},vars(workflow)).Mic()
        self.stops=[set() for _ in b.food]
        self.first=None
        # Convex envelopes sampled from each native raw tuber's actual section field.
        names=[];assets='';shapes=[]
        for i,a in enumerate(b.food):
            name=f'Tuber{i:02d}'
            names.append(name)
            u=np.linspace(-1.,1.,17)[:,None]
            theta=np.arange(28)*(2.*math.pi/28.)
            y,z=a.ring(u,theta)
            v=np.stack(np.broadcast_arrays(a.a*u,y,z),axis=-1)
            assets+=f'<mesh name="{name}" vertex="'+' '.join(str(x) for x in v.ravel())+'"/>'
            shapes.append(f'<geom type="mesh" mesh="{name}"/>')
        self.contact654=FoodInterface(self.host,names,[b.mass(i) for i in range(13)],shapes,assets)
        self.receipt=None
        self.stock=dict(shaker=b.h.shaker,oil_reserve=b.h.reserve,feet=b.p.copy())
        self.cal=json.loads((self.folder.parent/'amounts.json').read_bytes())['lots']
    def start(self):
        self.contact654.start(self.batch.p[:13])
        self.batch.angles=self.read()
        self.snapshot()
    def read(self):
        from scipy.spatial.transform import Rotation
        q=np.array([Rotation.from_matrix(self.host.read(n)[1]).magnitude() for n in self.links])
        return np.clip(np.degrees(q)/np.array([70.,97.,72.]),0.,1.)
    def advance(self):
        b=self.batch
        W=self.src
        h=self.host
        a=self.contact654
        if np.any(b.command) or b.holding!=-1 or b.grip or b.guides:raise ValueError('foreign drive')
        b.name='physical'
        b.audio.fill(0.)
        b.force=b.work=b.reaction=b.drag=b.torque=b.limit=b.press=0.
        b.audio[7]=0.
        a.g.rows.clear()
        # Use the native released-body equations. Only contact impulses
        # participate. Never call the scripted segment or set a grasp target.
        for i in range(13):
            if b.dish.free[i]:continue
            xy=(b.p[i,:2]-W.plate[:2])/(.89*np.array([.247,.2]))
            if (abs(xy)**6.25).sum()<=1. and b.p[i,2]>=W.plate[2]-1.e-9:b.dish.let_go(b,i)
        free=bool(b.dish.free.any())
        if free:b.dish.begin(b)
        for sub in range(12):
            impulses=a.solve(sub,b.p[:13],b.v[:13])
            for i in range(13):
                b.v[i]+=impulses[i]/b.mass(i)
                if b.dish.free[i]:continue
                # letgo=True bypasses pose and angular drives, retaining
                # gravity, reaction impulse, and native Coulomb friction.
                b.actuate(i,None,None,None,None,True)
                b.rack[i]=(np.all(abs(b.p[i,:2]-b.p[W.POT,:2])<[.223,.181]) and
                           abs(b.p[i,2]-b.p[W.POT,2]-W.DECK)<1e-7 and b.v[i,2]==0.)
            if free:b.dish.step(b,W.H,sub)
            ids=np.flatnonzero((np.linalg.norm(b.p[:13,:2]-W.tap[:2],axis=1)<.025)&
                (b.p[:13,2]<=W.tap[2])&(b.p[:13,2]>=.729))
            if b.angles[2]>.05:
                if len(ids):b.liquid('wash',int(ids[b.p[ids,2].argmax()]))
                else:
                    q=W.H*91*b.angles[2]
                    b.rinse+=q;b.drain+=q
            b.time+=W.H
            if sub%3==2:
                a.g.flush(.0125)
                h.sim.simulate(.0125,self.tick*.05+(sub//3)*.0125)
                h.sim.fetch_results()
                a.g.update(.0125)
                b.angles=self.read()
        if free:b.dish.end(b)
        self.receipt=b.dish.history[-1] if free else None
        if b.audio[0]>0 and a.g.rows:b.audio[7]=a.g.rows[-1][3]
        inside=W.norm(b.p[W.POT]-W.rack)<.05
        b.h.integrate(.05,b.angles[1],b.angles[0],inside,b.rack[:13],b.rack[13:],False)
        b.audio[6]=sum(b.h.flux)*(1-.88*inside)+.001*int(b.h.oven_on)
        b.clock+=1
        self.pcm=self.sound.sample(b)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.batch.clock==self.tick
        self.snapshot()
    def target_pose(self):return self.host.read('WaterValve')[0]
    def sync_display(self):
        if self.display!=self.tick:
            self.scene.sync(self.batch)
            self.display=self.tick
    def surface(self):
        return {'/World':294.15,**{'/World/Batch/'+k:273.15+float(np.mean(d[3])) for k,d in self.scene.surfaces.items()}}
    def snapshot(self):
        b=self.batch;h=b.h
        mass=self.src.M
        t=h.assigned
        if h.basted.sum()>0 and self.first is None:
            require(b.scoop>0,'missing scoop')
            self.first=t
        first=self.first
        reset=self.stock
        meta=dict(mass=1000.*b.m)
        cal=self.cal
        stops=self.stops
        sec=[dict(x=x.sites) for x in b.food]
        top=np.concatenate([x.top for x in b.food])
        bottom=np.concatenate([x.bottom for x in b.food])
        offset=np.cumsum([0]+[len(x.top) for x in b.food])
        i=self.tick
        if b.guides:
            raise ValueError('unintegrated food actuator receipt')
        r=dict(work=[x.work for x in b.food],front=[x.front for x in b.food],washed=b.washed,
               wet=b.wet,dry_g=b.dried,core=h.core,gel=h.gel,evap=h.evap,dry=h.dry,brown=h.brown,
               channel=h.channel,bruise=b.bruise,contact=self.receipt,vel=b.v[:20],spin=b.spin[:20],
               radius=b.dish.radius,basted=h.basted,feet=b.p,shaker=h.shaker,oil_reserve=h.reserve)
        front=np.concatenate(r['front'])
        work=np.concatenate(r['work'])
        gap=front-bottom
        slit=(front<top)&(work>0)
        counts=np.add.reduceat(slit.astype(int),offset[:-1])
        min_gap=np.minimum.reduceat(gap,offset[:-1])
        depth=np.minimum.reduceat((top-front)/(top-bottom),offset[:-1])
        braced=[len(g)==len(s['x']) for g,s in zip(stops,sec)]
        fan=(min_gap>.002)&(depth>.60)&(counts>=2)
        washed=[g>0 and dry>0 and wet<.001 for g,dry,wet in zip(r['washed'],r['dry_g'],r['wet'])]
        tender=[C>=95 and gel>=.95 for C,gel in zip(r['core'],r['gel'])]
        # Roast.integrate gives rim-node mass M*.091 and rim-only evaporation.
        # Classify whole dry, browned rim nodes. Do not multiply by a colour index.
        crust=[g*.091-water if dry>=.75 and brown>=.40 else 0.
               for g,water,dry,brown in zip(mass,r['evap'],r['dry'],r['brown'])]
        contact=r['contact']
        force_by_id={}
        if contact is not None:
            require(contact['tick']==i,'stale contact')
            for j,n,J,clear in zip(contact['ids'],contact['substeps'],contact['normal_Ns'],contact['clearance_m'],strict=True):
                if n==12 and abs(clear)<1e-5 and J>0:force_by_id[j]=20*J
        ids=['tuber'+str(j) for j in range(13) if j in force_by_id]
        # Minimum over all required contacts. A body outside the contact
        # set has zero measured plate impulse, including before transfer.
        support=min(force_by_id.values()) if len(force_by_id)==20 else 0.
        speed=max(math.hypot(*v,w*rad) for v,w,rad in zip(r['vel'],r['spin'],r['radius']))
        values=dict(whole_potatoes=int(sum(counts==0)),cut_potatoes=int(sum(counts>0)),
            cooked_potatoes=sum(tender),washed_dried=sum(washed),braced_potatoes=sum(braced),
            min_slits=int(counts.min()),min_ligament_mm=float(1000*gap.min()),
            detached_ends=int(sum(gap[offset[:-1]]<=1.e-8)+sum(gap[offset[1:]-1]<=1.e-8)),
            min_oil_in_slits_g=min(r['channel']),crushed_garlic_g=sum(
                g for g,b in zip(meta['mass'][13:17],r['bruise']) if b>.5),
            roast_s=t,
            # Censored time-to-first deposition. Until witnessed, the
            # elapsed roast is the observed lower bound and min_baste_g
            # remains unsatisfied, including a complete omission.
            baste_at_s=t if first is None else first,min_baste_g=min(r['basted']),
            tender_cores=sum(tender),min_golden_crust_g=min(crust),min_support_N=support,
            connected_potato_fans=int(sum(fan)))
        used={'floury_potato':sum(g for j,g in enumerate(mass) if r['washed'][j]>0 or counts[j]>0),
            'garlic_clove':sum(v>0 for v in r['bruise']),
            'rosemary_sprig':sum(math.dist(r['feet'][j],reset['feet'][j])>.005 for j in range(17,20))}
        for name,key in [('vegetable_oil','oil_reserve'),('sea_salt','shaker')]:
            used[name]=cal[name]['issued']*(1-r[key]/reset[key])
        lots={}
        for name,val in used.items():
            c=cal[name]
            lots[name.replace('_',' ')]=dict(issued=c['issued'],unit=c['unit'],used=val,remaining=c['issued']-val)

        self.packet=plain(dict(tick=i,values=values,lots=lots,served_ids=ids,assist_N=sum(self.contacts().values()),
            min_support_N=support,max_speed_m_s=speed,appliances=b.angles.copy(),oven_C=h.air,tray_C=h.pan,
            hinge_N=self.contacts(),tap_ml=b.rinse,
            finger_impulses_Ns=self.contact654.g.rows,payload_names=self.contact654.names,
            payload_m=b.p[:13],velocity_m_s=b.v[:13],washed_ml=b.washed,drain_ml=b.drain,
            released_contact=self.receipt))
