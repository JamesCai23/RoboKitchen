"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='07C2'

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
from pxr import UsdGeom,Gf,Vt
import json
from math import dist,hypot
def require(valid,message):
    if not valid:raise RuntimeError(message)
def stream(k,lib,folder):
    meta=dict(task='07C2',revision='ruby110',source='tasks/07C2/physics',
            hz=20,dt=.05,calibration=json.loads((folder.parent/'amounts.json').read_text())['lots'],
            raw_g=k.m*1000,core_g=[c.m*1000 for c in k.cores],core_ids=k.pith_ids,
            split=k.split,nodes=lib.K,thickness=[h.width for h in k.heads],
            planes=[len(h.expose[1:-1]) for h in k.heads],parents=[h.quad for h in k.heads],bands=[h.iz for h in k.heads])

    return projector(plain(meta))
def sample(k):
    tissue=k.water+96*k.m
    plate=k.loc==6
    mass=k.node_kg()[:,None]*plate
    speed=np.linalg.norm(k.v,axis=2)
    x=[(k.loc==v).sum() for v in (1,2,3,4,5,6)]
    row=dict(tick=k.tick,mat=k.integrated,holds=k.hold,power=k.power,covered=k.covered(),
      ev=k.ev,dump=k.dumped,stir=k.stirJ,blade=k.cutJ,knife_N=k.load,spoon_N=k.spoon_force,
      left=k.left,added=k.added,stick=k.stick.q,dish=k.dish,stick_T=k.spiceT,pan=k.pan.q,stick_start=k.park['cassia'],
      pith_depth=k.pith_depth,pith_work=k.pith_work,pith_length=k.core_length,
      waste=k.waste_core_g(),cut_planes=[int(h.expose.sum()) for h in k.heads],
      slices=len(k.shreds),liq=k.liqT,soft_min=k.soft.min(),acid_min=k.acid.min(),
      payload=k.bowl.support()['cargo_weight_N'],dish_v=k.bowl.v[:3],
      drive=max(np.linalg.norm(d.f[:3]) for d in k.drives.values()),air=k.in_air_kg,
      loc=x,node_speed=speed.max(),peak=k.collision[3],nodes=[])
    for sl in k.slices:
        hot=k.soft[sl]>0
        tender=k.soft[sl]>.88
        w=mass[sl]
        rec=dict(cooked=tissue[sl][hot].sum(),plated=tissue[sl]@plate[sl].mean(1),
              tender=tissue[sl][tender]@plate[sl][tender].mean(1),
              pan_nodes=(k.loc[sl]==4).sum(),dish_nodes=plate[sl].sum(),wet_g=1000*w.sum())
        if w.sum()>0:
            rec.update(v=(w[:,:,None]*k.v[sl]).sum((0,1))/w.sum(),
               ids=np.flatnonzero(plate[sl].all(1)),min_body_N=9.81*w.sum(1).min(),
               body_speed=np.linalg.norm(k.v[sl].mean(1),axis=1).max())
        row['nodes'].append(rec)
    if plate.all() and not row['drive']:
        row['released']=dict(kg=mass.sum(1),v=k.v.mean(1),p=k.p.mean(1),g=tissue)

    return plain(row)
def projector(meta):
    dense=True
    cal=meta['calibration']
    n=meta['split']
    raw=np.array(meta['raw_g'])
    require(abs(raw[:n].sum()+sum(meta['core_g'])-cal['red_cabbage']['total_g'])<1e-6
        and abs(raw[n:].sum()-cal['red_onion']['total_g'])<1e-6,'raw tissue calibration')
    # Head: np.indices((nz,nl,na)).reshape(3,-1). The actual middle
    # horizontal cut separates two sets of intact ribbon IDs per quadrant.
    parents=np.array(meta['parents'][0])
    planes=meta['planes']
    nz=planes[0]+1
    bands=np.repeat(np.arange(nz),n//nz)
    if 'bands' in meta:require(np.array_equal(meta['bands'][0],bands),'wrong seam order')
    groups=[np.flatnonzero((parents==q)&((bands>=nz//2)==side))
        for q in sorted(set(parents)) for side in (False,True)]
    require(len(parents)==n and min(len(g) for g in groups)>0 and sum(map(len,groups))==n,'quartered lots')
    names=['cabbage/'+','.join(str(j+1000) for j in g) for g in groups]
    stirred=opened=evap=0.
    for i in range(10**10):
        r=yield
        if i==0:
            reset=prev=r
            require(r['mat']==0 and r['holds']==[0.,0.] and
                    all(abs(g-cal[k]['total_g'])<1e-7 for k,g in r['left'].items()),'nonraw kitchen')
        require(r['tick']==i,'missing post-step sample')
        mat=r['mat']-prev['mat']
        require(mat>=0 and abs(20*mat-round(20*mat))<1e-6,'bad thermal step')
        if dense:require(mat<.050001,'compressed thermal steps, use intervals')
        c,u=r['holds']
        dc,du=c-prev['holds'][0],u-prev['holds'][1]
        require(min(dc,du)>=0 and r['dump']>=prev['dump'] and r['ev']>=prev['ev'],'clock or loss reversal')
        if dc+du:
            require(abs(mat-dc-du)<1e-6 and r['power']>0 and (r['covered']==(dc>0)) and
                    not(dc and du) and all(s['pan_nodes']>0 for s in r['nodes']),'unsupported heated interval')
        # Intermittent stirring happens between lid seatings. Do not
        # credit preheat or the last stir after the final opening.
        if 0<c and not u and r['stir']>prev['stir'] and not r['covered'] and r['power']>0:
            pending=r['stir']-prev['stir']
        else:pending=0.
        if not i:between=0.
        if dc:stirred+=between;between=0.
        between+=pending
        if du:
            evap+=r['ev']-prev['ev']
            # A drain is not undisturbed open reduction. Never count
            # runoff as vapour, or concurrent disposal as cooking time.
            if r['dump']==prev['dump']:opened+=du
        q=sum(x>=r['pith_length']-1e-7 and w>0 for x,w in zip(r['pith_depth'],r['pith_work']))
        cut=r['cut_planes']
        cabbage,onion=r['nodes']
        used={'red_cabbage':cal['red_cabbage']['issued']*int(q>0),
              'red_onion':int(cut[1]>0),'cinnamon_stick':int(r['stick_T']>reset['stick_T'])}
        for key,g in r['left'].items():
            require(0<=g<=reset['left'][key],'invalid dose')
            used[key]=cal[key]['issued']*(1-g/reset['left'][key])
        lots={k.replace('_',' '):dict(issued=cal[k]['issued'],unit=cal[k]['unit'],used=x,
                      remaining=cal[k]['issued']-x) for k,x in used.items()}
        on_plate=all('ids' in s and s['ids']==list(range(count))
                     for s,count in zip(r['nodes'],(n,len(raw)-n)))
        ids=[]
        loads=[r['payload']]
        speeds=[hypot(*r['dish_v'])]
        portions=[]
        if on_plate:
            require(abs(sum(s['wet_g'] for s in r['nodes'])*.00981-r['payload'])<1e-6,'support mass')
            loads.extend(s['min_body_N'] for s in r['nodes'])
            if cut==planes and q==2:ids=names
            if 'released' in r:
                p=r['released']
                kg=np.array(p['kg'])
                v=np.array(p['v'])
                require(abs(kg.sum()*9.81-r['payload'])<1e-6 and kg.min()>0,'body load')
                for g in groups:
                    speed=float(np.linalg.norm(kg[g]@v[g]/kg[g].sum()))
                    speeds.append(speed)
                    portions.append(dict(kg=float(kg[g].sum()),speed=speed))
                speeds.append(float(np.linalg.norm(kg[n:]@v[n:]/kg[n:].sum())))
            else:
                speeds.extend(s['body_speed'] for s in r['nodes'])
        else:speeds.append(r['node_speed'])
        values=dict(braised_cabbage_g=cabbage['cooked'],cooked_onion_g=onion['cooked'],
                quarters=2**q,removed_core_g=r['waste'],
                shredded_cabbage_g=float(raw[:n].sum()) if q==2 and cut[0]==planes[0] else 0.,
                covered_s=c,covered_stir_J=stirred,uncovered_s=opened,reduction_g=evap,
                served_tender_cabbage_g=cabbage['tender'] if r['acid_min']>.62 else 0.,
                served_onion_g=onion['plated'],servings=len(ids),
                cinnamon_sticks_served=int(dist(r['stick'][:2],r['dish'][:2])<.157))
        yield dict(tick=i,source=f'native:{i+1}',values=values,lots=lots,served_ids=ids,
                   assist_N=r['drive'],min_support_N=min(loads),max_speed_m_s=max(speeds),portions=portions)
        prev=r

class MeshWriter:
    """Update only changed attributes. Display topology is owned by this station."""
    def __init__(self,station):
        self.a=station
        self.prev={}

    def publish(self,name,p,c,f,T):
        prev=self.prev.get(name)
        if prev is not None and all(x is y for x,y in zip(prev[:4],(p,c,f,T))):
            return prev[4]
        a=self.a
        node=a.meshes.get(name)
        if node is None:
            a.meshes[name]=node=UsdGeom.Mesh.Define(a.host.stage,'/World/Recipe/'+name)
            node.CreateSubdivisionSchemeAttr('none')
            node.CreateDoubleSidedAttr(True)
        if prev is None:
            node.MakeVisible()
        # The arrays are immutable products of finish(), never solver views.
        # Compare the exact buffers encoded in the stage, including signed zeros.
        def publish_array(x,last,dtype,create,get,vt,tri=False):
            if x is last:return
            y=np.ascontiguousarray(x,dtype=dtype)
            if last is not None:
                old=np.ascontiguousarray(last,dtype=dtype)
                if old.shape==y.shape and np.array_equal(old.view('u4'),y.view('u4')):
                    return
            if tri:
                if last is None or len(last)!=len(x):
                    node.CreateFaceVertexCountsAttr(Vt.IntArray(len(x),3))
                y=y.ravel()
            attr=create() if last is None else get()
            attr.Set(vt.FromNumpy(y))
        p0,c0,f0=prev[:3] if prev else (None,None,None)
        publish_array(f,f0,'i',node.CreateFaceVertexIndicesAttr,node.GetFaceVertexIndicesAttr,Vt.IntArray,True)
        publish_array(p,p0,'f',node.CreatePointsAttr,node.GetPointsAttr,Vt.Vec3fArray)
        publish_array(c,c0,'f',lambda:node.CreateDisplayColorPrimvar('vertex'),node.GetDisplayColorPrimvar,Vt.Vec3fArray)
        temp=273.15+float(np.mean(T)) if len(p) else None
        self.prev[name]=p,c,f,T,temp
        return temp

    def remove(self,names):
        for name in self.prev.keys()-names:
            self.a.meshes[name].MakeInvisible()
            del self.prev[name]

class Paint:
    """Memoize immutable output of close110's individual Mesh methods.

    Boards, intact heads and tools have fixed authored shapes. Retain their
    grids only while every pose, exposed edge and optical input is identical.
    Unrestrained heads, deposits, sauce and drops use native synthesis.
    """
    def __init__(self,lib):
        self.lib=lib
        self.groups={}
        self.parts={}

    def __call__(self,k):
        lib=self.lib
        groups={}
        def add(name,key,fn,*args):
            # Explicit byte copies, not views of the evolving solver state.
            state=None if key is None else tuple(np.asarray(x).tobytes() for x in key)
            old=self.parts.get(name)
            if old is not None and state is not None and old[0]==state:
                mesh=old[1]
            else:
                mesh=lib.Mesh()
                fn(mesh,*args)
                self.parts[name]=state,mesh
            for group,rows in mesh.groups.items():
                groups.setdefault(group,[]).extend(rows)
        M=lib.Mesh
        for i,r in enumerate((.122,.083)):
            b=k.boards[i]
            add(i,(b.q,),M.board,i+1,b,r)
        add('pan',(k.pan.q,k.metal,k.dish,k.served,k.temp.mean(),k.lid.q,k.lidT,k.cond),M.vessel,k)
        add('knife',(k.knife.q,k.angle),M.blade,k)
        add('utensils',(k.spoon.q,k.toolT,k.stick.q,k.spiceT),M.utensils,k)
        add('stem',(*(v.q for v in k.cores),k.pith_depth,k.seats,k.pith_sign,k.core_length,k.core_band),M.stem,k)
        # Head geometry/indices are construction constants. Gap and exposed
        # plane masks and the board pose drive intact() in foliage.py.
        state=tuple(x for h,b in zip(k.heads,k.boards)
                    for x in (b.q,h.gap,h.expose,h.sign)) if all(k.attached) else None
        add('heads',state,M.tissue,k)
        add('cups',tuple(x for name,item in k.cups.items() for x in (item.q,k.left[name])),M.cup_set,k)
        add('flow',None,M.flow,k)
        add('sauce',None,M.stock,k)
        # Preserve native mesh and triangle ordering. Recombine only the
        # materials whose constituents changed, always via the original code.
        changed=M()
        for name,rows in groups.items():
            prev=self.groups.get(name)
            if prev is None or len(rows)!=len(prev) or any(x is not y for x,y in zip(rows,prev)):
                changed.groups[name]=rows
        rebuilt=changed.finish()
        self.output={name:rebuilt[name] if name in rebuilt else self.output[name] for name in groups}
        self.groups=groups
        return self.output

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
    steps_per_tick=12
    def install(self):
        st=self.host.stage
        sys.path.insert(0,str(self.folder))
        import kitchen as lib,surfaces
        lib.base=Path(self.host.root)
        prior=os.environ.pop('EN26_TRIAL_ROOT',None)
        try:solver=lib.build()
        finally:
            if prior is not None:os.environ['EN26_TRIAL_ROOT']=prior
        self.k=k=lib.Kitchen(solver,'robot')
        self.proj=stream(k,lib,self.folder)
        self.origin=lib.origin
        names=['beech','walnut','chef',*k.cups]
        k.weigh()
        self.support654=np.array([k.drives[n].q[2] for n in names])
        mass=[k.drives[n].m+k.drives[n].payload for n in names]
        shapes=[];assets=''
        for n,r,h in zip(names,(.122,.083),k.heads):
            # Intact native head and its board are one translating assembly.
            skin=surfaces.unbroken(h)[0]
            v=skin[h.layer==h.layer.max(),::2,::3].reshape(-1,3)
            assets+=f'<mesh name="{n}" vertex="'+' '.join(str(x) for x in v.ravel())+'"/>'
            shapes.append(f'<geom type="box" size="{r} {r} .008" pos="0 0 -.008"/><geom type="mesh" mesh="{n}"/>')
        shapes.append('<geom type="box" size=".109 .00115 .016" pos="0 0 .016"/><geom type="capsule" fromto="-.107 0 .028 -.223 0 .028" size=".010"/>')
        shapes+=['<geom type="cylinder" size=".039 .035" pos="0 0 .030"/>' for _ in k.cups]
        self.contact654=FoodInterface(self.host,names,mass,shapes,assets)
        self.drives654=[k.drives[n] for n in names]
        # Inject at the existing Drive/leaf substep, before integrating material.
        import inspect,textwrap,types
        src=textwrap.dedent(inspect.getsource(lib.Kitchen.mechanically))
        marker='    drag=np.zeros(3)'
        if src.count(marker)!=1:raise ValueError('bad native step')
        scope=dict(vars(lib),push654=self.interact654)
        src=src.replace(marker,marker+'\n        push654(sub)')
        exec(compile(src,lib.__file__,'exec'),scope)
        k.mechanically=types.MethodType(scope['mechanically'],k)
        self.sound=self.subset('sensor',{'audio'},vars(lib)).audio
        self.rng=np.random.default_rng(17279)
        self.paint=Paint(surfaces)
        self.publish=MeshWriter(self)
        self.meshes={}
        for n in ('Crepe','Saucier','ParingKnife','OffsetTurner'):
            st.OverridePrim('/World/'+n).SetActive(False)
        self.joint=P.RevoluteJoint.Get(st,'/World/FieldNear/joint')
        assert str(self.joint.GetAxisAttr().Get())=='Z' and self.joint.GetLowerLimitAttr().Get()==0.
        self.limit=math.radians(self.joint.GetUpperLimitAttr().Get())
        self.indicator=st.GetPrimAtPath('/World/Indicator0').GetAttribute('visibility')
        self.sync_display()
    def world654(self):
        return np.array([d.q[:3] for d in self.drives654])+self.origin
    def start(self):
        self.contact654.start(self.world654())
        self.read()
        self.snapshot()
    def read(self):
        from scipy.spatial.transform import Rotation
        self.angle=Rotation.from_matrix(self.host.read('FieldNear')[1]).as_rotvec()[2]
        self.dial_reading=float(np.clip(self.angle/self.limit,0.,1.))
    def interact654(self,dt):
        k=self.k;a=self.contact654
        if abs(dt-1/240)>1e-10:raise ValueError('bad material step')
        J=a.solve(self.sub654,self.world654(),np.array([d.v[:3] for d in self.drives654]))
        for i,d in enumerate(self.drives654):
            # Existing board restraints and knife guide retain angular orientation.
            # Translation is free under contact, gravity and bench friction.
            m=d.m+d.payload
            if abs(m-a.mass[i])>1e-7:raise ValueError('unsupported payload mass change')
            before=d.q[:3].copy()
            d.f[:3]=J[i]/dt
            d.v[:3]+=J[i]/m
            d.v[2]-=9.81*dt
            d.j[:]=0.
            if d.q[2]+dt*d.v[2]<=self.support654[i] and d.v[2]<=0:
                # Same friction law and coefficient as the native drive socket.
                d.j[2]=-m*d.v[2]
                d.v[:2]*=max(0.,1.-.4*d.j[2]/max(1e-15,m*np.linalg.norm(d.v[:2])))
                d.v[2]=(self.support654[i]-d.q[2])/dt
            d.q[:3]+=dt*d.v[:3]
            if d.j[2]:d.v[2]=0.
            delta=d.q[:3]-before
            d.work+=d.f[:3]@delta
            d.peak=max(d.peak,float(np.linalg.norm(d.f[:3])))
            if i<2:
                sl=k.slices[i]
                k.p[sl]=k.heads[i].attached(d.q)
                k.v[sl]=d.v[:3]
                if i==0:
                    for stem,status in zip(k.cores,k.pith_state):
                        if status=='bound':
                            stem.q[:3]+=delta
                            stem.v[:3]=d.v[:3]
        self.sub654+=1
        if self.sub654<=12:
            a.g.flush(1/240)
            self.host.sim.simulate(1/240,self.tick*.05+(self.sub654-1)/240)
            self.host.sim.fetch_results()
            a.g.update(1/240)
    def advance(self):
        k=self.k
        if k.active is not None or k.stage!=-1:raise ValueError('fixture')
        self.read()
        k.target=self.dial_reading
        self.sub654=0
        self.contact654.g.rows.clear()
        k.step(native=self)
        if self.sub654!=12:raise RuntimeError('native contact steps')
        self.pcm=self.sound(k,self.rng)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.k.tick
        self.snapshot()
    def snapshot(self):
        next(self.proj)
        out=self.proj.send(sample(self.k))
        out.update(contacts=self.contacts(),angle_deg=math.degrees(self.angle),power_W=self.k.power,pan_C=self.k.metal,input_J=self.k.heat,
            payload_m=self.world654(),payload_names=self.contact654.names,
            finger_impulses_Ns=self.contact654.g.rows,head_centres_m=[self.origin+self.k.p[sl].mean(axis=(0,1)) for sl in self.k.slices],
            handle_dynamics={key:d.dump() for key,d in zip(self.contact654.names,self.drives654)})
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        self.packet=plain(out)
    def target_pose(self):return self.host.read('FieldNear')[0]
    def sync_display(self):
        if self.tick==self.display:return
        self.indicator.Set('inherited' if self.k.power>0 else 'invisible')
        groups=self.paint(self.k)
        self.publish.remove(groups.keys())
        self.temperatures={'/World':293.15}
        for name,(p,c,f,T,ids) in groups.items():
            temp=self.publish.publish(name,p,c,f,T)
            if temp is not None:self.temperatures['/World/Recipe/'+name]=temp
        self.display=self.tick
    def surface(self):return self.temperatures
