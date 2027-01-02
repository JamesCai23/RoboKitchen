"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='08P'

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

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        import time
        self.geom=g=self.module('geometry')
        self.assets=self.module('scene').build(self.host.stage,self.refs)
        for path in self.assets.valves:
            assert not P.RigidBodyAPI.Get(self.host.stage,path).GetKinematicEnabledAttr().Get()
        self.module("inline_contact")
        S=self.subset('sensors',{'Sensors'},dict(vars(g),np=np,math=math,time=time)).Sensors
        self.sound=S.__new__(S)
        self.sound.rng=np.random.default_rng(20814)
        self.sound.last_noise=np.zeros(2)
        self.sound.wav=types.SimpleNamespace(writeframesraw=self.block)
    def block(self,data):self.pcm=np.frombuffer(data,'<i2').reshape(2400,2).copy()
    def attach(self):
        # Preserve the compliant blade and the two lid snaps. Drop only the
        # external-guide activation test. Measure actual knife/board impulses.
        path=self.folder/'process.py'
        text=path.read_text()
        def edit(a,b):
            nonlocal text
            if text.count(a)!=1:raise RuntimeError('source mismatch '+a)
            text=text.replace(a,b)
        edit('if self.active[i] and blade[2]<BOARD+.051:', 'if blade[2]<BOARD+.051:')
        edit('if self.active[i]:\n            self.knifeN+=','if self.hard_impulse or self.board_impulse or self.knifeN:\n            self.knifeN+=')
        edit('load=float(f[self.knife_offset,2])','load=None')
        edit('static=max(0.,self.mass[i]*9.81-load-self.knifeN) if seated else 0.','static=0. # no commanded normal load to infer from')
        edit('near=self.guide and min(self.pos[self.knife,2],self.goals[self.knife,2])<BOARD+.042','near=self.pos[self.knife,2]<BOARD+.042')
        ns=dict(__package__=self.pkg,__name__=self.pkg+'.process')
        exec(compile(text,str(path),'exec'),ns)
        self.d=ns['Task'](self.host.stage,self.assets,'robot')
        assert self.d.sid==self.host.sid
    def start(self):
        self.d.read(.05)
        self.snapshot()
    def advance(self):
        d=self.d
        if d.active.any():raise ValueError('fixture command')
        d.advance()
        eye,axes=self.host.base_pose()
        self.sound.eye=self.ears().mean(axis=0)
        self.sound.look=self.sound.eye+axes[:,0]
        self.sound.audio(d)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.d.tick and abs(self.d.t-self.tick/20)<1e-7
        self.snapshot()
    def target_pose(self):return self.d.pos[self.d.knife]
    def sync_display(self):
        if self.display==self.tick:return
        from pxr import Sdf,Vt
        if not hasattr(self,'sync650'):
            surf=self.module('surface')
            text=(self.folder/'surface.py').read_text()
            node=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='sync')
            # Keep the actual lip deformation and all topology changes.
            # Skin normals are only affected by welds and new inserts.
            # Dirt and pigment may change even with fixed positions.
            text=ast.get_source_segment(text,node)
            for channel,arg in [('mesh.GetNormalsAttr()','norm'),('body.paint','col')]:
                before='commit('+channel+',v3('+arg+'))'
                assert text.count(before)==1
                text=text.replace(before,'cached650(m,"'+arg+'",'+channel+','+arg+',commit)')
            self.previous650={}
            self.rough650={}
            def cached(idx,field,attr,v,commit):
                raw=v.tobytes()
                key=idx,field
                mark=(v.dtype.str,v.shape,raw)
                if self.previous650.get(key)!=mark:
                    commit(attr,surf.v3(v))
                    self.previous650[key]=mark
            scope=dict(vars(surf),cached650=cached)
            exec(compile(text,str(self.folder/'surface.py'),'exec'),scope)
            self.sync650=scope['sync']
            self.audit650=os.getenv('VALIDATE650')=='1'
        # The native renderer changes soil, wetness and both spray meshes.
        # A repaint can invalidate a previous inserted-rim vertex color.
        with Sdf.ChangeBlock():
            for i,body in enumerate(self.assets.food):
                now=np.asarray((body.soil/body.soil0,min(1.,body.film/.07)))
                if body.lastpaint is None or np.max(np.abs(now-body.lastpaint))>.014:
                    self.geom.repaint(body)
                    self.previous650.pop((i,"col"),None)
                    body.lastpaint=now
        pending=[]
        self.sync650(self.d,write=True,commit=lambda a,b:pending.append((a,b)))
        if pending:
            with Sdf.ChangeBlock():
                for field,value in pending:field.Set(value)
        moist=np.zeros(len(self.assets.roughness))
        for b in self.assets.food:
            moist[b.idx]+=min(1.,b.film/.042)/b.count
        for idx,attr in enumerate(self.assets.roughness):
            value=float(np.float32((.37 if idx<2 else .30)-moist[idx]*.16))
            if self.rough650.get(idx)!=value:
                attr.Set(value)
                self.rough650[idx]=value
        for idx,spray in enumerate(self.assets.streams):
            spray.draw(self.d,idx)
        if self.audit650:
            def verify(attr,data):
                ref,cur=np.asarray(data),np.asarray(attr.Get())
                assert ref.shape==cur.shape and ref.dtype==cur.dtype and ref.tobytes()==cur.tobytes()
            self.module('surface').sync(self.d,write=True,commit=verify)
        self.display=self.tick
    def snapshot(self):
        from math import hypot
        r=plain(self.d.observe())
        if r['fixture_loads']:raise RuntimeError('fixture load')
        for k in ('phase','case'):r.pop(k)
        check=lambda valid,msg:None if valid else (_ for _ in ()).throw(ValueError(msg))
        v=dict(r)
        check(len(r["positions_m"])>=44 and len(r["soil_by_piece_g"])==44,"incomplete piece origins")
        if not r["tick"]:
            check(r["joined_cuts"]==30 and not any(map(any,r["open_faces"])),"uncut reset")
            v.update(cucumbers=len(r["positions_m"][:20])//10,tomatoes=len(r["positions_m"][20:44])//2)
        v["trapped_count"]=sum(map(len,r["trapped"]))
        placed={}
        for j,key in enumerate("ab"):
            v["lid_"+key+"_gap_mm"]=max(0.,max(r["gasket_corner_gaps_m"][j])*1000)
            v["lid_"+key+"_clips"]=r["clips"][j]
            v["box_"+key+"_pool_ml"]=r["box_pool_ml"][j]
            for bed in r["box_support"][j]:
                i=bed["piece"]
                check(i not in placed,"two simultaneous cut destinations")
                placed[i]=("box_"+key,bed)
        items={}
        # Each 10-node fruit has two heel pieces outside the round quota.
        for i in range(44):
            if i<20 and i%10 in (0,9):continue
            kind,origin=("round","cucumber"+str(1+i//10)) if i<20 else ("tomato_half","tomatoes")
            zone,bed=placed.get(i,("-",None))
            items[str(i)]=dict(kind=kind,origin=origin,zone=zone,bed=bed,support_N=None,
                               speed_m_s=hypot(*r["vel_m_s"][i]))

        self.packet=dict(tick=r['tick'],values=v,items=plain(items),fixture_loads=r['fixture_loads'],
                               support_N=None,robot_contact_N=plain(self.contacts()))
    def brief(self,m):
        return {k:m['values'][k] for k in ('tap_ml_s','clean_rinse_ml','dirty_rinse_ml','joined_cuts','soil_g')}
    def surface(self):
        d=self.d
        fields={'/World':273.15+d.ambient,self.geom.ROOT+'/PrepBoard':273.15+d.boardT,self.assets.knife:273.15+d.toolT}
        for i,b in enumerate(self.assets.food):
            fields[b.path]=b.skin+273.15
            for j in range(2):fields[b.path+'/Section'+str(j)]=b.sectionT[j]+273.15
        for j in range(2):
            fields[self.assets.baskets[j]]=273.15+d.basketT[j]
            fields[self.geom.ROOT+'/Water'+str(j)]=273.15+d.waterT
            fields[self.geom.ROOT+'/Box'+str(j)]=273.15+d.boxT[j]
        return fields
    def close(self):self.d.subscription=None
