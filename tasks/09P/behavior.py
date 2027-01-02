"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09P'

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

from collections import deque,defaultdict

# The selected solver defines these inertial masses in task/spec.py.
TARE={"BoxA":95.,"BoxB":115.,"BoxC":136.}
FOOD={f"{kind}{i:02d}":weight for kind,weight in (("Rice",30.),("Floret",6.8),("Crown",.7))
      for i in range(12)}



def check(valid,msg):
    if not valid:raise ValueError(msg)

class Adapter(Station):
    steps_per_tick=2
    def install(self):
        from pxr import PhysicsSchemaTools
        h=self.host
        sys.path.insert(0,str(self.folder))
        import food,spec,physics
        for mod in (food,spec,physics):
            assert Path(mod.__file__).resolve().parent==self.folder
        self.spec=spec
        # Compose native food, boxes and supports only after the room disables
        # unused kitchen bodies. Keep the original joints and mass distribution.
        from robokitchen.data import asset_path
        layer=asset_path(h.station['initial'])
        h.stage.GetSessionLayer().subLayerPaths.append(str(layer))
        self.gravity=PhysicsSchemaTools.sdfPathToInt(spec.ROOT+'/Gravity')
        self.meter=physics.Contacts(h.sim,h.eng)
    def start(self):
        import food,physics
        h=self.host
        cooked=food.cooked_surfaces(h.stage,h.sid)
        L=self.L=physics.Plant(h.sim,h.eng,h.sid,self.meter,h.stage,cooked)
        self.skin=food.Deformation(h.stage)
        L.configure_readback()
        L.geometry.drawn_contacts=self.skin.last
        self.sound=self.subset('instruments',{'Sound'},dict(vars(self.spec),np=np)).Sound(L.masses)
        self.pan=deque(maxlen=6)
        self.shelf=[deque(maxlen=6) for _ in range(3)]
        self.windows={k:deque(maxlen=8) for k in TARE}
        self.discrepancy=0.
        L.bay_gross=[None]*3
        self.bay_net=[None]*3
        L.bay_contacts=[set() for _ in TARE]
        self.detail=[]
        self.snapshot()
    def scale(self):
        L=self.L
        for k,w in self.windows.items():
            if tuple(sorted(('ScalePlate',k))) not in L.groups or np.linalg.norm(L.rate[L.index[k]])>=.008:
                w.clear()
                continue
            occ=L.inside(k)
            if occ and k not in L.tares:
                w.clear()
                continue
            if 'Lid'+k[-1] in L.latches:
                w.clear()
                continue
            w.append(L.load_g)
            if len(w)<8:continue
            recent=np.mean(np.array(w).reshape((2,4)),axis=1)
            gross=1000.*(L.masses[k]+sum(L.masses[n] for n in occ))
            if np.ptp(recent)>=.40 or max(abs(recent-gross))>1. or abs(L.indicated_g-gross)>1.:continue
            if not occ:L.tares[k]=float(recent.mean())
            else:
                L.packed_gross[k]=float(recent.mean())
                L.net[k]=L.packed_gross[k]-L.tares[k]
    def advance(self):
        L=self.L
        s=self.spec
        sim=self.host.sim
        self.detail=[]
        history=[];readings=[]
        L.bay_contacts=[set() for _ in TARE]
        J=[None]*3
        bays={'Bay1':0,'Bay2':1,'Bay3':2}
        solves=L.substeps([], 'released' if L.latches else 'robot')
        L.dt=.05/solves
        for sub in range(solves):
            L.loads=[]
            L.drive([])
            L.closures();L.adhesion()
            sim.simulate_scene(self.gravity,L.dt,self.tick*.05+sub*L.dt)
            sim.fetch_results_scene(self.gravity)
            history.append(L.post())
            readings.append(L.scale())
            L.geometry.advance(all(L.latches.get('Lid'+k[-1])==k for k in TARE))
            for pair,c in L.groups.items():
                a,b=pair
                if a in bays:support,other=a,b
                elif b in bays:support,other=b,a
                else:continue
                i=bays[support]
                impulse=L.downward_impulse(support,pair,c)
                J[i]=(J[i] or 0.)+impulse
                if impulse>1e-8:L.bay_contacts[i].add(other)
            self.detail.append([L.loads,[(a,b,*v) for (a,b),v in L.groups.items()]])
        L.tick=self.tick+1
        L.load_g=sum(readings)/solves
        self.pan.append(L.load_g)
        L.indicated_g=sum(self.pan)/len(self.pan)
        self.scale()
        for window,impulse in zip(self.shelf,J):
            if impulse is None:window.clear()
            else:window.append(impulse*1000/(.05*9.81))
        L.bay_gross=[sum(h)/len(h) if len(h)==h.maxlen else None for h in self.shelf]
        self.bay_net=[g-L.tares[s.BOXES[i]]-sum(L.masses[n] for n in [s.LIDS[i],*s.LID_CLIPS[s.LIDS[i]],s.TAGS[i]])*1000
                     if g is not None and s.BOXES[i] in L.tares else None for i,g in enumerate(L.bay_gross)]
        self.sound.microphones=self.ears()
        self.pcm=np.frombuffer(self.sound.sample(history),'<i2').reshape(2400,2).copy()
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.L.tick==self.tick
        self.snapshot()
    def target_pose(self):return self.L.xyz('BoxA')
    def sync_display(self):
        if self.tick!=self.display:
            self.skin.publish(self.L)
            self.display=self.tick
    def surface(self):
        return {'/World':273.15+self.spec.AMBIENT,**{self.spec.path(k):273.15+float(self.L.material_t[i].mean()) for i,k in enumerate(self.spec.NAMES)}}
    def close(self):
        if hasattr(self,'L'):self.L.close_readback()
        self.meter.break_sub=None
    def snapshot(self):
        L=self.L
        r=dict(tick=self.tick,geometry=L.geometry.snapshot(),pose=L.pose,tares=L.tares,net=L.net,
               bay_support_ids=[sorted(g) for g in L.bay_contacts],bay_gross_g=L.bay_gross,
               bay_net_g=self.bay_net,commands=list(self.contacts().items()),substep_loads_contacts=self.detail)
        discrepancy=self.discrepancy
        t=r["tick"]
        g=r["geometry"]
        check(len(r["pose"])==53 and abs(g["rice_g"]-360)<.01,"unmatched initial inventory")
        tares=r["tares"];net=r["net"]
        check(tares==g["empty_readings_g"] and net==g["load_readings_g"],"scale channel mismatch")
        discrepancy=max([discrepancy]+[abs(w-TARE[k]) for k,w in tares.items()]
                        +[abs(w-g["mass_g"][k]) for k,w in net.items()])
        observed=g["occupants"]
        check(set(observed)==set(TARE),"missing box geometry")
        membership={n:b for b,lst in observed.items() for n in lst}
        check(len(membership)==sum(map(len,observed.values())),"ambiguous box membership")
        residual=max(abs(sum(FOOD[n] for n in observed[b])-g["mass_g"][b]) for b in TARE)
        v=dict(rice_g=g["rice_g"],florets=len(r["pose"][21:33])-len(g["detached_buds"]),
               min_tare_difference_g=min(abs(x-y) for x in TARE.values() for y in TARE.values() if x!=y),
               min_tare_g=min(tares.values(),default=0.),tared_boxes=len(tares),
               min_rice_g=g["min_rice_g"],scale_error_g=discrepancy,balance_error_g=residual,
               min_path_mm=min(g["path_mm"].values()) if len(g["path_mm"])==3 else 0.,
               min_height_gain_mm=min(g["height_gain_mm"].values()) if len(g["height_gain_mm"])==3 else 0.,
               max_lid_gap_mm=max(g["lid_gap_mm"]),max_ticket_offset_mm=max(g["ticket_offset_mm"]),
               max_bay_error_mm=max(g["bay_error_mm"]),pillar_penetration_mm=g["pillar_penetration_mm"])
        ready=t and all(r["bay_support_ids"][i]==[b] and r["bay_gross_g"][i] is not None
                        and r["bay_net_g"][i] is not None for i,b in enumerate(TARE))
        bay_errors=[]
        for i,b in enumerate(TARE):
            v["net_"+b[-1].lower()+"_g"]=net.get(b,0.)
            if ready:
                # During a handoff part of the weight is still externally carried.
                # The scale is a release witness, not the conserved food mass.
                bay_errors.append(abs(r["bay_net_g"][i]-g["mass_g"][b]))
        loads=defaultdict(float)
        if t:
            for _,contacts in r["substep_loads_contacts"]:
                for a,b,_,vertical,*rest in contacts:
                    if membership.get(a)==b:loads[a]+=abs(vertical)/.05
                    if membership.get(b)==a:loads[b]+=abs(vertical)/.05
        items={}
        for name in FOOD:
            rice=name.startswith("Rice")
            if name.startswith("Crown"):continue
            b=membership.get(name)
            if not rice and (membership.get("Crown"+name[-2:])!=b or name in g["detached_buds"]):
                b=None
            items[name]=dict(kind="rice_portion" if rice else "floret",origin="rice" if rice else "broccoli",
                             zone="box_"+b[-1].lower() if b else "-",support_N=loads[name])
        latched=all(g["latch_pairs"].get("Ticket"+s)=="Lid"+s and
                    g["latch_pairs"].get("Lid"+s)=="Box"+s for s in "ABC")
        unheld=t and not r["commands"] and all(not any(c[0]!="paper adhesive" for c in sub[0])
                                               for sub in r["substep_loads_contacts"])
        self.discrepancy=discrepancy
        self.packet=plain(dict(tick=t,values=v,items=items,commands=r.get("commands"),closures_attached=latched,
                   bay_errors_g=bay_errors,support_N=min(r["bay_gross_g"])*.00981 if ready else 0.,
                   unheld=bool(unheld)))
