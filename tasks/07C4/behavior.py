"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='07C4'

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
        self.pkg='_robot651_'+TASK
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

from math import dist,hypot
import json,shutil,subprocess
def require(valid,msg):
    if not valid:raise ValueError(msg)
def projector(meta):
    dense=True
    types=meta['types']
    cal=meta['calibration']
    weights=meta['g']
    require(len(types)==len(weights) and min(weights)>0,'food masses')
    for j,key in enumerate(meta['lots']):
        require(abs(sum(g for g,c in zip(weights,types) if j==c)-cal[key]['total_g'])<1e-6,'solid calibration')
    # Bonds link the sliced internodes and pepper walls. The cucumber cells
    # have three independent cuts (including horizontal through-cuts).
    axes={t:{l[5] for l in meta['links'] if types[int(l[0])]==t} for t in range(1,5)}
    require(axes[1]=={0} and axes[2]==axes[3]=={0,1,2} and axes[4]=={3},'wrong cut geometry')
    groups=None
    fork_J=0.
    i=-1
    while True:
        r=yield
        i+=1
        if r is not None:
            if not i:
                prev=reset=r
                require(abs(r['water']['jug_g']-cal['vegetable_stock']['total_g'])<1e-6
                        and abs(r['pesto_reserve']-cal['pesto']['total_g'])<1e-6,'liquid calibration')
            dt=r['material']-prev['material']
            require(i==r['tick'] and abs(r['time']-i/20)<1e-6 and (dt>0 if i else dt==0)
                    and abs(dt*20-round(dt*20))<1e-6,'invalid control or material clock')
            if dense:require(dt<=.050001,'compressed soak, use intervals')
            water=r['water']
            require(abs(sum(water.values())-reset['water']['jug_g'])<1e-6 and
                    abs(r['covered']-prev['covered']-(dt if r['seated'] else 0))<1e-6
                    and (not r['seated'] or water['absorbed_g']>0),'cover, wetting or water balance')
            # Isolate the actual fork by body identity, including when
            # both tools are in use. Never count grip or arm effort.
            fork_J+=r['robot']['work_J'][0]
            free=r['free_g']
            used={}
            for key,rem,total in (
                ('vegetable_stock',water['jug_g'],reset['water']['jug_g']),
                ('pesto',r['pesto_reserve'],reset['pesto_reserve']),
                ('pine_nuts',r['left']['nutcup']+r['left']['nutcupB'],reset['left']['nutcup']+reset['left']['nutcupB']),
                ('couscous',r['left']['graincup'],reset['left']['graincup'])):
                require(-1e-7<=rem<=total+1e-7,'invalid remainder')
                used[key]=cal[key]['issued']*(1-min(total,max(0.,rem))/total)
            # Detached mass in count equivalents. Exclude the pepper stem
            # from edible mass but include its release from the uncut fruit.
            for j in (1,2,3,4):
                key=meta['lots'][j]
                total=cal[key]['total_g']
                g=free[j]
                if j==2 and r['fractured'][2]==sum(types[int(v[0])]==2 for v in meta['links']):
                    g=total
                used[key]=cal[key]['issued']*min(1,g/total)
            lots={k.replace('_',' '):dict(issued=cal[k]['issued'],unit=cal[k]['unit'],used=x,
                        remaining=cal[k]['issued']-x) for k,x in used.items()}
            sides=r['sides']
            ids=[]
            other=r.get('released')
            vel=[hypot(*r['plate_v'])]
            support=[r['support']]
            portions=[]
            active=sum(abs(x) for x in r['grip'])
            if active or not sides:
                groups=None
            if sides and not active:
                bodies=set(sides[0]['ids'])|set(sides[1]['ids'])
                require(len(bodies)==sum(len(s['ids']) for s in sides),'duplicated supported body')
                if groups is None or set().union(*groups)!=bodies:
                    groups=[s['ids'] for s in sides]
                if other is not None:
                    require(len(other['ids'])==len(bodies) and set(other['ids'])==bodies,'support mismatch')
                    index={n:j for j,n in enumerate(other['ids'])}
                    for g in groups:
                        if not g:continue
                        subs=[index[n] for n in g]
                        kg=np.array(other['kg'])[subs]
                        require(min(kg)>0,'invalid bound mass')
                        v=np.array(other['v'])[subs]
                        speed=float(np.linalg.norm(kg@v/kg.sum()))
                        portions.append(dict(ids=g,kg=float(kg.sum()),speed=speed))
                        vel.append(speed)
                        support.append(float(9.81*kg.sum()))
                else:
                    # Earlier CPU readouts bound the motion by the fastest
                    # constituent and support by the lightest dry parcel.
                    vel.extend(s['max_v'] for s in sides)
                    support.extend(.00981*weights[n] for n in bodies)
                for group in groups:
                    if {types[j] for j in group}==set(range(6)):
                        ids.append('plate/'+','.join(map(str,group)))
            if not ids:
                vel.append(r['v'])
            # The topping proof counts only kernels with a direct positive
            # food contact, excluding those merely resting on bare china.
            v=dict(hydrated_couscous_g=r['absorbed_dry_g'],
                stock_transfer_ml=water['absorbed_g']+water['free_broth_g']+water['evaporated_g'],
                sliced_onion_g=free[1],sliced_pepper_g=free[2],diced_cucumber_g=free[3],
                covered_hydration_s=r['covered'],absorbed_stock_g=water['absorbed_g'],
                pooled_stock_g=water['free_broth_g'],fork_work_J=fork_J,
                crumbled_feta_g=r['released_curds'],pesto_in_salad_g=sum(s['pesto'] for s in sides),
                pine_nuts_on_food_g=sum(s['nut_food_g'] for s in sides),servings=len(ids))
            # Bound pesto mass establishes the absence of dressed food
            # at reset only. It is not the mass of the salad after mixing.
            if not i:
                require(r['pesto_g']==0.,'pre-dressed salad')
                v['dressed_salad_g']=sum(s['kg']*1000 for s in portions)
            yield dict(tick=i,source='dynamics.py tick '+str(i),values=v,lots=lots,served_ids=ids,
                    min_support_N=min(support),assist_N=active,max_speed_m_s=max(vel),portions=portions)
            prev=r

def measure_contact(d,t,ns,typ,edible):
    st=d.stock
    p=d.fp[:,:3]
    local=st.local(d.pose['plate'],p)
    plate=(np.linalg.norm(local[:,:2],axis=1)<.153)&(local[:,2]>.003)&(local[:,2]<.12)
    sides=[]
    # Actual IDs, food contacts and dry+bound masses on each side of the plate centre.
    if plate.any():
        support=d.supported(1)&plate
        links=np.vstack(d.recent)
        a,b=links[:,:2].astype(int).T
        touching=np.zeros(len(p),bool)
        pairs=(b>=0)&support[a]&support[b]
        a,b=a[pairs],b[pairs]
        touching[a[typ[b]!=5]]=True
        touching[b[typ[a]!=5]]=True
        for side in [local[:,0]<0,local[:,0]>=0]:
            mask=support&side
            sides.append(dict(ids=np.flatnonzero(mask),g=1000*np.bincount(typ[mask],weights=st.mass[mask],minlength=6),
               water=1000*st.water[mask].sum(),pesto=1000*st.glaze[mask].sum(),
               nut_food_g=1000*st.mass[mask&touching&(typ==5)].sum(),
               max_v=np.linalg.norm(d.fv[mask,:3],axis=1).max(initial=0)))
    # Native links store positive blade or platen work and rupture time.
    on_board=d.links[:,9]<0
    held=np.zeros(len(p),bool)
    held[d.links[on_board,:2].astype(int)]=True
    cut=~held&edible
    broken=~on_board
    if np.any(d.links[broken,8]<=0):raise ValueError('rupture without work')
    left={}
    for src in (2,4,14):
        container=st.contained(d.pose[d.names[src]],p,d.names[src])
        left[d.names[src]]=1000*st.mass[(ns==src)&container].sum()
    row=dict(tick=t,time=d.t,material=d.material_t,covered=d.cover_time,seated=d.seated,
        lid_N=d.tools[10,28],water=st.balance(),left=left,pesto_reserve=st.reserve*1000,
        pesto_g=1000*st.glaze.sum(),absorbed_dry_g=1000*st.mass[st.water>0].sum(),
        fractured=np.bincount(typ[d.links[broken,0].astype(int)],minlength=6),work=d.links[:,8].sum(),
        free_g=1000*np.bincount(typ[cut],weights=st.mass[cut],minlength=6),
        released_curds=1000*st.mass[(typ==4)&(d.events[:,0]>=0)].sum(),
        grip=np.linalg.norm(d.tools[:,16:19],axis=1),support=d.tools[1,28],plate_v=d.tools[1,6:9],
        v=np.linalg.norm(d.fv[edible,:3],axis=1).max(),sides=sides,
        stats=d.stats[:,:2].sum(0),fork=d.tools[12,:9],spoon=d.tools[13,:9],
        grain_C=st.temp[st.grain].mean())
    # Consecutive free plate controls. Record momentum and mass by
    # immutable body, so a centreline crossing cannot change membership.
    if plate.any() and not row['grip'].any():
        ids=np.flatnonzero(support)
        row['released']=dict(ids=ids,kg=(st.mass+st.water+st.glaze)[ids],
            v=d.fv[ids,:3],pesto=st.glaze[ids],
            nut_ids=np.flatnonzero(support&touching&(typ==5)))

    return row

class SharedSolver:
    """One 240 Hz tensor world, already containing ALOHA."""
    def __init__(self,s):
        import omni.physx,omni.physics.tensors as tensors
        from pxr import UsdUtils
        self.t=0.
        self.sid=UsdUtils.StageCache.Get().Insert(s).ToLongInt()
        self.sim=omni.physx.get_physx_simulation_interface()
        self.sim.attach_stage(self.sid)
        self.step(1.e-6)
        self.view=tensors.create_simulation_view('numpy',self.sid)
    def step(self,dt):
        self.sim.simulate(dt,self.t)
        self.sim.fetch_results()
        self.t+=dt
    def close(self):self.view.invalidate()

def bridge_source(path):
    """Measure CPU contact and transfer state with the active physical model."""
    text=path.read_text()
    def edit(old,new):
        nonlocal text
        if text.count(old)!=1:raise ValueError('different speed635 kernel '+old[:35])
        text=text.replace(old,new)
    edit(' V tipv[2];',''' V tipv[2];
 double* arm=nullptr; // two actual [xyzw, angular velocity, contact impulse] rows
 double* moment=nullptr;
 double* witness=nullptr;
 int half=0,capacity=0,hits=0;
 void tool_contact(const Pair& c,const V& J,double imp,const V& velocity,double work){
    if(!arm || c.wall<12 || c.wall>13)return;
    int h=hits++;
    if(h>=capacity)return;
    double* dest=witness+21*h;
    dest[0]=half;dest[1]=c.wall;dest[2]=c.i;dest[3]=b[c.i].lot;
    dest[4]=imp;dest[5]=work;
    Map<V>(dest+6)=J;Map<V>(dest+9)=velocity;Map<V>(dest+12)=c.site;
    Map<V>(dest+15)=t[c.wall].p;Map<V>(dest+18)=b[c.i].p;
 }''')
    edit('   auto& a=t[j];V p=n.x-a.p;', '''   auto& a=t[j];V p=n.x-a.p;
   // All tines and the curved spoon surface are defined in tool coordinates.
   if(arm)p=a.R.transpose()*p;''')
    edit('   if(d>1e-9)plane(n,j,sep/d,d-r-edge,.40);','''   if(d>1e-9){
     V normal=sep/d;
     if(arm)normal=a.R*normal;
     plane(n,j,normal,d-r-edge,.40);
   }''')
    edit('     if(active==12 || active==13)stir(n,active,r);','''     if(active==12 || active==13)stir(n,active,r);
     else if(arm){
       if(arm[7]>0.)stir(n,12,r);
       if(arm[15]>0.)stir(n,13,r);
     }''')
    edit('         u[19]+=work*2600.;u[21]+=imp;', '''         u[19]+=work*2600.;u[21]+=imp;
         tool_contact(c,load,imp,Packet::load(packet.u,l),work);''')
    edit('   else {a.p+=a.v*dt;}','''   else {
     a.p+=a.v*dt;
     if(arm){
       double omega=a.w.norm();
       if(omega>1.e-12)a.R=a.R*AngleAxisd(omega*dt,a.w/omega).toRotationMatrix();
     }
   }''')
    edit('   e->step(Map<V>(target),Map<V>(target+3),hyd,tools,split);','''   e->half=n;
   e->step(Map<V>(target),Map<V>(target+3),hyd,tools,split);
   if(e->arm)for(int k=0;k<2;k++){
     auto& tool=e->t[k+12];
     // Equivalent wrench at this exchange's measured PhysX origin.
     Map<V>(e->moment+k*3)+=.5*(tool.tau+(tool.v*(n*dt)).cross(tool.load));
   }''')
    text+="""
extern "C" int exchange_robot(Engine* e,double* target,double* hydro,double* tools,double* stats,
                                double* arms,double* moments,double* log,int capacity){
  e->arm=arms; e->moment=moments; e->witness=log; e->capacity=capacity; e->hits=0;
  for(int k=0;k<2;k++){
     auto &tool=e->t[k+12]; auto input=arms+8*k;
     tool.R=Q(input[3],input[0],input[1],input[2]).normalized().toRotationMatrix();
     tool.w=tool.R.transpose()*Map<V>(input+4);
  }
  fill_n(moments,6,0.);
  // Exactly two original 480 Hz solves. Neither tool ever gets a fixture.
  advance(e,-1,target,hydro,tools,stats,1);
  e->arm=e->moment=e->witness=nullptr;
  return e->hits;
}
"""
    path.write_text(text)

def body_source(text):
    def edit(a,b):
        nonlocal text
        if text.count(a)!=1:raise ValueError('different speed635 exchange '+a[:45])
        text=text.replace(a,b)
    edit('        self.tools[12:14,6:9]=self.view.get_velocities()[self.tool_order,:3]',
         '''        self.body_velocity=self.view.get_velocities()[self.tool_order]
        self.tools[12:14,6:9]=self.body_velocity[:,:3]''')
    edit('                lib.advance(self.sim,idx,target,self.stock.hydro,self.tools,self.stats[j],int(self.native is not None))',
         '''                if idx!=-1 or split:raise RuntimeError("unsupported drive")
                self.robot.exchange(j,target)''')
    edit('                if idx in (12,13):\n                    self.tool_forces[:]=self.tools[12:14,19:22]',
         '''                if self.robot.loaded:
                    self.tool_forces[:]=self.tools[12:14,19:22]''')
    edit('self.view.apply_forces_and_torques_at_position(self.loads,self.zero_torque,self.positions,self.full,True)',
         'self.view.apply_forces_and_torques_at_position(self.loads,self.robot.torque,self.positions,self.full,True)')
    return text

class Exchange:
    """The incoming impulse is resolved in this control tick, on this tool."""
    def __init__(self,d,h,lib):
        import ctypes as C
        self.d=d
        self.h=h
        self.original=lib.advance
        self.fn=lib.exchange_robot
        array=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
        self.fn.argtypes=[C.c_void_p]+[array]*7+[C.c_int]
        self.fn.restype=C.c_int
        self.measured=np.zeros((2,8))
        self.arm_history=np.zeros((12,2))
        self.origins=np.zeros((12,2,3))
        self.angular=np.zeros((2,3))
        self.torque=np.zeros((2,3),'f')
        self.forces=np.zeros((12,2,3))
        self.moments=np.zeros_like(self.forces)
        self.buf=np.zeros((len(d.nodes)*4,21))
        self.names={'T_fork':0,'T_spoon':1}
        self.reset()
    def reset(self):
        self.prior=np.zeros(2)
        self.arm_history.fill(0)
        self.forces.fill(0)
        self.moments.fill(0)
        self.origins.fill(0)
        self.samples=[]
        self.J=np.zeros(2)
        self.loaded=False
    def exchange(self,j,target):
        d=self.d
        if not d.native or d.active_grips or (d.tools[12:14,16:19]!=0).any():raise RuntimeError('fixture')
        total=np.zeros(2)
        for pair,(ns,_) in self.h.hits.items():
            a,b=pair
            if b in self.names:b,a=a,b
            if a in self.names and b.startswith(('robot_fl_link','robot_fr_link')):
                total[self.names[a]]+=ns
        self.arm_history[j]=total-self.prior
        self.prior=total
        if np.min(self.arm_history[j])<0 or (not j and np.any(total)):raise RuntimeError('stale impulse')
        self.origins[j]=d.tools[12:14,:3]
        # Neither tool has a fixture. For a distant, undriven tool the native
        # passive calculation remains exact, including both particle solves.
        if not np.any(self.arm_history[j]):
            self.loaded=False
            self.original(d.sim,-1,target,d.stock.hydro,d.tools,d.stats[j],1)
            return
        self.measured[:,:4]=d.measured[:,3:]
        self.measured[:,4:7]=d.body_velocity[:,3:]
        self.measured[:,7]=self.arm_history[j]
        n=self.fn(d.sim,target,d.stock.hydro,d.tools,d.stats[j],self.measured,self.angular,
                  self.buf,len(self.buf))
        if n<0 or n>len(self.buf):raise RuntimeError('contact overflow')
        self.loaded=n>0
        if np.any(d.tools[:,16:19]):raise RuntimeError('unexpected drive')
        if not n:return
        self.forces[j]=d.tools[12:14,19:22]
        self.moments[j]=self.angular
        self.torque[d.tool_order]=self.angular
        rows=self.buf[:n]
        self.samples.append(dict(exchange=j,contacts=rows.copy()))
        for k in range(2):
            impact=rows[rows[:,1]==12+k]
            if not len(impact):continue
            if self.arm_history[j,k]<=0:raise RuntimeError('unattributed work')
            self.J[k]+=impact[:,5].sum()
            d.acoustic.append((j/240.,d.measured[k,:3].tolist(),float(impact[:,4].sum()*240.),
                               d.names[12+k],np.linalg.norm(d.body_velocity[k,:3])))
    def report(self):
        return dict(pair_impulse_Ns=self.arm_history,origin_m=self.origins,reaction_N=self.forces,
                    moment_Nm=self.moments,events=self.samples,work_J=self.J)

def eigen_include666():
    import os
    include=Path(os.environ.get("EIGEN3_INCLUDE_DIR","/usr/include/eigen3"))
    if not all((include/"Eigen"/f).is_file() for f in ("Core","Dense","Geometry","src/Core/util/Macros.h")):
        raise FileNotFoundError("missing Eigen 3.4 headers: "+str(include))
    return str(include)

def compile666(tmp):
    import shlex
    bridge_source(tmp/"contact.cpp")
    build=tmp/'build.sh'
    text=build.read_text()
    assert '-I/usr/include/eigen3' in text
    build.write_text(text.replace('-I/usr/include/eigen3','-I'+shlex.quote(eigen_include666())))
    subprocess.run(['bash',str(tmp/'build.sh')],check=True)

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host

        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        compile666(tmp)
        sys.path.insert(0,str(tmp))
        import geometry,ingredients,food,plan,sensing
        geometry.REF=self.refs
        self.k=ingredients.build(h.stage)
        self.plan=plan
        self.sound=sensing.Microphones()
        self.motion=plan.Motion('unactuated','',[(0,plan.home('bowl')),(.05,plan.home('bowl'))])
        self.tmp=tmp
        self.lots=food.LOTS
    def attach(self):
        path=self.tmp/'dynamics.py'
        s=body_source(path.read_text())
        line='from robokitchen.backends.isaacsim.physics import Solver'
        assert s.count(line)==1
        scope=dict(__name__='robot_contact',__file__=str(path),Solver=SharedSolver)
        exec(compile(s.replace(line,'pass'),str(path),'exec'),scope)
        self.d=scope['Physics'](self.k)
        assert self.d.native.sid==self.host.sid
        self.exchange=self.d.robot=Exchange(self.d,self.host,scope['lib'])
    def start(self):
        k=self.k;d=self.d;st=d.stock
        self.ns=np.array([r['board'] for r in k.food])
        self.typ=d.f[:,13].astype(int)
        self.edible=np.array([r.get('part')!='stem' for r in k.food])
        self.proj=projector(plain(dict(calibration=json.loads((self.folder/'amounts.json').read_bytes())['lots'],
                    lots=self.lots,types=self.typ,parents=[r['parent'] for r in k.food],boards=self.ns,
                    edible=self.edible,g=st.mass*1000,links=d.links[:,:7],names=d.names)))
        self.snapshot()
    def advance(self):
        self.exchange.reset()
        self.d.tick(self.motion,0.)
        if self.d.active_grips:raise RuntimeError('native grip')
        self.pcm=self.sound.sample(self.d)
    def finish_tick(self):
        self.tick=self.host.tick
        assert abs(self.d.t-self.tick*.05)<1e-7
        self.snapshot()
    def target_pose(self):return self.d.measured[0,:3]
    def snapshot(self):
        next(self.proj)
        r=measure_contact(self.d,self.tick,self.ns,self.typ,self.edible)
        r['robot']=self.exchange.report()
        out=self.proj.send(plain(r))
        out.update(robot=r['robot'],native_grip_N=r['grip'],stats=self.d.stats,graincup_remaining_g=r['left']['graincup'])
        out.update(contacts=self.contacts(),tools_pose=self.d.measured.copy())
        out['assist_N']=max(out['assist_N'],sum(out['contacts'].values()))
        self.packet=plain(out)
    def sync_display(self):
        if self.tick!=self.display:
            self.k.publish(self.d)
            self.d.stock.draw(self.d.pose,self.d.fp[:,:3])
            self.display=self.tick
    def surface(self):
        return {'/World':294.15,**{r['path']:273.15+self.d.stock.temp[i] for i,r in enumerate(self.k.food)}}
    def close(self):self.d.close()
