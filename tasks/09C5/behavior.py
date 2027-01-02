"""Single-stage ALOHA station with native utensil mechanics and no scripted policy."""
import ast, importlib, importlib.util, sys, os, math, types
from pathlib import Path
import numpy as np
from pxr import UsdPhysics as P

TASK='09C5'

def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray,set)):return [plain(y) for y in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not math.isfinite(x):raise ValueError('nonfinite '+TASK+' observation')
    return x

def project666(row):
    """Read-through sensors until the authored event channel has latched.

    The sparse native packet is never changed. event_latches contains only
    values witnessed by the original 650 sampler. A through-reading cannot
    contribute to a milestone: the same frozen conjunction also requires the
    full batch's elapsed fry time or a positive minimum coating mass.
    """
    import math
    def check(ok,why):
        if not ok:raise ValueError('09C5: '+why)
    def num(x):
        check(type(x) in (float,int) and math.isfinite(x),'invalid sensor sample')
        return x
    v=row['values']; out=v.copy()
    modes={}; latched={}
    tick=row['tick']
    check(type(tick) is int and tick>=0,'invalid tick')
    oil=num(row['oil_C'])
    pan=abs(num(row['pan_power_W']))
    entries=row['oil_entries']; table=row['entry_tick_C']
    check(len(entries)==16 and len(table)==2 and all(type(x) is int and x>=0 for x in entries),
          'missing immersion identity')
    for n,(field,seconds) in enumerate((('first_oil_C','first_fry_s'),('second_oil_C','second_fry_s')),1):
        ids={str(i) for i,x in enumerate(entries) if x>=n}
        samples=table[n-1]
        check(set(samples)==ids,'entry identity gap at '+field)
        temps=[]
        for i,(k,temp) in samples.items():
            check(type(k) is int and 0<k<=tick,'invalid oil edge')
            if n==2:check(table[0][i][0]<k,'nonsequential oil entry')
            temps.append(num(temp))
        series=row['fry%d_s'%n]
        check(len(series)==16 and num(v[seconds])==min(num(x) for x in series) and v[seconds]>=0,
              'unresolved batch duration')
        if len(temps)==16:
            check(max(temps)-min(temps)<1. and field in v and num(v[field])==min(temps),
                  'missing or nonuniform completed '+field)
            modes[field]='entry_latched'; latched[field]=v[field]
        else:
            # Unlatched live bath reading, which can be ambient even for an
            # empty vessel. Never move an entry or substitute for a lost latch.
            check(field not in v and v[seconds]==0 and num(v['second_fry_s'])==0 and
                  num(v['min_crust_g'])==0, 'oil edge missing after frying')
            check(all(series[i]==0 for i,x in enumerate(entries) if x<n),
                  'piece has elapsed fry time but no entry')
            modes[field]='live_unlatched_oil_C';out[field]=oil
    key='heat_at_syrup_transfer_W'
    coat=row['coat_kg']; contacts=row['pan_contact']
    check(len(coat)==len(contacts)==16 and all(type(x) is bool for x in contacts)
          and min(num(x) for x in coat)>=0 and num(v['min_syrup_g'])==1000*min(coat)
          and num(v['glazed_pieces'])==sum(x>0 for x in coat),'unresolved coating')
    if key in v:
        check(tick>0 and num(v[key])>=0 and (not any(contacts) or v[key]>=pan),
              'inconsistent pan contact peak')
        modes[key]='transfer_latched';latched[key]=v[key]
    else:
        check(not any(contacts) and not any(coat) and v['min_syrup_g']==0 and v['glazed_pieces']==0,
              'missing transfer peak')
        modes[key]='live_unlatched_pan_power_W';out[key]=pan
    return dict(row,values=out,event_latches=latched,channel_modes=modes)

class Station:
    spatial_paths=()
    def __init__(self,h):
        self.host=h
        assert h.task==TASK
        self.folder=Path(h.payload).resolve()/'task'
        self.refs=self.folder.parents[3]/'references'
        self.pkg='_robot650_'+TASK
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
        return dict(physical=project666(self.packet))
    def audio(self):
        if self.pcm is None:raise RuntimeError('missing native PCM')
        return self.pcm
    def close(self):pass
    def sync_display(self):pass
    def brief(self,m):return m['values']
    def contacts(self):
        return {'/'.join(k):20.*float(v[0]) for k,v in self.host.hits.items() if v[0]>0 and
                any(p.startswith('robot_') for p in k) and not all(p.startswith('robot_') for p in k) and 'robot_base' not in k}
import json,shutil,subprocess
from scipy.spatial.transform import Rotation

class Drops(list):
    # Python array equality cannot identify an arriving droplet when a
    # second one of the same ingredient overtakes it.
    def remove(self,item):
        for j,obj in enumerate(self):
            if obj is item:
                del self[j]
                return
        raise ValueError('unknown droplet')

class Blade:
    """Observe the native 240 Hz knife law, never author an actuator target."""
    def __init__(self,adapter):
        self.a=adapter
        self.w=w=adapter.w
        self.k=w.index['knife']
        self.fb=w.feedback.tools
        w.feedback.tools=self.substep
        root=adapter.module('root')
        self.base=float(root.BOARD[2]+.0005)
        self.top=float(max(w.high))
        self.seams=[(root.BOARD[0],root.BOARD[1],0.,1)]
        scale=w.scene.scale
        for u,slope in zip(root.CUTS[1:-1],root.SLOPES[1:-1]):
            self.seams.append((root.BOARD[0]+scale*.227*(u-.5),
                    root.BOARD[1]+.0038*np.sin(2*np.pi*u)*scale,math.atan2(1.,slope),0))
        self.cut=set()
        self.reset()
        self.last=0.
        self.lock=None
        self.contact=0.
        self.peak=0.
        self.rows=[]
    def reset(self):
        self.active=None
        self.w.cut=None
        self.w.cutwork=0.
        self.descending_Ns=0.
        self.start=None
    def begin(self):
        self.rows=[]
        self.peak=self.last=0.
    def distance(self,xyz,R):
        if R[2,2]<.995:return None
        for j,(x,y,yaw,axis) in enumerate(self.seams):
            if j in self.cut:continue
            if abs(xyz[axis]-(x,y)[axis])>=.006:continue
            arc=xyz[:2]-(x,y)
            if abs(arc[1-axis])>(.010 if j==0 else .04):continue
            # The projected edge must span the interface, along its tangent.
            if abs(R[0,0]*math.cos(yaw)+R[1,0]*math.sin(yaw))<.996:continue
            return j
    def substep(self,w,p,v):
        f,tor,react,drive=self.fb(w,p,v)
        xyz=p[self.k,:3];z=float(xyz[2])
        # Passive viscous drag on the guide, dissipative in-plane only.
        f[self.k,:2]-=35.*v[self.k,:2]
        tor[self.k,2]-=.13*v[self.k,5]
        rot=Rotation.from_quat(p[self.k,3:]).as_matrix()
        # Preload a passive brake at the ACTUAL carriage XY and yaw
        # as the handle is pushed below its neutral height. Open it
        # when the carriage rises back. Never use a seam as a target.
        yaw=math.atan2(rot[1,0],rot[0,0])
        down=self.w.targets[self.k,2]-z
        if down<.00025:self.lock=None
        if down>.001 and self.lock is None:self.lock=(xyz[:2].copy(),yaw)
        if self.lock is not None:
            mass=float(w.mass[self.k,0])
            f[self.k,:2]=mass*(34000.*(self.lock[0]-xyz[:2])-235.*v[self.k,:2])
            err=self.lock[1]-yaw
            tor[self.k,2]=w.inertia[self.k,2,2]*(18000.*math.atan2(math.sin(err),math.cos(err))-200.*v[self.k,5])
        force=sum(a[0] for pair,a in self.a.host.hits.items() if
               'Tool_knife' in pair and any(k in ('robot_fl_link7','robot_fl_link8','robot_fr_link7','robot_fr_link8') for k in pair))
        delta=max(0.,force-self.last);self.last=force
        self.contact=delta
        j=self.distance(xyz,rot)
        if self.active!=j or z>=self.top and self.w.cutwork>0.:self.reset()
        if j is not None and z>=self.top:
            self.active=j
            self.start=(self.a.tick+1,len(self.rows))
        if self.active is not None:
            x,y,yaw,axis=self.seams[j]
            w.cut=(self.top,self.base,axis,(x,y)[axis])
            if self.base-.001<z<self.top and v[self.k,2]<0.:
                self.descending_Ns+=delta
            if z<self.base+.002 and w.cutwork>.028 and self.descending_Ns>0.:
                self.event=(j,float(w.cutwork),xyz.tolist(),self.start,
                            self.descending_Ns,len(self.rows))
        self.peak=max(self.peak,w.cutwork)
        self.rows.append([*xyz,*p[self.k,3:],v[self.k,2],delta,w.cutwork,self.active])
        return f,tor,react,drive
    def finish(self):
        if len(self.rows)!=12:raise RuntimeError('missing cutter state')
        if getattr(self,'event',None) is None:return
        j,J,p,begin,load,sub=self.event
        self.event=None
        if not self.a.board_Ns>0.:return
        self.cut.add(j)
        # Root pieces are authored from two half-sections for each axial band.
        # The lengthwise stroke alone releases no bite. Each band has to be
        # severed at both internal interfaces before the board clamps can open.
        ids=[]
        for i,joint in enumerate(self.w.scene.joints):
            k=i//2
            if joint.Get() and 0 in self.cut and (k==0 or k in self.cut) and (k==7 or k+1 in self.cut):
                joint.Set(False)
                ids.append(i)
        self.a.r.fractures.append(dict(seam=j,tick=self.a.tick+1,work_J=J,blade_xyz=p,
            first=begin,substep=sub,driving_impulse_Ns=load,edge_board_Ns=self.a.board_Ns,released_ids=ids))
        self.reset()

class Adapter(Station):
    steps_per_tick=12
    def install(self):
        h=self.host
        tmp=Path(h.root)/'native'
        shutil.copytree(self.folder,tmp,ignore=shutil.ignore_patterns('*.so','__pycache__'))
        subprocess.run(['c++','-std=c++17','-O3','-march=native','-fPIC','-shared',
           *[str(tmp/(n+'.cpp')) for n in ('finish','feedback','candidates','heat')],'-o',str(tmp/'libfinish.so')],check=True)
        sys.modules[self.pkg].__path__=[str(tmp)]
        src=tmp/'scene.py'
        line="BASE=Path(os.environ['EN26_TRIAL_ROOT']).parent/'references'"
        data=src.read_text()
        assert data.count(line)==1
        src.write_text(data.replace(line,"BASE=Path("+repr(str(self.refs))+")"))
        self.scene=self.module('scene').Scene(h.stage)
        # Complete the contact cover on the authored spine and handle only.
        # No new body, prescribed motion or position target.
        box=self.module('scene').box
        box(h.stage,'/World/Tool_knife/Spine',(.018,0,.037),(.14,.0022,.009),None,True,True)
        box(h.stage,'/World/Tool_knife/Handle',(.145,0,.035),(.114,.014,.014),None,True,True)
        from pxr import Sdf, PhysxSchema as X
        box(h.stage,'/World/Tool_knife/Edge',(-.016,0,.002),(.17,.0022,.0035),None,True,True)
        X.PhysxContactReportAPI.Apply(h.stage.GetPrimAtPath('/World/Tool_knife')).CreateThresholdAttr(0.)
        # Passive bearing on the knife carriage: retain free in-plane yaw
        # and translation; no feedback from food or reference trajectories.
        h.stage.GetPrimAtPath('/World/Tool_knife').CreateAttribute(
                'physxRigidBody:lockedRotAxis',Sdf.ValueTypeNames.Int).Set(3)
        # Re-enable the two authored bearings. No angular motor or
        # position target. The stage readback determines supplied heat.
        self.dials=('FrontLeft','FrontRight')
        for name in self.dials:
            body=h.stage.GetPrimAtPath('/World/'+name)
            joint=P.RevoluteJoint.Get(h.stage,'/World/'+name+'/Mount')
            assert P.RigidBodyAPI(body) and joint and joint.GetAxisAttr().Get()=='Y'
            P.RigidBodyAPI(body).CreateKinematicEnabledAttr(False)
            joint.CreateJointEnabledAttr(True)
        # The stock cups have a visible rim but the original carrier
        # supplies only a tiny inertia proxy. Add a convex collision skin
        # on each authored glass envelope with no change to stock or pose.
        for key in self.scene.stockheight:
            shape=h.stage.GetPrimAtPath('/World/Tool_'+key+'/Vessel')
            P.MeshCollisionAPI.Apply(shape).CreateApproximationAttr('convexHull')
            self.module('scene').collision(shape,False)
        self.material=self.module('material')
        self.sound=self.module('sensing').Audio(935)
        self.rng=np.random.default_rng(935)
    def attach(self):
        self.w=w=self.module('physics').World(self.scene)
        if w.sid!=self.host.sid or w.sv.device_ordinal!=-1:raise RuntimeError('unexpected stage or device')
    def start(self):
        w=self.w
        self.m=m=self.material.Material(w.massfood,[h.area for h in self.scene.hulls])
        self.seeds=self.module('seeds').Seeds(w,np.random.default_rng(935))
        # Only the native per-tick material coupling is used. No script
        # iterator, target motion, scripted cutting or grasp is issued.
        self.r=self.module('recipe').Recipe(w,m,self.seeds,'robot')
        self.initial=w.targets.copy()
        self.blade=Blade(self)
        self.paths={}
        self.board_Ns=0.
        self.tray_Ns=np.zeros(len(m.m))
        self.sub=self.host.sim.subscribe_contact_report_events(self.collect)
        self.entry=({}, {})
        self.transfer=self.liner_emission=None
        self.prevcoat=m.coat.copy()
        self.prevbrown=m.brown.copy()
        self.brown_start=m.brown.copy()
        self.prev_entries=m.crossings.copy()
        self.prev_count=self.seeds.n
        self.clamps=[j.Get() for j in self.scene.joints]
        assert all(self.clamps) and len(self.clamps)==16
        w.net=w.contact.get_net_contact_forces(w.h)[w.contact_rows].copy()
        self.angles=self.read_dials()
        self.missed={k:0. for k in ('oil','water','sugar','soy')}
        self.delivered={k:0. for k in self.missed}
        self.r.jet=Drops()
        self.sample()
    def read_dials(self):
        return [math.degrees(Rotation.from_matrix(self.host.read(k)[1]).as_rotvec()[1]) for k in self.dials]
    def advance(self):
        w=self.w
        if self.r.dosing is not None or self.r.emit or w.grip is not None or w.push is not None or not np.array_equal(w.targets,self.initial):
            raise RuntimeError('reference action on manipulator')
        self.blade.begin()
        self.board_Ns=0.
        self.tray_Ns.fill(0.)
        w.loads(self.m,self.seeds)
        w.step()
        self.blade.finish()
        self.r.tick+=1
        # The 09C4 FrontRight calibration is 14 + .043 W^(-1)
        # degrees. Invert the 09C5 oil law without preselecting a
        # temperature. The skillet has one native (medium) power level.
        self.angles=self.read_dials()
        self.m.medium=self.angles[0]>14.
        requested=np.clip((self.angles[1]-14.)/.043,0.,1950.)
        self.m.oilset=(requested+55.*self.m.Toil+4.*self.material.AMBIENT)/59. if requested else 0.
        self.couple_stock()
        self.pcm=self.sound.frame(w,self.m,self.seeds,self.r)
    def couple_stock(self):
        r,m=self.r,self.m
        # Observe the exact next 50 ms ballistic crossing from Recipe.couple.
        # Native verification aborts on a miss. For free manipulation a miss
        # leaves the inventory but is never admitted to a receiver.
        for drop in r.jet[:]:
            k,p,v,kg=drop
            oil=k=='oil'
            z=m.oil_level if oil else m.syrup_level
            if p[2]+(v[2]-9.81*.05)*.05>z:continue
            d=p[:2]+v[:2]*.05-(self.material.OIL if oil else self.material.PAN)[:2]
            if np.linalg.norm(d)>(.083 if oil else .103):
                self.missed[k]+=kg
                r.jet.remove(drop)
            else:self.delivered[k]+=kg
        # No scheduled dose, preset position or ingredient routing. The
        # native lip and actual inclination alone govern each discharge.
        open_cups=[k for k in self.missed if m.stock[k]>0. and r.mouth(k)[1]<.14]
        r.dosing=open_cups[0] if open_cups else None
        r.emit=r.mouth('sesame')[1]<0.
        r.couple()
        for k in open_cups[1:]:
            lip,_=r.mouth(k)
            other=m.flow
            kg=m.dose(k,.05)
            m.flow+=other
            if kg>0:r.jet.append([k,lip.copy(),np.array([0.,.046,-.08]),kg])
        r.dosing=None
        r.emit=False
        for k in self.missed:
            outside=self.delivered[k]+self.missed[k]+sum(d[3] for d in r.jet if d[0]==k)
            if abs(m.stock[k]+outside-m.issued[k])>1.e-9:raise RuntimeError('lost stock '+k)
    def finish_tick(self):
        self.tick=self.host.tick
        assert self.tick==self.r.tick and abs(self.r.material_s-self.tick*.05)<1e-6
        self.sample()
    def collect(self,headers,data):
        from pxr import PhysicsSchemaTools as ps
        for row in headers:
            if not row.num_contact_data:continue
            a,b=row.collider0,row.collider1
            for prim in (a,b):
                if prim not in self.paths:self.paths[prim]=str(ps.intToSdfPath(prim))
            a,b=self.paths[a],self.paths[b]
            if '/World/Tool_knife/Edge' in (a,b):
                partner=b if a=='/World/Tool_knife/Edge' else a
                if partner=='/World/BoardSupport' or partner.startswith('/World/TaskBoard/'):
                    for i in range(row.contact_data_offset,row.contact_data_offset+row.num_contact_data):
                        self.board_Ns+=abs(data[i].impulse[2])
            if b=='/World/TrayLiner':a,b=b,a
            if a!='/World/TrayLiner' or not b.startswith('/World/Root_'):continue
            j=int(b.split('/')[2][5:])
            for i in range(row.contact_data_offset,row.contact_data_offset+row.num_contact_data):
                self.tray_Ns[j]+=abs(data[i].impulse[2])
    def readings(self,values):
        w,m,r=self.w,self.m,self.r
        for j in np.flatnonzero(m.crossings!=self.prev_entries):
            n=int(m.crossings[j])
            if n!=self.prev_entries[j]+1 or m.wet[j]<=.10:
                raise RuntimeError('inconsistent oil edge')
            if n<=2:self.entry[n-1][int(j)]=(self.tick,float(m.Toil))
            if n==2:self.brown_start[j]=self.prevbrown[j]
        for n,field in enumerate(('first_oil_C','second_oil_C')):
            batch=[x[1] for x in self.entry[n].values()]
            if len(batch)==16 and max(batch)-min(batch)<1.:
                values[field]=min(batch)
        if np.any(m.coat-self.prevcoat>1e-12) or m.syrup_touch.any():
            watts=abs(float(m.power_pan))
            self.transfer=watts if self.transfer is None else max(self.transfer,watts)
        if self.transfer is not None:values['heat_at_syrup_transfer_W']=self.transfer
        # A dry solid in an uncooked potato isn't yet crust. Resolve each
        # identity against the observed start of its own second oil entry.
        dry=.074*m.m-(.0017*m.m-m.starch)
        good=((m.crossings==2)&(m.brown>np.maximum(.22,self.brown_start+.035))&
              (m.core>78)&(m.shellwater<.018*m.m))
        g=self.module('ceramic').gaps(w)
        on=(g[:,0]>-.0012)&(g[:,0]<.0016)&(g[:,1]>-.0012)&(w.net[:,2]>0.)
        count=self.seeds.n
        seedmass=m.issued['sesame']/self.seeds.count
        liner=20.*self.tray_Ns
        if count>self.prev_count and np.any(liner>0.):
            self.liner_emission=(self.tick,float(liner.sum()))
        values.update(min_crust_g=1000.*float(np.min(dry*good)),
           single_fry_pieces_served=int(np.count_nonzero(on&(m.crossings==1))),
           syrup_reduction_g=1000.*m.syrupsteam,min_syrup_g=1000.*min(m.coat),
           sesame_on_food_g=1000.*seedmass*np.count_nonzero(self.seeds.owner[:count]>=0),
           lined_tray_load_N=float(liner.sum()) if self.liner_emission is None else self.liner_emission[1])
        self.prev_entries=m.crossings.copy()
        self.prevbrown=m.brown.copy()
        self.prevcoat=m.coat.copy()
        self.prev_count=count
        return on,dict(plate_gap_m=g,entry_tick_C=self.entry,oil_entries=m.crossings,coat_kg=m.coat,
              pan_contact=m.syrup_touch,pan_power_W=m.power_pan,oil_power_W=m.power_oil,
              brown=m.brown,crust=good,dry_skin_kg=dry,crust_water_kg=m.shellwater,
              fry1_s=m.fry1,fry2_s=m.fry2,soak_s=m.soak,liner_N=liner,
              liner_emission=self.liner_emission,emitted=count)
    def sample(self):
        m,w,r=self.m,self.w,self.r
        joints=[j.Get() for j in self.scene.joints]
        if self.tick==0:
            starts=np.stack([p['start'] for p in self.scene.parts])
            assert np.max(abs(starts-w.pose[:,:3]))<9.81*w.bootstrap_s**2
        ids=sorted(str(x) for x in w.food.prim_paths)
        assert sorted(ids)==['/World/Root_%02d'%i for i in range(16)]
        names={'oil':'frying oil','sesame':'black sesame','soy':'soy sauce','sugar':'sugar','water':'syrup water'}
        lots={}
        for k,name in names.items():
            scale=1000/self.material.DENSITY[k]/(1 if k=='oil' else 15)
            amount=m.issued[k]*scale
            left=m.stock[k]*scale
            lots[name]=dict(issued=amount,unit='ml' if k=='oil' else 'tbsp',remaining=left,used=amount-left)
        freed=~np.asarray(joints,bool)
        lots['sweet potato']=dict(issued=sum(w.massfood)*1000,unit='g',remaining=w.massfood[~freed].sum()*1000,used=w.massfood[freed].sum()*1000)
        values=dict(whole_sweet_potatoes=int(all(joints) and not r.fractures),fried_pieces=int(np.sum(m.crossings>0)),
            glazed_pieces=int(np.sum(m.coat>0)),cut_piece_g=lots['sweet potato']['used'],
            soak_s=float(min(m.soak)),first_fry_s=float(min(m.fry1)),second_fry_s=float(min(m.fry2)),
            drain_ml=m.runoff*1000,blot_gain_g=m.towelwater*1000,pieces_left_in_oil=int(np.sum(m.wet>0)))
        contacts=self.contacts()
        on,extra=self.readings(values)
        self.packet=plain(dict(tick=self.tick,source='native:'+str(self.tick),values=values,lots=lots,
            served_ids=['plate/'+'+'.join(ids)] if on.all() and freed.all() else [],
            assist_N=sum(contacts.values()),min_support_N=w.net[:,2].min(),max_speed_m_s=np.linalg.norm(w.vel[:,:3],axis=1).max(),
            cup_up={k:r.mouth(k)[1] for k in self.scene.stockheight},miss_kg=self.missed,arrival_kg=self.delivered,
            oilpot_kg=m.oilpot,jet=r.jet,tool_pose_xyzw=w.tp,tool_ids=w.names,
            dial_deg=self.angles,pan_C=m.Tpan,board_Ns=self.board_Ns,knife_states=self.blade.rows,knife_xyzw=w.tp[self.blade.k],fractures=r.fractures,cut_peak_J=self.blade.peak,
            **extra,arm_contacts_N=contacts,pose_xyzw=w.pose,root_v=w.vel,net_N=w.net,clamps=joints,
            arm_assist_N=sum(contacts.values()),skin_C=m.skin,core_C=m.core,tool_xyz=w.tp[:,:3],
            immersion=m.wet,oil_C=m.Toil,elapsed_s=r.material_s))
    def target_pose(self):return self.w.pose[5,:3]
    def sync_display(self):
        if self.display!=self.tick:
            self.w.sync()
            self.scene.update(self.m,self.seeds.x[:self.seeds.n],self.rng,self.r)
            self.display=self.tick
    def surface(self):
        m=self.m
        return {'/World':294.15,'/World/BlueSkillet':m.Tpan+273.15,'/World/Stockpot':m.Toil+273.15,
            '/World/BathSurface':m.Twater+273.15,**{'/World/Root_%02d'%j:t+273.15 for j,t in enumerate(m.skin)}}
    def close(self):
        self.sub=None
        self.w.sv.invalidate()
        import carb.settings
        config=carb.settings.get_settings()
        for key,value in self.w.writeback.items():
            if value is None:config.destroy_item(key)
            else:config.set_bool(key,value)
