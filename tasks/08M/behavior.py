"""A single station, loaded via the selected solver package in an isolated namespace."""
from pathlib import Path
import importlib, importlib.util, json, math, os, sys
import numpy as np
from pxr import UsdPhysics as P, PhysxSchema as X, PhysicsSchemaTools as T

def plain(obj):
    if isinstance(obj,dict):return {str(k):plain(v) for k,v in obj.items()}
    if isinstance(obj,set):return sorted(plain(v) for v in obj)
    if isinstance(obj,(tuple,list,np.ndarray)):return [plain(v) for v in obj]
    if isinstance(obj,np.generic):obj=obj.item()
    if isinstance(obj,float) and not math.isfinite(obj):raise ValueError('nonfinite sensor value')
    return obj

class Base:
    spatial_paths=()
    substeps=1
    def __init__(self,h):
        self.host=h
        if (h.task,h.station["revision"])!=(TASK,REVISION):
            raise ValueError("Incorrect physical model")
        self.source=h.payload
        self.root=h.root.parent
        directory=self.source/'task'
        self.module='_behavior_'+h.task
        if self.module not in sys.modules:
            if (directory/'__init__.py').is_file():
                spec=importlib.util.spec_from_file_location(self.module,directory/'__init__.py',submodule_search_locations=[str(directory)])
                package=importlib.util.module_from_spec(spec)
                sys.modules[self.module]=package
                spec.loader.exec_module(package)
            else:
                import types
                package=types.ModuleType(self.module)
                package.__path__=[str(directory)]
                sys.modules[self.module]=package
        if Path(sys.modules[self.module].__path__[0])!=directory:raise RuntimeError('mixed task modules')
        self.tick=0
        self.display=-1
        self.rows=[]
        self.pending=False
        self.packet=self.pcm=self.meter=None
    def native(self,name):
        return importlib.import_module(self.module+'.'+name)
    def dynamic(self,paths):
        self.tracked=set()
        for path in paths:
            body=P.RigidBodyAPI.Get(self.host.stage,path)
            if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
                raise RuntimeError('missing movable body '+path)
            self.tracked.add(path.rsplit('/',1)[1])
    def probe_pose(self):
        tr=self.host.eng.get_rigidbody_transformation(self.probe)
        if not tr['ret_val']:raise RuntimeError(self.probe)
        return [float(tr['position'][i]) for i in range(3)]+[float(tr['rotation'][i]) for i in range(4)]
    def ears(self):
        pos,rot=self.host.base_pose()
        return pos+np.array([[.16,.043,1.64],[.16,-.127,1.64]])@rot.T
    def loads(self):
        out={}
        for pair,(impulse,point) in self.host.hits.items():
            if impulse<=0 or not any(k.startswith('robot_') for k in pair):continue
            for k in pair:
                if k in self.tracked:out[k]=out.get(k,0.)+20*float(impulse)
        return out
    def snapshot(self,values,**extras):
        loads=self.loads()
        self.packet=plain(dict(tick=self.tick,values=values,robot_force_N=sum(loads.values()),robot_loads_N=loads,
                               ears_m=self.ears(),substeps=len(self.rows),**extras))
    def ready(self):
        if self.packet is None or self.pending or self.rows or self.tick!=self.host.tick:raise RuntimeError('incomplete interval')
    def measure(self):
        self.ready()
        return {'physical':self.packet}
    def audio(self):
        self.ready()
        if self.pcm is None:raise RuntimeError('no sound interval')
        return self.pcm
    def durations(self):yield from (1/(20*self.steps_per_tick),)*self.steps_per_tick
    def before(self,dt):
        if self.pending or self.tick!=self.host.tick:raise RuntimeError('unexpected physics call')
        self.pre(dt)
        self.pending=True
    def after(self,dt):
        if not self.pending:raise RuntimeError('missing solve')
        self.rows.append(self.post(dt))
        self.pending=False
    def finish_tick(self):
        if self.pending or self.host.tick!=self.tick+1 or len(self.rows)!=self.steps_per_tick:raise RuntimeError('wrong tick')
        self.tick=self.host.tick
        self.commit()
        self.rows.clear()
    def sync_display(self):
        self.ready()
        if self.display!=self.tick:
            self.paint()
            self.display=self.tick
    def close(self):
        if self.meter is not None:
            for key in ('subscription','joint_subscription','sub'):
                if hasattr(self.meter,key):setattr(self.meter,key,None)
        self.meter=None

TASK='08M'
REVISION='water05'

class Adapter(Base):
    steps_per_tick=2
    probe='/Top/Cup/Graduate'
    def install(self):
        stage=self.host.stage
        if stage.GetPrimAtPath('/Top'):raise RuntimeError('expected kitchen_08 base before water638')
        self.code=self.native('plant')
        self.scene=self.native('scene')
        self.scene.DATA=self.root/'references/runtime'
        self.surfaces=self.scene.Surfaces(stage,self.scene.prepare(stage))
        self.dynamic(self.code.PATHS.values())
        self.ids={k:T.sdfPathToInt(p) for k,p in self.code.PATHS.items()}
        self.names={v:k for k,v in self.ids.items()}
        if self.code.DT!=.025 or set(self.code.INLETS)!={'tap','tap_b'}:raise ValueError('wrong water overlay')
        self.rays=self.native('radiometry').WaterRays(self.surfaces)
    def start(self):
        self.state=self.code.Fluid()
        self.pose={}
        self.read()
        self.acoustics=self.native('acoustics')
        self.sound=self.acoustics.Sound()
        self.supported={'cup':True,'jug':True}
        self.meter=self.host.sim.subscribe_contact_report_events(self.contact)
        if self.meter is None:raise RuntimeError('no contacts')
        self.snapshot(self.state.values(self.pose),assisted=[])
    def read(self):
        m=self.code
        for k,path in m.PATHS.items():
            z=self.host.eng.get_rigidbody_transformation(path)
            if not z['ret_val']:raise RuntimeError(path)
            p=np.array(z['position'][:])
            q=np.array(z['rotation'][:])
            A=m.roty(q)
            if k in self.pose:
                op,oq,oA,*_=self.pose[k]
                v=(p-op+(A[:,2]-oA[:,2])*m.C.get(k,0.))/m.DT
                w=m.diff(q,oq)
            else:v=w=m.ZERO
            self.pose[k]=(p,q,A,v,w)
    def contact(self,headers,data):
        for h in headers:
            a,b=h.actor0,h.actor1
            key=self.names.get(a) or self.names.get(b)
            if not key:continue
            for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                c=data[i]
                J=abs(c.impulse[2])
                if self.ids['pad'] in (a,b):
                    load=J/self.code.DT
                    self.pad+=load
                    self.weighted+=load*np.array([c.position[0],c.position[1]])
                    self.pad_xy+=np.array(c.impulse[:2])*(1 if a==self.ids['pad'] else -1)
                if key in ('jug','cup'):self.support[key]+=J
                if abs(self.pose[key][3][2])>.008:self.impact+=J
    def pre(self,dt):
        L=self.state;m=self.code
        self.pad=self.impact=0.
        self.weighted=np.zeros(2)
        self.pad_xy=np.zeros(2)
        self.support={'jug':0.,'cup':0.}
        self.old=self.pose['pad']
        for k in m.R:
            p,q,A,v,w=self.pose[k]
            weight=(L.v[k]+L.lip.get(k,0.))*.001*m.G+L.kick[k]
            if weight>0:self.host.sim.apply_force_at_pos(self.host.sid,self.ids[k],(0.,0.,-weight),tuple(p+A[:,2]*m.C[k]))
        if L.pad>0:
            self.host.sim.apply_force_at_pos(self.host.sid,self.ids['pad'],(0.,0.,-L.pad*.001*m.G),tuple(self.old[0]))
    def post(self,dt):
        self.read()
        L=self.state;m=self.code
        ev=L.update(self.pose,self.pad,tuple(self.weighted))
        if L.wet>0.:
            slip=self.pose['pad'][3][:2]
            impulse=self.pad_xy-m.M['pad']*(slip-self.old[3][:2])
            L.audio['rubbing']=dict(previous_m=self.old[0],before_m_s=self.old[3][:2],
                            slip_m_s=slip,drag_Ns=impulse,work_J=max(0.,float(impulse@slip)),normal_N=self.pad,
                            pressure_m=L.pressure_xy,half_ml=[float(L.wicking[:6].sum()+.5*L.wicking[6].sum()),
                                float(L.wicking[7:].sum()+.5*L.wicking[6].sum())])
        for body,j in self.support.items():
            p=self.pose[body][0]
            if p[2]>m.TOP+.007:self.supported[body]=False
            if not self.supported[body] and j>.001:
                self.supported[body]=True
                rest=(m.M[body]+.001*L.v[body])*m.G*dt
                if j>rest:L.audio['touch'].append([body,p.copy(),j-rest])
        x=self.pose['pad'][0][0] if ev[4] else (.859 if ev[0] else min((d[0][0] for d in L.drops),default=.41))
        return [*ev,self.pose['tap_a'][4][2],self.impact,x],L.audio
    def commit(self):
        self.acoustics.EARS=self.ears()
        events,sources=zip(*self.rows)
        raw,_=self.sound.emit(events,self.tick,sources)
        self.pcm=np.frombuffer(raw,dtype='<i2').reshape(2400,2)
        L=self.state
        self.snapshot(L.values(self.pose),assisted=sorted(self.loads()),temperature_C=L.temp,wall_C=L.wall,
                      inlets_ml=L.outlet_ml,collected_ml=L.collected_ml)
    def paint(self):self.surfaces.sync(self.state,self.pose)
    def surface(self):
        self.ready()
        L=self.state
        out={'/World/Rinse':295.15,'/World/Scullery':295.15}
        for key,path in self.code.PATHS.items():
            out[path]=273.15+L.wall[key]
            if key in L.temp:
                for leaf in ('Water','ContactLine'):out[path+'/'+leaf]=273.15+L.temp[key]
        for device,root in (('tap_a','/World/Rinse/'),('tap_b','/World/Scullery/')):
            for name in ('Round_026','Round_027','Round_028','Wire_029','Round_030','Round_031','Round_032','Tube_033','Tube_034'):
                out[root+name]=273.15+L.wall[device]
        return out
    def water_rays(self,sensor,z,ids,labels,heat):
        # Use the water638 first-interface solver at the calibrated mast sample centres.
        from types import SimpleNamespace
        f,r,u=sensor.optical_axes
        mat=np.eye(4);mat[:3,:3]=np.array([r,u,-f]);mat[3,:3]=self.host.eye
        def unproject(i,j,depth):
            return self.host.eye+(f+sensor.rx[i,j,None]*r-sensor.ry[i,j,None]*u)*depth[i,j,None]
        drops={}
        for idx,path in labels.items():
            if path.startswith('/Top/Flow_'):drops[int(idx)]=('flow',path[10:])
            elif path=='/Top/Beads':drops[int(idx)]=('beads','pad')
        next_id=int(ids.max())+1
        for part,*_ in self.rays.meshes(self.state):
            if part not in drops.values():
                while next_id in drops:next_id+=1
                drops[next_id]=part
        view=SimpleNamespace(droplets=drops,world=[mat],previous=0,fx=sensor.focal,unproject=unproject)
        depth,mask,hits=self.rays.sample(view,self.state,z,ids)
        for idx,(part,k) in drops.items():
            inv=self.state.route if part=='beads' else self.state.drops
            i,j=np.nonzero((mask==idx)&np.isfinite(depth)&(depth>0))
            if not len(i):continue
            parcels=[row for row in inv if part=='beads' or row[4]==k]
            if not parcels:raise RuntimeError('water surface without parcels')
            xyz=unproject(i,j,depth)
            d=2 if part=='beads' else 3
            centers=np.array([p[0][:d] for p in parcels])
            nearest=np.argmin(((xyz[:,None,:d]-centers)**2).sum(axis=2),axis=1)
            temps=np.array([p[3] for p in parcels])
            heat[i,j]=np.rint((temps[nearest]+273.15)*100).astype('<u2')
            records=hits[hits['prim']==idx]
            for q in records:heat.flat[q['pixel']]=round((273.15+inv[q['source']][3])*100)
