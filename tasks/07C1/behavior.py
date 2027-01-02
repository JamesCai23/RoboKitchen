"""Trusted 07C1 robot instrument. Only the host may advance its PhysX scene."""
from pathlib import Path
import importlib.util
import json
import math
import sys
import numpy as np

# The common host loads a module by filename. Isolate crepe117's originally
# unqualified imports from other tasks, scene and benchmark modules.
HERE=Path(__file__).resolve().parent
PKG='_rk07c1_robot643'
if PKG not in sys.modules:
    spec=importlib.util.spec_from_file_location(PKG,HERE/'crepe/__init__.py',
              submodule_search_locations=[str(HERE/'crepe')])
    package=importlib.util.module_from_spec(spec)
    sys.modules[PKG]=package
    spec.loader.exec_module(package)
if Path(sys.modules[PKG].__file__).resolve().parent!=HERE/'crepe':
    raise RuntimeError('Another 07C1 implementation is active')
from _rk07c1_robot643 import kernel
from _rk07c1_robot643.process import Process
from _rk07c1_robot643.audio import Microphones,ears,sites
from _rk07c1_robot643.design import AMBIENT, HEIGHT, LOTS, HOB, BOWL, BOWL_TARE, SCALE_K, DT

FINGERS={f'robot_{side}_link{i}':(side,i) for i in (7,8) for side in ('fl','fr')}

def _primitive(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def _frozen(x):
    # Solver arrays and mutable inventory tables must not rewrite past records.
    return json.loads(json.dumps(x,default=_primitive,allow_nan=False))

def _xyzw(eng,path):
    v=eng.get_rigidbody_transformation(path)
    if not v.get('ret_val'):raise RuntimeError('No rigid pose for '+path)
    a=v['rotation']
    return tuple(float(a[i]) for i in range(4))

def _dial(eng,name,span):
    x,y,z,w=_xyzw(eng,'/World/'+name)
    # The authored FieldNear joint is a positive Z hinge. Ignore numerical
    # chatter at its physical stop just as RoomDevices.position does.
    radians=math.atan2(2*(x*y+w*z),1-2*(y*y+z*z))
    u=max(0.,min(1.,math.degrees(radians)/span))
    return (u if u>=.045 else 0.),radians

class Adapter:
    substeps=2
    def __init__(self,host):
        self.host=host
        self.phase='new'
        self.n=self.tick=0
        self.pending=False
        self.subscription=None
        self._pcm=None
        self._angles={}
        self._press=0.
        self._grip=False
        self._impulses=[]
        self._block=[]
        self._paths={}
        self._actor_pairs={}
        self._visual_tick=-1
        self._temperatures={}
        self._ray_tables={}
        self._contact_error=None
        self._surface_handles=None

    def install(self):
        if self.phase!='new':raise RuntimeError('07C1 requires a clean stage')
        from _rk07c1_robot643.kitchen import Kitchen
        from _rk07c1_robot643.handles import setup
        h=self.host
        self._payload=Path(h.payload)
        lots=json.loads((self._payload/'amounts.json').read_text())
        if (lots['id']!='07C1' or lots['egg_edible_piece_masses']!=[55.8,58.2]
                or lots['plain_flour']!=100 or lots['milk']['ml']!=300):
            raise ValueError('Not the selected 07C1 batch')
        kernel.bind(self._payload)
        self.k=Kitchen(h)
        self._dials=setup(self.k,Path(h.room))
        self.m=Process(self.k.bodies)
        scene=json.loads((Path(h.room)/'interaction.json').read_text())
        fields=scene['burners']
        offset=HOB-np.asarray(fields[0]['center'])
        self.m.fields=[(np.asarray(z['center'])+offset,1330.*z['watts']/fields[0]['watts']) for z in fields]
        self._mic=Microphones()
        self.k.visual(self.m)
        self.subscription=h.sim.subscribe_contact_report_events(self._observe_contacts)
        # This host has no consumer of ArmKitchen's generic hit accumulator.
        # Leave all PhysX report thresholds and colliders in place. Only
        # release that duplicate Python observer for the independent room.
        if (getattr(h,'independent',False) and getattr(h,'task',None)=='07C1'
                and getattr(h,'food',None) is None and getattr(h,'microphone',None) is None
                and getattr(h,'on_demand_visuals',False)
                and getattr(h,'subscription',None) is not None):
            h.subscription=None
        self.phase='installed'

    def start(self):
        if self.phase!='installed':raise RuntimeError('07C1 already started or not installed')
        for body in self.m.b.values():body.read(1/120)
        self._settings()
        if self.m.dial or self.m.second_dial:
            raise RuntimeError('Live induction field at reset')
        self._scale()
        self._mic.reset_pose(self.host,self.m)
        self._publish()
        self.phase='started'

    def _settings(self):
        values={name:_dial(self.host.eng,name,span)for name,span in self._dials}
        self._angles={name:v[1]for name,v in values.items()}
        self.m.dial=values['FieldNear'][0]
        self.m.second_dial=values['FieldFar'][0]

    def _classify(self,a,b):
        # PhysX identifiers are interned paths. Cache routing only, scoped to
        # one stage and one actor ordering. Never retain impulse magnitudes.
        from pxr import PhysicsSchemaTools
        for actor in (a,b):
            if actor not in self._paths:
                self._paths[actor]=str(PhysicsSchemaTools.intToSdfPath(actor))
        p,q=self._paths[a],self._paths[b]
        if {p,q}=={'/World/Recipe/Pan','/World/Recipe/Paper'}:
            return 'paper'
        sign=-1.
        if q.startswith('/World/robot_'):p,q,sign=q,p,1.
        if not p.startswith('/World/robot_'):return
        if not (q.startswith('/World/Recipe/') or q in ('/World/FieldNear','/World/FieldFar')):return
        return p.rsplit('/',1)[-1],q.rsplit('/',1)[-1],sign

    def _observe_contacts(self,headers,data):
        if not self.pending:return
        try:
            cache=self._actor_pairs
            for h in headers:
                n=h.num_contact_data
                if not n:continue
                pair=h.actor0,h.actor1
                if pair not in cache:cache[pair]=self._classify(*pair)
                route=cache[pair]
                if route is None:continue
                start=h.contact_data_offset
                if route=='paper':
                    for i in range(start,start+n):
                        j=data[i].impulse
                        self._paper_pan.append((float(j[0]),float(j[1]),float(j[2])))
                    continue
                p,q,sign=route
                for i in range(start,start+n):
                    c=data[i]
                    j=c.impulse
                    impulse=(sign*float(j[0]),sign*float(j[1]),sign*float(j[2]))
                    if sum(x*x for x in impulse)<=0:continue
                    pos=c.position
                    point=(float(pos[0]),float(pos[1]),float(pos[2]))
                    self._impulses.append((p,q,impulse,point))
        except Exception as exc:self._contact_error=exc

    def _compressions(self,dt):
        # Only a simultaneous two-finger squeeze on opposite sides of a
        # specific handle counts. Project native impulses onto its jaw axis.
        forces={}
        self._block.append(self._impulses)
        for b in self.m.b.values():
            b.lastforce.fill(0.)
            b.lasttorque=b.work=0.
        if not self._impulses:
            # All hand accumulators were reset above. Paper may still
            # contact the pan and must use this substep's actual impulses.
            self.m.signal['touch_Ns']=0.
            pan=self.m.b['Pan']
            self.m.paper_pan_N=sum(abs(math.sin(pan.a)*j[0]+math.cos(pan.a)*j[2]) for j in self._paper_pan)/dt
            self._press=0.
            self._grip=self.m.vacuum=False
            return
        impact=0.
        center=np.zeros(3)
        for link,key,J,pos in self._impulses:
            norm=math.sqrt(sum(j*j for j in J))
            impact+=norm
            center+=norm*np.array(pos)
            b=self.m.b.get(key)
            if b is None:continue
            f=np.asarray(J)/dt
            b.lastforce+=f
            d=np.asarray(pos)-b.p
            b.lasttorque+=d[2]*f[0]-d[0]*f[2]
        if impact:self.m.touch_point=center/impact
        self.m.signal['touch_Ns']=impact
        for b in self.m.b.values():
            b.work=float(dt*(b.lastforce@b.v+b.lasttorque*b.w))
        # PhysX already applied all impulses. These are observer values,
        # never re-applied as additional hand commands.
        pan=self.m.b['Pan']
        self.m.paper_pan_N=sum(abs(math.sin(pan.a)*j[0]+math.cos(pan.a)*j[2]) for j in self._paper_pan)/dt
        for link,name,J,pos in self._impulses:
            if link not in FINGERS or name not in ('Eggs','Turner'):continue
            side,finger=FINGERS[link]
            body=self.m.b[name]
            x,y,z=np.asarray(pos)-body.p
            sn,cs=math.sin(body.a),math.cos(body.a)
            local_x,local_z=cs*x-sn*z,sn*x+cs*z
            if name=='Eggs':
                if not (.076<=local_z<=.108 and abs(y)<.026 and .013<=abs(local_x)<=.025):continue
                axis=local_x
                load=abs(cs*J[0]-sn*J[2])/dt
            else:
                if not (-.299<=local_x<=-.175 and .011<local_z<.051 and abs(y)>.004):continue
                axis=y
                load=abs(J[1])/dt
            key=(name,side,finger,axis>0)
            forces[key]=forces.get(key,0.)+load
        def opposed(name):
            return max(min(forces.get((name,hand,7,left),0.),forces.get((name,hand,8,not left),0.))
                       for hand in ('fl','fr') for left in (True,False))
        # The paired shell mechanism splits the measured load across two eggs.
        self._press=opposed('Eggs')*.5
        self._grip=opposed('Turner')>0.
        self.m.vacuum=self._grip

    def before(self,dt):
        if self.phase!='started' or self.pending or self.n>=6 or abs(dt-1/120)>1e-9:
            raise RuntimeError('Expected exactly six sequential 120 Hz contact steps per control')
        if not self.n:
            self._block=[]
            self.m.taps=[]
            self._poses=[]
            self._signals=[]
        self._impulses=[]
        self._paper_pan=[]
        self._settings()
        self.m.shell_force=self._press
        self.m.before(dt)
        self.pending=True

    def after(self,dt):
        if not self.pending or abs(dt-1/120)>1e-9:raise RuntimeError('Unpaired PhysX fetch')
        self.pending=False
        if self._contact_error is not None:raise RuntimeError('Contact stream failed')from self._contact_error
        for body in self.m.b.values():body.read(dt)
        self._compressions(dt)
        self.m.after(dt)
        self._poses.append((ears(self.host),sites(self.m)))
        self._signals.append(dict(self.m.signal))
        self.n+=1

    def _scale(self):
        m=self.m
        m.scale_n=max(0.,SCALE_K*(BOWL[2]-m.b['Bowl'].p[2]))
        m.scale=(m.scale_n/9.81-BOWL_TARE)*1000

    def finish_tick(self):
        if self.pending or self.n!=6:raise RuntimeError('Incomplete 07C1 control')
        m=self.m
        m.from_pan=m.sheet.thermal(DT,m.pan_temp)
        m.pan_temp-=m.from_pan*DT/(.52*790)
        # The thermal source is integrated once for this whole control.
        current=m.sheet.sizzle*float(np.mean(m.sheet.supports==1)) if m.sheet.sizzle else m.sheet.sizzle
        for row in self._signals:row['sizzle']=current
        self._pcm=self._mic.block(self._signals,m.taps,self.tick*DT,self._poses)
        if self._pcm.shape!=(2400,2) or self._pcm.dtype!=np.int16:raise RuntimeError('PCM block shape')
        self.tick+=1
        self.n=0
        if abs(m.t-self.tick/20)>1e-6:raise RuntimeError('07C1 material clock drift')
        self._scale()
        # Include all robot contact impulses over the completed 50 ms in
        # external. An untouched/released state has no robot support forces.
        m.act={}
        for group in self._block:
            for link,body,J,point in group:
                key=link+'/'+body
                m.act[key]=m.act.get(key,0.)+math.sqrt(sum(x*x for x in J))/DT
        self._settings()
        if not getattr(self.host,'on_demand_visuals',False):
            self._publish()

    def sync_display(self):
        if self._visual_tick!=self.tick:
            self._publish()

    def _publish(self):
        self.k.visual(self.m)
        self._visual_tick=self.tick
        self._temperatures={}
        self._ray_tables.clear()

    def measure(self):
        if self.phase!='started' or self.n or self.pending:raise RuntimeError('Partial 07C1 observation')
        obs=self.m.observation()
        obs.update(tick_complete=self.tick,physics_substeps=(6 if self.tick else 0),
                   field_angles_rad=self._angles,grip_input_N=self._press,
                   robot_contacts=self._block,substep_s=1/120,mast_ears_m=self._mic.last_ears,
                   vessel_pose={k:[*v.p,v.a]for k,v in self.m.b.items()})
        return {'physical':_frozen(obs)}

    spatial_paths = ('/World/Recipe/Plate/Glaze','/World/Recipe/Face0','/World/Recipe/Face1','/World/Recipe/SetEdge')

    def surface(self):
        if self._visual_tick!=self.tick or self.pending or self.n:raise RuntimeError('Stale mesh')
        if self._temperatures:return dict(self._temperatures)
        from pxr import Usd,UsdGeom
        m=self.m
        self._temperatures.update({body.path:AMBIENT+273.15 for body in m.b.values()})
        for label,deg in (('Pan',m.pan_temp),('Paper',m.temp_paper),('Turner',m.temp_blade)):
            self._temperatures[m.b[label].path]=float(deg+273.15)
        # The task owns visibility for these meshes. Only rigid transforms
        # change outside its display code. Read authored visibility at bind
        # time and override with this exposure's actual per-mesh visibility.
        variant=len(self.k.faces)
        if self._surface_handles is None or self._surface_handles[0]!=variant:
            entries=[]
            for prim in Usd.PrimRange(self.host.stage.GetPrimAtPath('/World/Recipe')):
                if not prim.IsA(UsdGeom.Gprim):continue
                path=str(prim.GetPath())
                available=UsdGeom.Imageable(prim).GetVisibilityAttr().Get()!='invisible'
                index=0
                if '/Pan/' in path and '/StayCool' not in path:index=1
                elif '/Turner/' in path:index=2
                elif '/Paper/' in path:index=3
                elif '/Plate/' in path:index=4
                elif '/Face' in path:index=5+int(path.rsplit('/Face',1)[1])
                elif '/SetEdge' in path:index=7
                entries.append((path,available,index))
            self._surface_handles=(variant,entries)
        temperatures=[AMBIENT,m.pan_temp,m.temp_blade,m.temp_paper,
                      float(np.average(m.sheet.plate.T[0],weights=m.sheet.plate.area))]
        if variant:
            temperatures.extend(float(np.mean(s[3])) for s in self.k.skin)
            temperatures.append(float(np.mean([s[3].ravel()[self.k.edgeidx] for s in self.k.skin])))
        kelvin=[float(t+273.15) for t in temperatures]
        visible=self.k.display.visibility.get
        self._temperatures.update({path:kelvin[i] for path,default,i in self._surface_handles[1]
                                   if visible(path,default)})
        return dict(self._temperatures)

    def surface_at(self,path,world_m):
        """Optional per-ray Kelvin sampler for the host's registered native depth."""
        from _rk07c1_robot643.design import PLATE
        points=np.asarray(world_m,dtype=float)
        if points.ndim!=2 or points.shape[1]!=3:raise ValueError('Expected N x 3 world points')
        if self._visual_tick!=self.tick or self.n or self.pending:raise RuntimeError('Stale thermal rays')
        if not self._temperatures:self.surface()
        table=self._temperatures
        if path not in table:raise KeyError(path)
        if path=='/World/Recipe/Plate/Glaze':
            glaze=self.m.sheet.plate
            rings=glaze.rings(np.linalg.norm(points[:,:2]-PLATE[:2],axis=1))
            return 273.15+glaze.T[0,rings]
        if path in ('/World/Recipe/Face0','/World/Recipe/Face1','/World/Recipe/SetEdge'):
            if path not in self._ray_tables:
                from scipy.spatial import cKDTree
                if path.endswith('SetEdge'):
                    nodes=np.vstack([s[0].reshape(-1,3)[self.k.edgeidx]for s in self.k.skin])
                    field=np.hstack([s[3].ravel()[self.k.edgeidx]for s in self.k.skin])
                else:
                    skin=self.k.skin[int(path[-1])]
                    nodes,field=skin[0].reshape(-1,3),skin[3].ravel()
                self._ray_tables[path]=(cKDTree(nodes,balanced_tree=False,compact_nodes=False,leafsize=24),field)
            tree,field=self._ray_tables[path]
            dist,idx=tree.query(points)
            return np.where(dist<.012,field[idx]+273.15,np.nan)
        return np.full(len(points),table[path])

    def audio(self):
        if self._pcm is None:raise RuntimeError('Reset has no preceding audio interval')
        return self._pcm.copy()

    def close(self):
        self.subscription=None
        self.phase='closed'
