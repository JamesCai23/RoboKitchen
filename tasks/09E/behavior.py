"""09E basin601. Private physical station. The mobile robot alone issues actuator targets."""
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
                if not (a.startswith('/World/robot_') or b.startswith('/World/robot_')):continue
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
    overlay=payload
    if 'task' in sys.modules and Path(sys.modules['task'].__file__).parent!=overlay/'task':
        raise RuntimeError('conflicting 09E task package')
    sys.path.insert(0,str(overlay))
    def effective(mod):
        m=importlib.import_module('task.'+mod)
        if Path(m.__file__).parent!=overlay/'task':raise RuntimeError('09E overlay drift')
        return m
    return effective

class Adapter:
    substeps=1
    steps_per_tick=3

    def __init__(self,host):
        self.host=host
        if host.task!='09E':raise RuntimeError('wrong station')
        self.load=native(host)
        self.code=self.load('cloth')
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
        if self.state is not None:raise RuntimeError('repeated attach')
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

    def install(self):
        c=self.code.plant
        s=self.host.stage
        self.load('wave_native').prepare(Path(self.host.root))
        self.load('geometry').open_pot(s)
        c.setup(s)
        self.paths=[c.PATHS[k] for k in c.DYNAMIC]+['/World/Mix']
        self.spatial_paths=('/Service/BasinWater','/Service/WetCounter','/Service/Vapour')
        self.sensors=self.load('sensors')
        self.sound=self.code.Sound()
        # Compute the original seeded quadrature from the loaded convex
        # geometry. No respawn, duplicate random perturbation or mass edit.
        from scipy.spatial import ConvexHull
        from scipy.stats import qmc
        mass,vol,height,quadrature,areas=[],[],[],[],[]
        for j,n in enumerate(c.NAMES[8:]):
            body=s.GetPrimAtPath(c.PATHS[n])
            v=np.array(UsdGeom.Mesh(body.GetChild('Cut')).GetPointsAttr().Get(),dtype=float)
            hull=ConvexHull(v)
            samples=qmc.Sobol(d=4,scramble=True,seed=c.SEED*17+j).random_base2(6)
            origin=v.mean(0)
            tri=v[hull.simplices]
            tetra=np.abs(np.einsum('ni,ni->n',tri[:,0]-origin,np.cross(tri[:,1]-origin,tri[:,2]-origin)))/6.
            cumulative=np.cumsum(tetra)
            indices=np.searchsorted(cumulative,samples[:,0]*cumulative[-1])
            borders=np.sort(samples[:,1:],axis=1)
            weight=np.diff(np.column_stack((np.zeros(len(samples)),borders,np.ones(len(samples)))),axis=1)
            quadrature.append(weight[:,:1]*origin+np.einsum('ni,nij->nj',weight[:,1:],tri[indices]))
            areas.append(float(hull.area))
            mass.append(P.MassAPI(body).GetMassAttr().Get())
            vol.append(float(hull.volume))
            height.append(float(np.ptp(v[:,2])))
        self.props=tuple(np.array(v) for v in (mass,vol,height,quadrature,areas))

    def attach(self):
        h=self.host
        self.meter=self.code.plant.Contacts(h.sim)
        self.state=self.code.Plant(h.stage,h.sid,h.sim,h.eng,self.meter,self.props)

    def passive(self,i,dt):
        if self.state.valve_target is not None or self.state.press:raise RuntimeError('scripted valve or wipe')
        self.state.pre(None)
        if self.state.valve_load is not None:raise RuntimeError('external valve load')
        if any(r[1] not in {'broth weight','food reaction','adhering stock','fluid traction','wet cloth weight','rinse impact','liquid landing',
                           'fluid wall shear','cup immersion','cup reaction'}
               for r in self.state.loads):
            raise RuntimeError('unexpected external load')

    def advance(self,dt):
        # The selected native solver owns each 1/60 s interval. It splits
        # thin-wall contacts into real simulate/fetch pairs if necessary.
        if not self.pending or not math.isclose(dt,self.code.H):raise RuntimeError('soup step mismatch')
        self.state.advance()

    def observe(self,i,dt):
        row=self.state.post()
        if row['step']!=self.n:raise RuntimeError('soup substeps missing')
        return row

    def project(self):
        L=self.state
        v=L.values()
        paths=[self.code.PATHS[n] for n in self.code.plant.NAMES[8:]]
        J=sum(math.hypot(*r['impulse_Ns']) for r in self.contacts
              if any(p.startswith(tuple(paths)) for p in r['pair']))
        v['hand_food_N']=max(v['hand_food_N'],J/.05)
        values=[None]*24
        steady=[]
        support=None
        if self.rows:
            support=min(s['support_N'][b] for b in 'abc' for s in self.rows)
            forces=[]
            for s in self.rows:
                f={idx-3:a[2] for idx,label,_,a in s['loads'] if label=='fluid traction'}
                if not set(f).issubset(range(24)):raise RuntimeError('unidentified traction')
                forces.append(f)
                if (s['zone']==L.zone.tolist() and s['rest_normal_Ns']>0 and v['hand_food_N']==0
                    and min(s['immersed'])>0 and s['pad_support_N']>0 and support>0 and not self.assist):
                    steady.append(s['step'])
            values=[min(f.get(i,0.) for f in forces) for i in range(24)]
            if len(steady)!=3:support=0.
        zones={-1:'-',0:'pot',1:'ladle',2:'bowl_a',3:'bowl_b',4:'bowl_c'}
        items={str(i):dict(kind='carrot' if i<12 else 'potato',origin='pot',
                           zone=zones[int(z)],support_N=values[i]) for i,z in enumerate(L.zone)}
        return dict(values=v,items=items,rest_contact=bool(L.rest_impulse>0),support_N=support,
              unassisted_substeps=steady,body_pose=L.pose,temperature_C=L.T,
              zone=L.zone,food_C=L.foodT,core_C=L.coreT,wall_C=L.wall,
              native_contact_substeps=[s['native_contact_substeps'] for s in self.rows])

    def surface(self):
        self.ready()
        L=self.state
        c=self.code.plant
        obj=('pot','ladle','a','b','c')
        T={c.PATHS[n]:273.15+L.wall[i] for i,n in enumerate(obj)}
        T.update({c.PATHS[n]+'/Broth':273.15+L.T[i] for i,n in enumerate(obj)})
        T.update({c.PATHS[n]:273.15+L.foodT[i] for i,n in enumerate(c.NAMES[8:])})
        T[c.PATHS['pad']]=273.15+L.padT
        T[c.PATHS['basin']]=273.15+L.bath.wall_C
        for name in ('WoodCore','Chestnut'):T[c.PATHS['ladle']+'/'+name]=273.15+L.handleT
        self.spatial_paths=('/Service/BasinWater','/Service/Vapour')
        if L.counter.surface is not None:self.spatial_paths+=('/Service/WetCounter',)
        for name in self.spatial_paths:T[name]=273.15+c.ROOM
        return T

    def surface_at(self,path,xyz):
        self.ready()
        L=self.state
        if path=='/Service/BasinWater':return 273.15+L.bath.temperature(xyz[:,:2])
        if path=='/Service/WetCounter':return 273.15+L.counter.temperature(xyz[:,:2])
        if path=='/Service/Vapour':return 273.15+np.interp(xyz[:,2]-L.levels[0],L.steam.heights,L.steam.temperature)
        raise KeyError(path)

    def publish(self):self.state.publish()
    def listen(self):
        self.sensors.EARS=self.ears[-1]
        return self.sound.block(self.rows)
    def release(self):self.meter.subscription=None
