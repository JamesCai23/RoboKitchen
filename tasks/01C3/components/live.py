"""Single-stage contact host. No route, grip constraints, phase logic or demo forces."""
import json,math
from pathlib import Path
from collections import defaultdict,deque
import numpy as np
from pxr import Usd,UsdPhysics as P
from scipy.spatial.transform import Rotation
from _rk_selected_01C3.sound import Ears
from _rk_selected_01C3.physics import Kitchen,DT,FRICTION
from . import rig,transport,display,contact,compact
from .instruments import Instrument
from .dorsal import Hooks

ZERO=np.zeros(3)

class Stereo(Ears):
    """Original contact, steam and slip oscillators at the actual moving mast."""
    def __init__(self,seed):
        super().__init__(seed)
        self.tail=np.zeros((14400,2))
        self.onset=0
    def spatial(self,wave,x_m,onset=0):
        src=self.src
        d=np.linalg.norm(self.lr-src,axis=1)
        side=float(np.clip((src-self.lr.mean(0))@self.left/max(.01,d.mean()),-1,1))
        self.gain=np.sqrt(.5+np.array([.36,-.36])*side)/np.maximum(.62,d)
        self.delays=np.rint(d*(48000/343.)).astype(int)
        for e in range(2):
            ix=int(max(onset,self.onset)+self.delays[e])
            if ix+len(wave)>len(self.tail):
                self.tail=np.pad(self.tail,((0,ix+len(wave)-len(self.tail)),(0,0)))
            self.tail[ix:ix+len(wave),e]+=wave*self.gain[e]
    def steam(self,kg,x):
        if self.sources is None:
            self.sources=deque(list(self.locations[self.loss>0])+[self.pan])
        self.src=self.sources.popleft()
        self.lr=self.end_pose
        self.onset=0
        event=super().steam(kg,x)
        if event:
            pan=float(np.clip(x/1.2,-1,1))
            first=event['first_pcm'][0]-int(round(14*(1+pan)))
            peak=event['peak_before_sum_pcm'][0]/math.sqrt(.5-.41*pan)
            event.update(first_pcm=(first+self.delays).tolist(),peak_before_sum_pcm=(peak*self.gain).tolist())
        return event


class ContactAudio:
    """One 50 ms block, retaining event order, source and measured mast pose."""
    def __init__(self,ears):
        self.ears=ears
        self.events=[]
        self.steam_inputs=[]
    def capture(self,kind,args):
        q=self.ears
        self.events.append((kind,args,q.src.copy(),q.onset,q.lr.copy()))
    def impact(self,*args):self.capture(True,args)
    def friction(self,*args):self.capture(False,args)
    def render(self):
        # The simulation never publishes audio or starts another control
        # until this block finishes. Only this call owns RNG and PCM tail.
        e=self.ears
        for impact,args,src,onset,lr in self.events:
            e.src,e.onset,e.lr=src,onset,lr
            (e.impact if impact else e.friction)(*args)
        sources={}
        for name,kg,x in self.steam_inputs:
            item=e.steam(kg,x)
            if item is not None:sources[name]=item
        return e.read(),sources,self.loss,self.steam_inputs[-1][1]

class Cook(Kitchen):
    def contact(self,c,*a):
        self.ears.src=np.asarray(c.xyz_m)
        self.ears.onset=round(48000*c.offset_s)
        self.ears.lr=self.microphones[min(len(self.microphones)-1,int(c.offset_s*240+.0001))]
        super().contact(c,*a)
    def flow(self,s):
        self.ears.src=np.asarray(s.xyz_m)
        self.ears.onset=0
        self.ears.lr=self.microphones[-1]
        super().flow(s)
    def heat(self,*a):
        lost=super().heat(*a)
        self.ears.loss+=lost
        return lost

def project(raw):
    """Return a force-time weighted point, velocity and direction per host contact.
    Opposing normals use the stronger support in case of exact cancellation.
    """
    w=raw[0]
    n=raw[4:7]
    mag=math.sqrt(n@n)
    return tuple(raw[1:4]/w),tuple(n/mag if mag>1e-15 else raw[12:15])

class Service:
    def __init__(self,h,food):
        self.h,self.stage,self.food=h,h.stage,food
        base=Path(h.payload)
        self.amounts=json.loads((base/'amounts.json').read_text())['lots']
        self.records=json.loads((base/'task/bodies.json').read_text())
        if len(food.IDS)!=14 or self.amounts['shrimp']['issued']!=14:raise ValueError('wrong batch')
        self.k=k=Cook()
        k.ears=Stereo(food.SEED)
        for key in ('board','wash_bowl','mix_bowl','paper','sieve','sifter'):
            k.fixed_C[key]=21.;k.fixed_capacity[key]=380 if 'bowl' in key else 140
            k.fixed_Q[key]=0.
        self.paths=[];self.keys={};self.names={};self.fields=set()
        self.xyz=np.zeros((14,6,3));self.rot=np.zeros((14,6,3,3))
        self.vel=np.zeros_like(self.xyz)
        self.pan=np.array([-1.421,-.623,.980])
        self.low_watts=690. # selected route's measured low setting, after coupling
        self.n=0;self.pending=False;self.running=False;self.pcm=None
        self.obs_error=None;self.actors={};self.pairs={};self.loads={};self.combined=False
        self.mince_kg=0.;self.germ_removed=False
        self.instrument=Instrument(self)
        self.audio_job=None
        self.visible=-1;self.kelvin={};self.rays={}
        self.waste={}
        self.streams=[];self.in_air=[];self.serial=0;self.fall=[]
        self.anchored={};self.pinned={};self.receipts=[]
        self.chip_last=set()
        self.energy=0.
        self.robot_food_N=0.
        self.diagnostic={}
        self.batch=None;self.view=None;self.check_batch=0
    def build(self,X):
        compact.bind(self)
        rig.install(self,X)
        for p in self.stage.GetPrimAtPath('/World').GetChildren():
            if p.GetName().startswith('robot_') and p.HasAPI(P.RigidBodyAPI):
                name=p.GetName()
                self.keys[name]=len(self.paths)
                self.paths.append(str(p.GetPath()))
                self.names[str(p.GetPath())]=name
        self.idx=np.asarray([self.keys[n] for n in self.links]).reshape(14,6)
        self.bare=np.array([self.asset_masses[n].Get() for n in self.links]).reshape(14,6)
        self.scale=np.ones(14)
        self.v=np.zeros((len(self.paths),3));self.w=np.zeros_like(self.v)
        self.frame=np.empty((len(self.paths),3,3));self.pos=self.v.copy()
        self.counter=self.stage.GetPrimAtPath('/World/range')
        get=lambda name:float(self.counter.GetAttribute('thermal:'+name).Get())
        self.max_power=get('maxPowerW')*get('transfer')
        self.ignition=get('ignitionDegrees');self.full=get('fullScaleDegrees')
        self.vessel={key:self.asset_masses[key].Get() for key in self.cups}
        self.skipped=set()
        self.broken=set()
        self.rest_mass={key:self.asset_masses[key].Get() for key in ('sieve','mix_bowl')}
        triang=[]
        for i,row in enumerate(self.skin):
            part,xyz=row[0][:2]
            for j in range(6):
                chosen=xyz[part.station==j]
                triang.append(chosen)
        self.touch=np.zeros((14,6,max(map(len,triang)),3))
        for n,points in enumerate(triang):
            i,j=divmod(n,6)
            self.touch[i,j]=points[0]
            self.touch[i,j,:len(points)]=points
        self.hooks=Hooks(self)
        display.install(self)
    def base(self):
        p,r=self.h.base_pose()
        center=np.asarray(p)+r@np.array([.16,-.042,1.64])
        self.k.ears.left=r[:,1]
        return center+np.array([[.085],[-.085]])*r[:,1]
    def open_batch(self):
        if not hasattr(self.h,'sid'):return
        try:
            import omni.physics.tensors as api
            v=api.create_simulation_view("numpy",stage_id=self.h.sid)
            b=v.create_rigid_body_view(self.paths)
            found=b.prim_paths
            keys={key:i for i,key in enumerate(found)}
            if len(keys)!=len(found):raise RuntimeError('non-unique paths in rigid view')
            self.order=np.asarray([keys[k] for k in self.paths],dtype=np.intp)
            self.view,self.batch=v,b
            self.check_batch=13  # t=0 and each substep of the first control
        except Exception as exc:
            print('01C3 per-body reads',str(exc),flush=True)
    def sample(self,dt):
        if self.batch is not None:
            try:
                if self.skipped or not self.view.is_valid:raise RuntimeError('rigid topology changed')
                raw=np.asarray(self.batch.get_transforms()[self.order],float)
                if self.check_batch:
                    p,q=self.single()
                    if not np.array_equal(raw[:,:3],p) or not np.array_equal(raw[:,3:],q):
                        raise RuntimeError('non-identical SDK rigid transforms')
                    self.check_batch-=1
                    if not self.check_batch:print('01C3 validated rigid view',len(self.paths),flush=True)
                self.ingest(raw[:,:3],Rotation.from_quat(raw[:,3:]).as_matrix(),dt)
                return
            except Exception as exc:
                print('01C3 per-body fallback',str(exc),flush=True)
                self.batch=self.view=None
        p,q=self.single()
        self.ingest(p,Rotation.from_quat(q).as_matrix(),dt)
    def single(self):
        raw=[]
        for path in self.paths:
            if path in self.skipped:
                raw.append((self.pos[len(raw)],[0.,0.,0.,1.]));continue
            data=self.h.eng.get_rigidbody_transformation(path)
            if not data.get('ret_val'):raise RuntimeError('Unattached rigid '+path)
            po,q=data['position'],data['rotation']
            raw.append(((po[0],po[1],po[2]),(q[0],q[1],q[2],q[3])))
        p=np.asarray([a[0] for a in raw],float)
        return p,np.asarray([a[1] for a in raw],float)
    def ingest(self,p,r,dt):
        if dt:
            self.v[:]=(p-self.pos)/dt
            dr=r@self.frame.transpose(0,2,1)
            self.w[:,0]=dr[:,2,1]-dr[:,1,2]
            self.w[:,1]=dr[:,0,2]-dr[:,2,0]
            self.w[:,2]=dr[:,1,0]-dr[:,0,1]
            self.w*=.5/dt
        self.pos[:]=p;self.frame[:]=r
        self.xyz[:]=p[self.idx];self.rot[:]=r[self.idx];self.vel[:]=self.v[self.idx]
        if not np.isfinite(p).all():raise RuntimeError('nonfinite pose')
    def at(self,key):
        j=self.keys[key]
        return self.pos[j],self.frame[j]
    def velocity(self,key):
        return self.v[self.keys[key]] if key in self.keys else ZERO
    def point_velocity(self,key,x):
        if key not in self.keys:return ZERO
        j=self.keys[key]
        a,b,c=self.w[j];i,l,m=x-self.pos[j]
        return self.v[j]+(b*m-c*l,c*i-a*m,a*l-b*i)
    def angle(self,key):
        base,axis,limit=self.dials[key]
        r=base.T@self.at(key)[1]
        a=(axis+1)%3;b=(axis+2)%3
        return float(np.clip(math.degrees(math.atan2(r[b,a],r[a,a])), -limit, limit))
    def in_mix(self):
        return transport.occupancy(self,'mix_bowl',.121,.094)
    def power(self):
        d=self.angle('dial_2')
        return self.max_power*d/self.full if d>=self.ignition else 0.
    def events(self,headers,data):
        try:
            if self.reports is None:contact.events(self,headers,data)
            else:compact.collect(self,headers,data)
        except Exception as exc:self.obs_error=exc
    def reduce(self,dt):
        if self.reports is None:
            self.point_count=len(self.pending_hits)
            contact.reduce(self,dt)
        else:compact.reduce(self,dt)
    def contacts(self):
        forces=defaultdict(float);contacts=[]
        for (a,b,station,face,tool),v in self.loads.items():
            point,normal=project(v)
            f=v[0]/DT
            forces[a,b]+=max(0.,float(v[11])/DT) if a=='plate' else f
            slip=v[8]/v[0];approach=v[9]/v[0]
            sep=0.
            if a=='pick_lip' and b in self.food.IDS:
                self.hooks.touch(tool,b,station,np.asarray(point),f)
            c=self.food.Contact(a,b,point,f,slip,approach,v[7]/DT,station,face,normal,sep,v[10])
            contacts.append(c)
            if b in self.chips:
                transport.cut(self,c)
        self.hooks.integrate()
        return contacts,forces
    def start(self):
        if self.running or self.h.tick:raise RuntimeError('requires time zero')
        self.open_batch()
        self.force_view=None;self.force_plan=None
        if self.view is not None and self.pull:
            try:
                from pxr import PhysicsSchemaTools as T
                # Match targets first in the SDK-reported order. Both body
                # roles remain distinct for contacts between garlic lobes.
                targets=list(self.paths)
                filters=['/World/room/panel_0688','/World/room/panel_0690','/World/Meal/light_board/surface',
                         '/World/room/panel_0002','/World/room/panel_0692','/World/board']
                filters.extend(s for s in targets if '/PrawnRig/lobe_' in s)
                tv=self.view.create_rigid_contact_view(targets,[filters]*len(targets),8192)
                if tv.filter_count==len(filters) and tv.sensor_count==len(targets) and set(tv.sensor_paths)==set(targets):
                    self.force_keys={(T.sdfPathToInt(s),T.sdfPathToInt(p)):i*len(filters)+j for i,s in enumerate(tv.sensor_paths) for j,p in enumerate(filters)}
                    self.force_view=tv
                    print('01C3 force mask direct SDK',len(targets),flush=True)
            except (AttributeError,RuntimeError,TypeError,ValueError) as exc:
                print('01C3 no mask',exc,flush=True)
        import os
        self.trace648=os.getenv('VERIFY648')=='1'
        self.mask_hits=0;self.mask_fallback=0
        self.sample(None)
        if self.power()>0:raise RuntimeError('burner live at reset')
        self.instrument.articulation(self)
        self.running=True
        self.sync()
    def before(self,dt):
        if not self.running or self.pending or self.n>=12 or abs(dt-1/240)>1e-9:
            raise RuntimeError('expected 12 ordered PhysX steps per control')
        if not self.n:
            self.loads={};self.robot_food_N=0.;self.mixed_work=0.;self.fork_z=np.zeros(14)
            self.average_watts=0.;self.pan_at_start=self.k.pan_C;self.k.microphones=[]
            self.streams=[]
        if self.audio_job is not None:raise RuntimeError("missing same-tick audio barrier")
        self.hooks.passive(dt)
        compact.begin(self)
        self.pending_hits=[]
        self.pending=True
    def read_control(self):
        hdr,data=self.h.sim.get_contact_report()[:2]
        if self.force_view is not None and not self.skipped and self.view is not None and self.view.is_valid:
            try:
                f,positions,normals,_,counts,offsets=self.force_view.get_contact_data(dt=1.)
                if counts.sum()<len(f):
                    self.force_plan=(self.force_keys,f!=0.,counts,offsets,positions,normals,self.trace648 or self.mask_hits<12)
            except RuntimeError:
                self.force_view=None
        if self.force_plan is None:
            compact.collect(self,hdr,data)
            return
        h=self.h
        backup=h.hits.copy() if self.combined else None
        try:
            compact.collect(self,hdr,data)
            self.mask_hits+=1
        except ArithmeticError:
            if self.combined:h.hits.clear();h.hits.update(backup)
            self.force_plan=None
            self.mask_fallback+=1
            compact.collect(self,hdr,data)
        finally:self.force_plan=None
    def after(self,dt):
        if not self.pending or abs(dt-1/240)>1e-9:raise RuntimeError('unmatched fetch')
        if self.pull:
            self.read_control()
        self.pending=False
        if self.obs_error is not None:raise RuntimeError('failed native contact report') from self.obs_error
        self.reduce(dt)
        self.sample(dt)
        self.average_watts+=self.power()/12.
        self.k.microphones.append(self.base())
        transport.motion(self,dt)
        self.n+=1
    def finish(self):
        if self.n!=12 or self.pending or self.h.tick!=self.k.tick+1:
            raise RuntimeError('invalid live clock')
        k=self.k
        contacts,forces=self.contacts()
        transport.exchange(self,contacts,forces)
        self.k.ears.lr=k.microphones[-1]
        k.ears.loss=np.zeros(14)
        k.ears.sources=None
        k.ears.locations=self.xyz[:,2].copy()
        k.ears.pan=self.pan
        k.ears.end_pose=k.microphones[-1]
        initial=k.energy['burner']
        stream=getattr(self.h,"_audio_pool",None)
        if stream is not None:k.audio_events=ContactAudio(k.ears)
        data=k.step(self.food.Input(tuple(contacts),tuple(self.streams),float(self.average_watts)))
        if stream is not None:
            if not isinstance(data,ContactAudio):raise RuntimeError("selected model has no deferred audio")
            self.audio_job=stream.submit(data.render)
            self.pcm=None
        else:self.pcm=data
        self.hooks.receive()
        transport.after(self)
        rig.strain(self)
        self.instrument.update(self,contacts,forces,k.energy['burner']-initial)
        self.diagnostic=dict(tick=k.tick,energy_J=dict(k.energy),power_W=float(self.average_watts),
            max_lot_error_kg=max(map(abs,k.ledger.residual().values())),
            hot_faces_s=(self.instrument.contact_ticks*DT).tolist(),ncontacts=len(contacts))
        if self.diagnostic['max_lot_error_kg']>1.e-9:raise RuntimeError('inventory failed to close')
        # Host owns tick records. Do not retain multiple hours of duplicate
        # Python contact tuples once the corresponding measurement is emitted.
        k.contacts.clear()
        self.n=0
    def join_audio(self):
        if self.audio_job is not None:
            k=self.k
            self.pcm,k.steam_sources,loss,butter=self.audio_job.result()
            k.sound_log.append((k.tick,float(np.sqrt(np.mean(self.pcm.astype(float)**2))),loss,float(butter)))
            self.audio_job=None
    def sync(self):
        if self.visible==self.k.tick:return
        display.update(self)
        self.visible=self.k.tick
    def temperature(self,path,xyz):return display.sample(self,path,xyz)
