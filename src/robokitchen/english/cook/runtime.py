"""English fixture sampler. No Kit imports until the fleet child is running."""
from __future__ import annotations
import os
import gzip
import hashlib
import json
import math
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .bodies import paint,place


def build(spec):
    if spec['id']=='01C1':
        from .wet.scramble import Eggs
        return Eggs(spec,'F')
    if spec['id']=='07C1':
        from .pancake.crepe_b import Pancakes
        return Pancakes(spec)
    if spec['id'] in ('02C4','02C5'):
        from .bath import Bath
        return Bath(spec)
    if spec['id'] in ('01C5','02C3','03C2','08C3'):
        from .pancake.fry import Fry
        return Fry(spec)
    if spec['id']=='07C4':
        from .couscous.task import Salad
        return Salad(spec)
    if spec['id']=='05C5':
        from .pancake.mousse import Mousse
        return Mousse(spec)
    if spec['mode']=='oven':
        from .plans.bake import Bake
        return Bake(spec)
    from .courses import Course
    return Course(spec)


def native_spec(spec):
    from copy import deepcopy
    from ._bindings import BINDINGS
    record=BINDINGS[spec['id']]
    return deepcopy(record['native']),deepcopy(record['pan'])


def load(app,k,plan):
    from ...harness.reset import setup
    from ...backends.isaacsim.arm import ArmKitchen
    from ...backends.isaacsim.galley import Station
    spec,pan = native_spec(plan.spec)
    cls = ArmKitchen if plan.spec['id'][:2]=='01' else Station
    original = cls.prepare
    def prepare(env,stage):
        original(env,stage)
        if hasattr(plan,'install'):
            plan.install(stage,env,False)
        else:
            place(stage,env,plan)
        from .assets import install as install_assets
        install_assets(stage,plan.spec['id'])
        if os.getenv('RK_DETAIL','1')=='1':
            from robokitchen.english.scene_detail import install
            plan.room_report = install(stage,plan.spec['id'])
    cls.prepare = prepare
    try:
        k = setup(app,spec,k)
    finally:
        cls.prepare = original
    return k,pan


def default(o):
    return o.tolist()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


class Trial:
    def __init__(self,app,k,plan,dest):
        from ...backends.isaacsim.robot_camera import RobotCamera
        from ...renderers.audio.microphone import Microphone
        from ... import data
        self.dest,self.plan,self.key = dest,plan,plan.spec['id']
        (dest/'frames').mkdir()
        self.k,self.metal = load(app,k,plan)
        self.rev = data.REVISION
        if hasattr(plan,'room_report'):
            (dest/'room.json').write_text(json.dumps(plan.room_report,indent=2,default=default))
        k = self.k
        self.pan = self.metal['name']
        self.dial = self.metal['dial'] if k.independent else k.live.dials[0]
        self.burner = k.live.dials.index(self.dial)
        if not k.independent:
            drive = k.live.valves[self.dial][0]
            drive.GetStiffnessAttr().Set(1.35)
            drive.GetDampingAttr().Set(.082)
        self.floor = k.live.pans[self.pan].spec['floor_m' if k.independent else 'thickness_m']
        self.cam = RobotCamera(k,True)
        k.microphone = Microphone()
        k.step(3)
        k.microphone = Microphone()
        self.body = {p.name:i for i,p in enumerate(plan.parts)}
        self.target = None
        self.cmd = -1.
        self.frames = []
        self.tick_count = 0
        self.row = None
        self.peak = 0.
        self.file = gzip.open(dest/'trace.jsonl.gz','wt',compresslevel=2)
        self.time0 = time.monotonic()
        self.start = float(k.t)
        self.assets = native_spec(plan.spec)[0]['scene']
        self.sensor_interval = 20
        self.observed_phases = set()
        self.timing = dict.fromkeys(['physics','measurement','reaction','serialization','geometry','warmup','mast','fields','review'],0.)
        self.last_checkpoint = -1
        self.journal_index = 0
        self.direct_readback = os.getenv('EN_DIRECT_READBACK','0')=='1'
        self.mast_last=False
        self.room = getattr(plan,'room_report',{}).get('items',[])
        self.room_peak = {item['body']:0. for item in self.room}
        self.room_peak_rotation = self.room_peak.copy()

    def __enter__(self):
        self.tick('reset',initial=True)
        self.capture('reset','prep')
        return self

    def __exit__(self,exc_type,exc,tb):
        self.file.close()
        if hasattr(self.plan,'room_report') and exc_type is None:
            self.room_view()
        self.cam.close()
        self.k.microphone = None
        wall = time.monotonic()-self.time0
        report = dict(key=self.key,backend='Isaac Sim PhysX',version=self.rev,assisted=True,
                      asset=self.assets,dt_s=.05,substep_s=1/(60*self.k.substeps),complete=exc_type is None,wall_s=wall,elapsed_s=self.k.t-self.start,
                      measured_sim_per_wall=(self.k.t-self.start)/wall,control_Hz=20,
                      profile_wall_s=self.timing,direct_readback=self.direct_readback,
                      peak_N=self.peak,samples=self.tick_count,frames=self.frames,
                      pan=self.pan,plate=self.plan.plate,dial=self.dial,units='m, s, kg, N, N m, N s, degC, J, W',
                      parts=[dict(cap_N=float(np.clip(.046*p.grams,.65,9.)),name=p.name,group=p.group,input_g=p.grams,radius_m=p.radius,height_m=p.height)
                             for p in self.plan.parts],limitations=self.plan.limits,
                      trace_sha256=digest(self.dest/'trace.jsonl.gz'),plan_sha256=digest(self.dest/'plan.json'))
        if hasattr(self.plan,'measurements'):
            report.update(self.plan.measurements(self))
        if self.plan.spec.get('diagnostic'):
            report.update(diagnostic=True,eligible_for_batch_success=False)
        if self.key=='07C1' and getattr(self.plan,'limit',12)<12:
            report.update(diagnostic=True,attempted_crepes=self.plan.limit,eligible_for_batch_success=False)
        (self.dest/'measurements.json').write_text(json.dumps(report,default=default,indent=2,allow_nan=False))

    def sample_room(self):
        observed = {}
        for item in self.room:
            name = item['body']
            xyz,r = self.k.read(name)
            observed[name] = (xyz,r)
            delta = float(np.linalg.norm(xyz-item['at']))
            angle = float(np.degrees(np.arccos(np.clip((np.trace(r)-1)*.5,-1.,1.))))
            self.room_peak[name] = max(self.room_peak[name],delta)
            self.room_peak_rotation[name] = max(self.room_peak_rotation[name],angle)
            item.update(end_xyz_m=xyz.tolist(),net_displacement_m=delta,
                        peak_displacement_m=self.room_peak[name],peak_rotation_deg=self.room_peak_rotation[name])
        return observed

    def room_view(self):
        # A separate inspection-only view after all primary sensor readout.
        from ...backends.isaacsim.live import encode_frame
        k = self.k
        self.sample_room()
        spec,_ = native_spec(self.plan.spec)
        nodes = [self.pos('ENMix'),self.pos(self.plan.plate),self.center()]
        at = np.mean(nodes,axis=0)
        eye = np.array([*spec['parking_m'][:2],1.81])
        d = at-eye
        k.eye = eye
        k.yaw = math.atan2(d[0],d[1])
        k.pitch = math.atan2(d[2],np.linalg.norm(d[:2]))
        k.fov = 103.
        for _ in range(6):
            rgb = k.rgb_frame(wait=True)
        (self.dest/'room.jpg').write_bytes(encode_frame(rgb))
        self.plan.room_report.update(final_view=dict(inspection_only=True,eye=eye,at=at,fov=k.fov),
                                     sampled_Hz=20,final_time_s=self.row['t'])
        (self.dest/'room.json').write_text(json.dumps(self.plan.room_report,indent=2,default=default))

    def pos(self,name):
        return self.k.read(name)[0]

    def center(self):
        p,r = self.k.read(self.pan)
        return p+r[:,2]*self.floor

    def temp(self):
        pan = self.k.live.pans[self.pan]
        return float(pan.T.mean() if self.k.independent else pan.T[pan.inner].mean())

    def serving_view(self):
        from .serving_view import approach
        approach(self)

    def control(self):
        live = self.k.live
        level = 0.
        if self.target is not None:
            T = self.temp()
            if self.k.independent:
                level = np.clip((2.7*(T-22)+100*(self.target-T))/self.metal['full_W'],.03,.97)
            else:
                pan = live.pans[self.pan]
                level = np.clip(.42+.098*(self.target-T),0,.998)
                if pan.T[pan.inner].max()>self.target+14:
                    level = 0.
        if abs(self.cmd-level)>.001:
            (live.command if self.k.independent else live.set)(self.dial,float(level))
            self.cmd = float(level)

    def wait(self,seconds,phase):
        for _ in range(round(seconds*20)):
            self.tick(phase)

    def until(self,phase,test,timeout):
        for _ in range(round(timeout*20)):
            if test():
                return
            self.tick(phase)
        if not test():
            raise TimeoutError(f'{self.key} {phase} unsuccessful after {timeout}s, pan {self.temp():.1f}C')

    def preheat(self,target,minimum=0.):
        self.target = target
        if minimum:
            self.wait(minimum,'preheat')
        self.until('preheat',lambda:self.temp()>=target-5.,245.)

    def tick(self,phase,grip=None,initial=False):
        k = self.k
        stamp=time.monotonic()
        self.control()
        if grip is not None:
            grip.reset()
        if not initial:
            k.step(3,before_substep=grip)
            self.tick_count += 1
        self.timing['physics']+=time.monotonic()-stamp
        stamp=time.monotonic()
        room_pose = self.sample_room()
        clock = self.tick_count/20.
        if abs(k.t-self.start-clock)>1e-5:
            raise RuntimeError('physics clock changed')
        if len(self.body)!=len(self.plan.parts):
            self.body = {p.name:i for i,p in enumerate(self.plan.parts)}
        hits = {}
        watched = set(self.body)|set(getattr(self.plan,'tools',[]))|room_pose.keys()
        for pair,(impulse,contact) in k.hits.items():
            if watched.intersection(pair):
                hits['/'.join(pair)] = [float(impulse),contact]
        plate = self.pos(self.plan.plate)
        center = self.center()
        poses = [k.read(p.name) for p in self.plan.parts]
        xyz = np.array([q[0] for q in poses])
        rot = np.array([q[1] for q in poses])
        quat = Rotation.from_matrix(rot).as_quat()
        items = []
        for i,p in enumerate(self.plan.parts):
            touching = {b if a==p.name else a for (a,b),h in k.hits.items() if p.name in (a,b) and h[0]>1e-9}
            lower = [self.body[name] for name in touching if name in self.body and xyz[self.body[name],2] < xyz[i,2]-.0005]
            support = None
            if self.pan in touching and np.linalg.norm(xyz[i,:2]-center[:2])<self.metal['radius_m'] and \
                    -.003<xyz[i,2]-center[2]<p.height+.013 and abs(rot[i,2,2])>.65:
                support = 'pan'
            elif self.plan.plate in touching:
                support = 'plate'
            elif lower:
                support = max(lower,key=lambda j:xyz[j,2])
            item = dict(xyz=xyz[i].tolist(),quat=quat[i],nz=float(rot[i,2,2]),support=support,
                        force_N=[0.,0.,0.],moment_Nm=[0.,0.,0.],peak_N=0.)
            if grip is not None and i in getattr(grip,'ids',()):
                j = grip.ids.index(i)
                item.update(force_N=grip.net[j]/grip.n,moment_Nm=grip.torque[j]/grip.n,peak_N=grip.peak[j])
                self.peak = max(self.peak,float(grip.peak[j]))
            items.append(item)
        row = dict(t=clock,time_s=clock,xyz_m={p.name:x['xyz'] for p,x in zip(self.plan.parts,items)},
                   contacts_Ns={pair:h[0] for pair,h in hits.items()},phase=phase,pan_xyz=center.tolist(),pan_C=self.temp(),plate_xyz=plate.tolist(),
                   prep_xyz=self.pos('ENMix').tolist(),contacts=hits,pieces=items,
                   power_W=float(k.live.stats['burners_W'][self.burner]),cmd=self.cmd,
                   knob=float(k.live.state[self.dial] if k.independent else k.live.stats['degrees'][self.dial]),
                   q=k.state()['joint_positions'])
        if hasattr(self,'base_target'):
            row['base_target_xy_yaw']=self.base_target.tolist()
            row['robot_contacts_Ns']={'/'.join(pair):float(impulse)
                for pair,(impulse,_) in k.hits.items()
                if sum(n.startswith('robot_') for n in pair)==1 and impulse>0.}
        if self.room:
            row['room_pose'] = room_pose
        if grip is not None and hasattr(grip,'record'):
            row['fixture'] = grip.record()
            self.peak = max(self.peak,float(row['fixture']['peak_N']))
        if hasattr(self.plan,'tools'):
            row['tools'] = {n:dict(xyz_m=p,quat=Rotation.from_matrix(r).as_quat())
                for n,(p,r) in ((n,k.read(n)) for n in self.plan.tools)}
        self.timing['measurement']+=time.monotonic()-stamp
        stamp=time.monotonic()
        self.plan.respond(self,row)
        self.timing['reaction']+=time.monotonic()-stamp
        stamp=time.monotonic()
        for p,x in zip(self.plan.parts,items):
            x.update(C=p.C,core_C=p.core,set_frac=p.set_frac,brown=p.brown,vapor_g=p.vapor)
        if hasattr(self.plan,'audio_sources'):
            # Finalize this very interval once, after measuring heat and mass
            # exchange, before any camera or microphone capture can see it.
            from .pancake.acoustics import mix_tick
            mix_tick(self,row)
        self.row = row
        self.file.write(json.dumps(row,separators=(',',':'),default=default,allow_nan=False)+'\n')
        self.timing['serialization']+=time.monotonic()-stamp
        if self.tick_count and (self.tick_count%self.sensor_interval==0 or phase not in self.observed_phases):
            self.capture('sensor')
        if self.tick_count%500==0:
            print('COOK',self.key,phase,clock,round(row['pan_C'],1),round(row['power_W']),flush=True)

    def checkpoint(self):
        # Flush a readable prefix before writing its matching private index.
        # The checkpoint is deliberately not evidence, a resume state, or a verdict.
        self.file.flush()
        # A later named closeup can replace the same tick in frames.json.
        # Journal all prior closed frames once, keep this tick in the checkpoint.
        with (self.dest/'sensor-prefix.jsonl').open('a') as journal:
            while self.journal_index+1<len(self.frames):
                journal.write(json.dumps(self.frames[self.journal_index],default=default,allow_nan=False)+'\n')
                self.journal_index+=1
        clock=self.row['t']
        wall=time.monotonic()-self.time0
        data=dict(task=self.key,scope='interim diagnostic only',complete=False,
                  sim_s=clock,wall_s=wall,stage=self.row['phase'],tick=self.tick_count,
                  wall_per_sim_s=wall/clock if clock else None,cumulative_wall=self.timing,
                  readback='one settled mast render' if self.direct_readback else 'default',
                  last_signals=self.row.get('food_signals',{}),num_frames=len(self.frames),
                  most_recent_frame=self.frames[-1] if self.frames else None)
        tmp=self.dest/'checkpoint.partial'
        tmp.write_text(json.dumps(data,default=default,allow_nan=False))
        tmp.replace(self.dest/'checkpoint.json')
        self.last_checkpoint=self.tick_count

    def capture(self,tag,site='pan'):
        stamp=time.monotonic()
        from ...backends.isaacsim.live import encode_frame
        k = self.k
        if hasattr(self.plan,'paint'):
            details = self.plan.paint(self)
        else:
            details = {}
            for p in self.plan.parts:
                paint(p)
        self.timing['geometry']+=time.monotonic()-stamp
        if self.frames and self.frames[-1]['time_s']==self.row['t']:
            if tag=='sensor':
                return
            obs = self.frames.pop()
        else:
            obs = self.sense()
        obs.update(tag=tag,material=details)
        self.frames.append(obs)
        self.observed_phases.add(self.row['phase'])
        if tag=='sensor':
            if self.tick_count-self.last_checkpoint>=400:
                self.checkpoint()
            return
        stamp=time.monotonic()
        self.closeup(tag,site,obs)
        self.mast_last=False
        self.timing['review']+=time.monotonic()-stamp
        self.checkpoint()

    def sense(self):
        k = self.k
        # Only extend the sensor's sampled field during readback. The appliance
        # integrator must never mistake food for additional cookware.
        extra = {p.name:SimpleNamespace(xyz=p.xyz,T=getattr(p,"field",np.full(len(p.xyz),p.C)),h=.009)
                 for p in self.plan.parts if hasattr(p,'xyz') and len(p.xyz)}
        try:
            k.live.pans.update(extra)
            k.fov = 82.
            self.cam.mount()
            stamp=time.monotonic()
            if not (self.direct_readback and self.mast_last):
                for _ in range(2):
                    k.rgb_frame(wait=True)
            self.timing['warmup']+=time.monotonic()-stamp
            stamp=time.monotonic()
            obs = self.cam.capture(self.dest,self.tick_count,self.row['t'])
            self.timing['mast']+=time.monotonic()-stamp
            self.mast_last=True
            stamp=time.monotonic()
            from ...english import modal
            obs['surface_fields'] = modal.record_surface_fields(self.dest,obs,self.cam,extra)
            self.timing['fields']+=time.monotonic()-stamp
        finally:
            for key in extra:
                k.live.pans.pop(key,None)
        obs.update(pixels=dict(self.cam.visible_samples))
        return obs

    def closeup(self,tag,site,obs):
        from ...backends.isaacsim.live import encode_frame
        k = self.k
        at = np.array(self.row[site+'_xyz'])
        eye = at + np.array([.155,-.23,.409] if k.independent else [.241,-.136,.415])
        if site=="cold":
            eye = at+np.array([0.,-.66,.08])
        if site=="oven" and self.key[:2]=="07":
            eye = at+np.array([.035,-.445,.186])
        k.eye = eye
        d = at-eye
        k.yaw = math.atan2(d[0],d[1])
        k.pitch = math.atan2(d[2],np.linalg.norm(d[:2]))
        k.fov = 44. if site=="oven" and self.key[:2]=="07" else 52.
        if hasattr(self.plan,'view'):
            self.plan.view(self,site,tag)
        for _ in range(5):
            rgb = k.rgb_frame(wait=True)
        name = f'{self.tick_count:05d}-{tag}.jpg'
        (self.dest/name).write_bytes(encode_frame(rgb))
        obs.update(closeup=name,eye=np.asarray(k.eye).copy(),at=at,review_fov=k.fov,review_yaw=k.yaw,review_pitch=k.pitch)
        index=self.dest/'frames.partial'
        index.write_text(json.dumps(self.frames,default=default,indent=2))
        index.replace(self.dest/'frames.json')
        print('VIEW_EN',self.key,tag,self.row['t'],round(self.row['pan_C'],1),flush=True)
