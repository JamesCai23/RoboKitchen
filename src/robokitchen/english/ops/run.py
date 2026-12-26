"""Entrypoint owned by the fleet coordinator. No Kit import until explicit launch."""
from pathlib import Path
import argparse,sys,os,gzip,time,hashlib,json,traceback,math,wave
from .provenance import enforce,source_modules
from . import context,foley
from .common import TASKS,OWNER,module,review
import numpy as np

def encode(x):
    return json.dumps(x,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o),allow_nan=False)

def save(path,obj):
    temp=path.with_suffix('.partial')
    temp.write_text(encode(obj)+'\n')
    temp.replace(path)

def corrected(load):
    for item in load.get('items',[load]):
        if 'mean_N' in item and 'net_N' in item:
            item['mean_N']*=2
            item['net_N']=(2*np.asarray(item['net_N'])).tolist()
    return load

class Recorder:
    def __init__(self,t):
        import omni.replicator.core as rep
        from robokitchen.renderers.audio.microphone import Microphone,RATE
        self.t=t
        self.sensors=[]
        self.records=[]
        self.sampled=set()
        from ..modal import Recorder as Modal
        self.modal=Modal(t.path/'modal',t.key,t.path.parent.name)
        self.pcm=[]
        self.w=wave.open(str(t.path/'microphone.wav'),'wb')
        self.w.setparams((2,2,RATE,0,'NONE','not compressed'))
        self.rate=RATE
        (t.path/'frames').mkdir()
        t.k.microphone=foley.attach(Microphone(),t.key)
        ann=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation')
        ann.attach(t.k.rp)
        self.sensors.append(ann)
    def close(self):
        self.w.close()
        self.t.k.microphone=None
        for a in self.sensors:a.detach(self.t.k.rp)
    def frame(self,tag,settle):
        import cv2
        t=self.t
        k=t.k
        row=t.last
        target,delta,fov=t.action.view(t)
        p=np.array(target)
        k.eye=p+delta
        k.fov=float(fov)
        v=p-k.eye
        k.yaw=math.atan2(v[0],v[1]);k.pitch=math.atan2(v[2],np.linalg.norm(v[:2]))
        if hasattr(t.action,'publish'):t.action.publish(t)
        begin=k.t
        for _ in range(settle):rgba=k.rgb_frame(wait=True)
        if rgba is None:
            for _ in range(4):rgba=k.rgb_frame(wait=True)
        assert rgba is not None and k.t==begin
        base='frames/%05d'%len(self.records)
        if not cv2.imwrite(str(t.path/(base+'.jpg')),cv2.cvtColor(rgba,cv2.COLOR_RGBA2BGR),[cv2.IMWRITE_JPEG_QUALITY,90]):
            raise OSError('RGB write failed')
        seg=self.sensors[0].get_data()
        ids=seg['data'].squeeze()
        if ids.shape!=rgba.shape[:2]:raise RuntimeError(('instance shape',ids.shape,rgba.shape))
        grid=ids[2::4,2::4]
        thermal=np.zeros(grid.shape,dtype=np.uint16)
        labels=seg['info']['idToLabels']
        counts={}
        for n,temp in row['temperature_C'].items():
            if not isinstance(temp,(int,float)) or not math.isfinite(temp):continue
            name='/World/'+n
            matches=[int(i) for i,label in labels.items() if isinstance(label,str) and (label==name or label.startswith(name+'/'))]
            if matches:
                mask=np.isin(grid,matches)
                thermal[mask]=int(np.clip(round((temp+273.15)*100),1,65535))
                counts[n]=int(mask.sum())
        if not cv2.imwrite(str(t.path/(base+'-K.png')),thermal):raise OSError('thermal write failed')
        # Retain each camera tick once without conditioning on the task phase.
        if self.modal.i > self.modal.last:
            basep,baser=k.base_pose()
            rt=np.eye(4)
            right,up,forward=k.basis()
            rt[:3,:3]=baser.T@np.column_stack([right,-up,forward])
            rt[:3,3]=baser.T@(k.eye-basep)
            fx=rgba.shape[1]*.5/math.tan(math.radians(k.fov*.5))
            self.modal.frame(np.ascontiguousarray(rgba[:,:,:3]),thermal,np.concatenate(self.pcm) if self.pcm else None,
                  calibration=dict(fx=fx,fy=fx,cx=rgba.shape[1]/2,cy=rgba.shape[0]/2,optical_to_base=rt.tolist()))
            self.pcm.clear()
            self.sampled.add(row['phase'])
        record=dict(tag=tag,phase=row['phase'],index=len(t.rows)-1,time_s=row['time_s'],eye_m=k.eye.tolist(),target_m=p.tolist(),fov_deg=k.fov,
                    rgb=base+'.jpg',thermal=base+'-K.png',valid_pixels=int(np.count_nonzero(thermal)),counts=counts,
                    audio_end_sample=k.microphone.samples,near_black=bool(np.mean(rgba[::8,::8,:3])<4))
        self.records.append(record)
        with (t.path/'frames.jsonl').open('a') as fp:print(encode(record),file=fp)
        if len(self.records)%25==1:print('OPS_FRAME',t.key,tag,len(self.records),row['time_s'],counts,flush=True)

class Trial:
    def __init__(self,k,b,spec,action,path,room):
        self.room=room
        self.k,self.b,self.dev,self.fn,self.spec,self.path,self.key,self.action=k,b,k.live,b.fn,spec,path,b.key,action
        self.model=getattr(self.dev,'model',None)
        self.pans=[v['vessel'].split('/')[-1] for v in b.plan['burners'][:2] if 'vessel' in v]
        self.grip=None
        self.rows=[]
        self.targets={}
        self.rec=None
        self.peaks=None
        self.points={}
        self.start=k.t
        self.cost=0.
        self.warnings=[]
        self.record_rate=float(os.environ.get('EN_OPS_FPS','2'))
        self.budget=int(os.environ.get('EN_OPS_BUDGET','210'))
    @property
    def last(self):return self.rows[-1]
    def command(self,device,x):
        self.dev.command(device,x);self.targets[device]=float(x)
    def release(self):
        if self.k.independent:self.dev.release()
        self.targets.clear()
    def grasp(self,name,mass,pads,limit,kp=730.,kd=48.):
        from .services.loads import Grip
        self.grip=Grip(self.k,name,mass,pads,limit,kp,kd)
        return self.grip
    def move(self,phase,p,seconds,R=None):
        n=max(1,round(seconds*20))
        self.grip.route(p,n/2,R)
        self.tick(phase,n)
    def sample(self,phase):
        k=self.k
        hits=k.hits if self.rows or self.key=="02M" else {}
        pairs={'/'.join(pair):(float(x),p) for pair,(x,p) in hits.items() if x>0}
        pose={n:k.read(n) for n in self.action.names}
        row=dict(time_s=round(k.t-self.start,6),sim_s=k.t,phase=phase,controls=dict(self.targets),
            xyz_m={n:p.tolist() for n,(p,R) in pose.items()},rot={n:R.tolist() for n,(p,R) in pose.items()},
            contacts_Ns={n:i for n,(i,p) in pairs.items()},contact_m={n:p for n,(i,p) in pairs.items()},
            temperature_C={},q=k.state()['joint_positions'],held=None)
        if self.peaks:row['peak_contact']=self.points
        if self.grip and hasattr(self.grip,'report'):row['load']=corrected(self.grip.report())
        row['held_all']=[]
        row['drive_N']=0.
        if row.get('load'):
            loads=row['load'].get('items',[row['load']])
            row['held_all']=[x.get('body') for x in loads if x.get('body')]
            row['held']=next(iter(row['held_all']),None)
            row['drive_N']=sum(x.get('peak_N',0.) for x in loads)
        if isinstance(getattr(self.dev,'state',None),dict):
            row['device_fractions']={k:float(v) for k,v in self.dev.state.items() if isinstance(v,(float,int,np.floating))}
        if self.room:row['room_pose']=context.sample(k,self.room['items'])
        self.action.measure(self,row)
        for raw,name in row.get('aliases',{}).items():
            if raw in row['xyz_m']:row['xyz_m'].setdefault(name,row['xyz_m'][raw])
        if self.rec and self.rows:foley.record(self,row)
        self.rows.append(row)
        if self.rec:
            self.rec.modal.tick(len(self.rows)-1,row['time_s'],phase,row['q'],row['contacts_Ns'],points_m=row['contact_m'])
            print(encode(row),file=self.trace)
            if len(self.rows)%40==1:self.trace.flush()
    def tick(self,phase,n=1):
        for i in range(n):
            start=time.perf_counter()
            if hasattr(self.action,'before'):self.action.before(self)
            callback=self.grip
            if hasattr(self.action,'environment_force'):
                def callback():
                    self.action.environment_force(self)
                    if self.grip is not None:self.grip()
            if self.peaks:self.peaks.begin()
            self.k.step(3,before_substep=callback)
            if self.peaks:self.points=self.peaks.end()
            if hasattr(self.action,'after'):self.action.after(self)
            self.sample(phase)
            self.cost+=time.perf_counter()-start
            if self.rec and (self.rec.modal.i%20==0 or phase not in self.rec.sampled):
                self.rec.frame(phase,2)
            elif self.rec and len(self.rec.records)<self.budget and self.record_rate>0:
                last=self.rec.records[-1]
                if self.last['time_s']-last['time_s']>=1/self.record_rate-1e-6 or (last['phase']!=phase and i==0):
                    self.rec.frame(phase,2)
    def mark(self,tag):
        if self.rec:self.rec.frame(tag,4)
    def run(self):
        if hasattr(self.action,'initialize'):self.action.initialize(self)
        self.rows.clear()
        self.cost=0.
        self.start=self.k.t
        self.rec=Recorder(self)
        try:
            from .manifold import Peaks
            self.peaks=Peaks(self.k,self.action.names)
            with gzip.open(self.path/'trace.jsonl.gz','wt',compresslevel=2) as self.trace:
                self.sample('reset')
                self.mark('reset')
                self.tick('idle',10)
                self.action.execute(self)
                self.grip=None
                self.release()
                self.tick('free_hold',115 if self.key=='06M' else 26)
                self.mark('finish')
            self.rec.modal.finish(self.path/'trace.jsonl.gz')
            if self.room:
                context.report(self.room['items'],self.rows)
                self.room['context']=context.still(self)
                save(self.path/'room.json',self.room)
        finally:
            if self.peaks:
                self.warnings.extend(sorted(self.peaks.errors))
                self.peaks.close()
            self.rec.close()

def plan(key):
    from .services import trials
    b,spec=trials.plan(key)
    a=module(key).make(key,b,spec)
    return b,spec,a

def one(app,k,key,path,negative_run=False):
    from robokitchen.harness.reset import setup
    from .services import bodies
    start=time.perf_counter()
    b,spec,action=plan(key)
    from .negative import selected,install
    negative=install(action,key) if selected(path.parent.name,key,negative_run) else None
    save(path/'input.json',dict(task=TASKS[key],reset=spec))
    if negative:save(path/'intervention.json',negative)
    report=None
    def build(stage):
        nonlocal report
        action.build(stage)
        if os.getenv('RK_DETAIL','1')=='1':
            from ..scene_detail import install
            report=install(stage,key)
            # Static object stability also needs a measured support witness.
            from pxr import PhysxSchema
            for item in report['items']:
                prim=stage.GetPrimAtPath('/World/'+item['body'])
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateSleepThresholdAttr(0.)
            report['support_reporting']='awake'
            save(path/'room.json',report)
        from .asset_record import describe
        names=[*action.names,*(i['body'] for i in (report or {}).get('items',[]))]
        save(path/'geometry.json',describe(stage,names))
    with bodies.scene_hook(build,not key.startswith('01'),substeps=getattr(action,'substeps',None)):
        k=setup(app,spec,k)
    print('OPS_SETUP',key,time.perf_counter()-start,flush=True)
    t=Trial(k,b,spec,action,path,report)
    t.run()
    with gzip.open(path/'trace.jsonl.gz','rt') as stream:rows=list(map(json.loads,stream))
    from .replay import replay
    result=replay(key,rows)
    save(path/'verdict.json',result)
    frames=t.rec.records
    total=time.perf_counter()-start
    sources=source_modules()
    save(path/'dependencies.json',sources)
    facts=dict(key=key,negative_intervention=negative,mode='force_assisted_isaac',autonomous=False,backend='Isaac Sim / PhysX',sample_hz=20,
               trace_sha256=hashlib.sha256((path/'trace.jsonl.gz').read_bytes()).hexdigest(),
               geometry_sha256=hashlib.sha256((path/'geometry.json').read_bytes()).hexdigest(),
               dependencies_sha256=hashlib.sha256((path/'dependencies.json').read_bytes()).hexdigest(),
               peak_contact='substep-peak-2. Native actor order, position in m, world normal, magnitude Ns and pose_before/pose_after surrounding matching simulate + fetch_results. Tick totals unchanged.',
               integration_hz=60*k.substeps,review_camera='observer',room_context='room.json' if report else None,
               trace='trace.jsonl.gz',frames='frames.jsonl',audio='microphone.wav',audio_rate=t.rec.rate,
               audio_model='egocentric synthesized contact, water and device sound',material_audio=foley.VERSION if key in foley.ACTIVE else None,temperature='Contact and lumped body models. Visible instances at 1/4 resolution. Units 0.01 K, 0 missing.',
               limits=action.limits,warnings=t.warnings,scope_complete=bool(action.complete),score=result,
               assisted_pass=bool(action.complete and result['pass_trace'] and result['external']['goal_pass'] and all(i['rejected'] for i in result['external_negatives'].values())),visual_checked=False,frame_count=len(frames),
               thermal_nonempty=sum(r['valid_pixels']>0 for r in frames),black_frames=sum(r['near_black'] for r in frames),
               timing=dict(sim_s=t.last['time_s'],physics_and_trace_wall_s=t.cost,total_wall_s=total,step_rtf=t.last['time_s']/max(1e-9,t.cost)))
    save(path/'evidence.json',facts)
    print('OPS_RESULT',key,encode(facts),flush=True)
    return k

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--keys',nargs='+',choices=sorted(OWNER),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--negative',action='store_true')
    args=parser.parse_args(argv)
    enforce()
    if len(args.keys) != len(set(args.keys)):
        parser.error('Each task ID may occur only once in a run')
    if 'GPU' not in os.environ or not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('A guarded worker must provide GPU and CUDA_VISIBLE_DEVICES')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=int(os.environ['GPU']),physics_gpu=0,multi_gpu=False,renderer='RayTracedLighting',
              extra_args=['--/plugins/carb.tasking.plugin/threadCount=4','--/plugins/omni.tbb.globalcontrol/maxThreadCount=4',
                          '--/app/asyncRendering=false','--/rtx/hydra/supportMultiTickRate=false','--/renderer/multiGpu/enabled=false']))
    k=None
    status=0
    try:
        for key in args.keys:
            path=out/key
            if path.exists():
                raise FileExistsError(f'Refusing to mix trials at {path}. Use a new output directory.')
            path.mkdir()
            print('OPS_RESET',key,flush=True)
            try:k=one(app,k,key,path,args.negative)
            except Exception:
                (path/'error.txt').write_text(traceback.format_exc())
                raise
    except BaseException:
        traceback.print_exc()
        status=1
    finally:
        if k:k.subscription=None
        app.close(exit_code=status)
    return status

if __name__=='__main__':raise SystemExit(main())
