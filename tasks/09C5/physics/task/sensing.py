"""Thermal registration and PCM synthesis on solver observations, with no Kit imports."""
import math
import re
import numpy as np
from .material import AMBIENT,OIL,PAN,TRAY,TOWEL,BOWL

ROOT=re.compile(r'/World/Root_(\d+)(?:/|$)')

def surface_c(path,skin,oil,bath,pan):
    match=ROOT.search(path)
    if match:return float(skin[int(match.group(1))])
    if path.startswith(('/World/OilSurface','/World/Stockpot','/World/OilVapour')):return oil
    if path.startswith(('/World/BlueSkillet','/World/SyrupSurface','/World/SyrupVapour')):return pan
    if path.startswith('/World/BathSurface'):return bath
    # Instrument readout is mechanical. The metal stem lacks a local heat node.
    if path.startswith(('/World/ProbeStem','/World/Ignition','/World/SesameGrains')):return None
    if path.startswith('/World/'):return AMBIENT

def visible_labels(ids,labels):
    # Freeze only the IDs present on this exposure's calibrated rays. The
    # native ID table may have thousands of occluded sesame/vapour instances.
    if ids.dtype==np.uint32 and int(ids.max())<1000000:
        seen=np.flatnonzero(np.bincount(ids.ravel()))
    else:
        seen=np.unique(ids)  # includes uint32 background sentinel
    visible={}
    for i in seen.tolist():
        path=labels.get(str(i),labels.get(i,''))
        if isinstance(path,dict):path=path.get('primPath',path.get('path',''))
        visible[i]=str(path)
    return visible

def register(depth,ids,labels,temps,*,frozen=False):
    if ids.shape!=depth.shape or ids.shape!=(162,288):raise ValueError((ids.shape,depth.shape))
    codes={}
    lut={}
    # Many physically separate kernels have the same surface path. Share
    # only this exposure's path-to-temperature result, including unknowns.
    by_path={}
    if not frozen:labels=visible_labels(ids,labels)
    for i,path in labels.items():
        cached=by_path.get(path)
        if cached is None:
            value=surface_c(path,*temps)
            code=None if value is None else round((273.15+value)*100)
            cached=by_path[path]=([path,value],code)
        lut[str(i)],code=cached
        if code is not None:codes[i]=code
    # A background sentinel may be uint32 max. Allocate only for actual, resolved IDs.
    max_id=max(codes,default=0)
    if max_id<1000000:
        table=np.zeros(max_id+2,'<u2')
        for k,ck in codes.items():table[k]=ck
        ck=table[ids] if max(labels,default=0)<=max_id else table[np.minimum(ids,max_id+1)]
    else:
        ck=np.zeros_like(ids,dtype='<u2')
        for k,v in codes.items():ck[ids==k]=v
    ck[~(np.isfinite(depth)&(depth>0)&(depth<25))]=0
    if not ck.any():raise RuntimeError('empty calibrated temperature field')
    return ck,lut

class Audio:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed);self.delay=np.zeros(32);self.last=0.
        self.tail=0.;self.last_force=None
    def frame(self,w,m,seeds,r):
        n=2400;t=np.arange(n)/48000.;white=self.rng.normal(0,1,n)
        # Friction and bubble flux excite a broadband source; impacts excite the
        # damped modes of the board, wire and plate from the measured impulse.
        fric=np.sum(np.linalg.norm(w.net[:,:2],axis=1)*np.minimum(.4,np.linalg.norm(w.vel[:,:2],axis=1)))
        load=np.linalg.norm(w.net,axis=1)
        rise = np.zeros_like(load) if self.last_force is None else np.maximum(0., load - self.last_force)
        delta = rise.sum()
        self.last_force=load
        squeeze=float(w.squeeze.sum())
        change=max(0.,squeeze-getattr(self,'squeeze',0.))
        self.squeeze=squeeze
        impact=min(.32,delta*.005+w.cutforce*.002+seeds.hit*4+change*.001)
        self.tail=self.tail*np.exp(-.05/.012)+impact
        band=np.diff(white,prepend=self.last);self.last=white[-1]
        hiss=min(.22,math.sqrt(max(0,m.oil_steam)) * 5)
        displaced=np.dot(np.abs(m.wet-getattr(self,'wet',m.wet)),m.volume)
        self.wet=m.wet.copy()
        splash=min(.12,np.sqrt(displaced)*11.)
        pan_flow=np.sum(np.abs(m.coat-getattr(self,'coat',m.coat)))/.05
        self.coat=m.coat.copy()
        splash+=min(.055,.75*np.sqrt(pan_flow))
        bubble=min(.12,math.sqrt(max(0,m.syrup_boil))*3)
        rub=min(.11,math.sqrt(fric)*.035)
        # Work at the paper, never static support alone.
        gain=np.sqrt(np.maximum(0.,m.wicked-getattr(self,'wicked',m.wicked)).sum()/.05)
        self.wicked=m.wicked.copy()
        vfold=np.linalg.norm(w.tv[w.index['blot'],:3])
        pulp=min(.12,.20*np.sqrt(w.padforce*vfold)+1.75*gain)
        rub+=pulp
        drain=min(.07,m.flow*.47+np.sqrt(m.drip.sum())*.54)
        wire=np.linalg.norm(w.tv[w.index['skimmer'],:3])
        lift=np.linalg.norm(w.tv[w.index['strainer'],:3])
        water=min(.060,abs(m.bath_level-getattr(self,'level',m.bath_level))*22.)
        self.level=m.bath_level
        splash+=water
        drain+=min(.045,.07*(lift+wire))
        mono=(band*(hiss+rub)+white*(bubble+drain+splash))*.43
        mono+=self.tail*np.exp(-t/.009)*np.sin(2*np.pi*(1750 if r.stage.startswith('cut') else 2630)*t)
        origin=w.at('blot') if w.padforce else w.at('sticks')
        if hiss or displaced or wire>.01:origin=OIL
        elif water or lift>.01:origin=BOWL
        elif w.cutforce:origin=w.at('knife')
        elif pulp>0:origin=TOWEL
        elif m.flow>0:origin=r.lip
        elif bubble or pan_flow:origin=PAN
        elif seeds.hit:origin=TRAY
        elif delta:
            # Localize the impact from the bodies carrying the new load.
            origin = np.average(w.pose[:, :3], axis=0, weights=rise)
        x=float(np.clip((origin[0]-.12)*.88,-.8,.8))
        self.events=dict(impact=impact,oil_hiss=hiss,pan_bubble=bubble,drain=drain,wet_splash=splash,
                         friction=rub,paper=pulp,wire_m_s=wire,water_m_s=lift,pan=x)
        l=np.sqrt((1-x)*.5);rr=np.sqrt((1+x)*.5)
        history=np.r_[self.delay,mono];shift=int(abs(x)*25)
        other=history[32-shift:32-shift+n];self.delay=mono[-32:].copy()
        return np.asarray(np.clip(np.column_stack((mono if x<0 else other,other if x<0 else mono))*[l,rr],-.999,.999)*32767,'<i2')


def live_labels(rays,ids,paths):
    """Freeze this frame's token map at the sampled rays, before the next Kit update."""
    keys=np.asarray(ids).reshape(-1)
    if len(paths)!=len(keys) or keys.dtype.kind not in 'iu':
        raise ValueError('unexpected renderer instance ID layout')
    if not len(keys):return {}
    if int(keys.max())>=1000000 or int(keys.min())<0:
        return visible_labels(rays,dict(zip(keys.tolist(),paths)))
    # Match dict(zip(ids,labels)) last-value semantics. Never assume
    # sequential instance IDs or that an ID survives scene changes.
    index=np.full(int(keys.max())+1,-1,dtype=np.int32)
    index[keys]=np.arange(len(keys),dtype=np.int32)
    seen=(np.flatnonzero(np.bincount(rays.ravel())) if int(rays.max())<1000000
          else np.unique(rays))
    # Resolve the current map in bulk before releasing the native table.
    # No ndarray scalar lookup per visible particle. Preserve missing IDs.
    if not len(seen):return {}
    if seen[-1]>=len(index):
        hit=np.full(len(seen),-1,np.int32)
        valid=seen<len(index)
        hit[valid]=index[seen[valid]]
    else:hit=index[seen]
    return {i:str(paths[j]) if j>=0 else '' for i,j in zip(seen.tolist(),hit.tolist())}
