"""Kitchen-only PCM. Pose-dependent propagation follows the host mast in world metres."""
import math
import numpy as np
from scipy.signal import lfilter

CHANNELS=('flow','whisk','wipe','sizzle','peel','plate','turn','ladle','shell','touch')
MOUNT=np.array([.16,-.042,1.64])
N=2400

def ears(host):
    p,U=host.base_pose()
    centre=p+U@MOUNT
    half=.085*U[:,1]
    ans=np.stack((centre+half,centre-half))
    if ans.shape!=(2,3) or not np.isfinite(ans).all():raise ValueError('Missing moving ear pose')
    return ans

def sites(m):
    b=m.b
    pan=b['Pan'].p
    bowl=b['Bowl'].p
    point=m.taps[-1]['point_m'] if m.signal.get('tap') and m.taps else b['Ladle'].p
    whisk=b['Whisk'].p
    if m.slurry.wet_count:whisk=bowl+m.slurry.points.mean(axis=0)
    return np.stack((getattr(m,'flow_point',bowl),whisk,b['Paper'].p,pan,
                     b['Turner'].p,m.plate_site,b['Turner'].p,point,b['Eggs'].p,m.touch_point))

class Microphones:
    def __init__(self):
        self.rng=np.random.default_rng(7001)
        self.state={}
        self.history=np.zeros((len(CHANNELS),4096))
        self.last=None
        self.samples=np.arange(1.,N+1.)
        self.emit=np.arange(1.-self.history.shape[1],N+1.)
        self.pending_tap=0.
        self.grid=np.arange(7)*400.
        self.old_touch=0.
        self.last_ears=[]

    def reset_pose(self,host,m):
        self.last=np.linalg.norm(sites(m)[:,None,:]-ears(host)[None,:,:],axis=2)

    def transport(self,mono,knots):
        """Interpolate each source-to-ear distance between 120 Hz fetched poses."""
        e=np.stack([u for u,_ in knots])
        xyz=np.stack([s for _,s in knots])
        if e.shape!=(6,2,3) or xyz.shape!=(6,len(CHANNELS),3):raise ValueError('Missing acoustic substeps')
        self.last_ears=e.tolist()
        d=np.linalg.norm(xyz[:,:,None,:]-e[:,None,:,:],axis=-1)
        d=np.concatenate([(self.last if self.last is not None else d[0])[None],d])
        if not np.isfinite(d).all() or d.max()*48000/343>=self.history.shape[1]-1:
            raise ValueError('Kitchen source outside delay line')
        self.last=d[-1].copy()
        if mono is None and not self.history.any():
            return np.zeros((N,2),dtype='<i2')
        if mono is None:mono=np.zeros((len(CHANNELS),N))
        out=np.zeros((N,2))
        grid=self.grid
        for i,x in enumerate(mono):
            if not x.any() and not self.history[i].any():continue
            signal=np.concatenate((self.history[i],x))
            for side in (0,1):
                r=np.interp(self.samples,grid,d[:,i,side])
                p=np.interp(self.samples-r*(48000./343),self.emit,signal)
                out[:,side]+=p/np.sqrt(.16+r*r)
            self.history[i]=signal[-self.history.shape[1]:]
        return np.rint(np.tanh(out)*32767).astype('<i2')

    def filter(self,key,b,a,x):
        z=self.state.get(key,np.zeros(max(len(a),len(b))-1))
        y,self.state[key]=lfilter(b,a,x,zi=z)
        return y

    def mode(self,key,x,f,r,g):
        return self.filter(key,[g],[1.,-2*r*math.cos(2*math.pi*f/48000),r*r],x)

    def block(self,signals,taps,t0,knots):
        if len(signals)!=6:raise ValueError('Missing excitation substeps')
        # Exact zero response of a zero-state causal filter. Do not skip
        # pending impulses, nonzero tails or source-to-ear propagation.
        if (not self.pending_tap and not self.old_touch and not taps
                and not any(any(row.values())for row in signals)
                and not any(z.any() for z in self.state.values())):
            self.rng.normal(size=(5,N))
            return self.transport(None,knots)
        mono=np.zeros((len(CHANNELS),N))
        # Retain the measured food spectra. No floor noise, scripted cues or servo synthesis.
        for i,(gain,tone) in enumerate(((.6,.86),(.15,.72),(.15,.52),(1.8,.21),(2.8,.74))):
            key=CHANNELS[i]
            env=np.repeat(np.clip([row[key]*gain for row in signals],0.,1.),400)
            noise=self.rng.normal(size=N)
            mono[i]=self.filter(key,[1.-tone],[1.,-tone],env*noise)
            if key=='sizzle':mono[i]*=.4
        for i,f,r,g in ((5,390,.994,.014),(6,720,.996,.018)):
            onset=np.zeros(N)
            onset[::400]=np.minimum(.12,[.14*row[CHANNELS[i]]*g for row in signals])
            mono[i]=self.mode(i,onset,f,r,1.)
        impulse=np.zeros(N)
        impulse[0]=self.pending_tap
        self.pending_tap=0.
        for event in taps:
            n0=round(48000*(event['time_s']-t0))
            if not 0<=n0<=N:raise ValueError('Wrong tap clock')
            j=min(.105,5.4*event['impulse_Ns'])
            if n0==N:self.pending_tap+=j
            else:impulse[n0]+=j
        for freq,Q,gain in [(1660,.9985,.75),(2910,.9977,.41),(780,.996,.16)]:
            mono[7]+=self.mode(freq,impulse,freq,Q,gain)
        # The shell solver exposes positive fracture work on the breaking step only.
        pulse=np.zeros(N)
        for i,row in enumerate(signals):
            if row['crack']>0:
                pulse[i*400:i*400+130]=np.sqrt(row['crack'])*self.rng.normal(size=130)*np.exp(-np.arange(130)/46)
        mono[8]=self.filter('shell',[1.,-.55],[1.,-1.74,.969],pulse)
        # Recipe-tool contact transients are distinct from the host's drive sound.
        hit=np.zeros(N)
        for i,row in enumerate(signals):
            j=row['touch_Ns']
            hit[i*400]=min(.042,.64*max(0.,j-self.old_touch))
            self.old_touch=j
        mono[9]=self.mode('utensil',hit,1340.,.991,.28)
        return self.transport(mono,knots)
