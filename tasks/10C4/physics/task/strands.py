from .winding import Fork
from . import emulsion
import numpy as np
import ctypes as C, subprocess, platform, os
from pathlib import Path

def solver():
    src=Path(__file__).with_name("rods.cpp")
    path=src.with_name("rods_"+platform.system()+".so")
    vessel=src.with_name("vessel.cpp")
    protein=src.with_name("protein.cpp")
    inputs=[src,vessel,protein,*src.parent.glob("*.hpp")]
    if not path.exists() or path.stat().st_mtime<max(file.stat().st_mtime for file in inputs):
        subprocess.run(["c++","-O3","-ffast-math","-pthread","-std=c++17","-shared","-fPIC",str(src),str(vessel),str(protein),"-o",str(path)],check=True,env={**os.environ,"TMPDIR":str(src.resolve().parent)})
    f=C.CDLL(str(path.resolve())).carbonara_plate_step
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    f.argtypes=[C.c_int]+[array]*5+[C.c_double]*4+[array]*5
    f.restype=None
    lib=C.CDLL(str(path.resolve()))
    vessel=lib.vessel
    vessel.argtypes=f.argtypes
    vessel.restype=None
    f.vessel=vessel
    I=C.c_int
    f.batch=lib.substeps
    f.batch.argtypes=f.argtypes[:9]+[array]*6+[I,I,I,I,array,I,array,C.c_double,I,array,array]
    f.batch.restype=None
    f.spread=lib.spread
    f.spread.argtypes=[I,array,array,array,array,C.c_double,I,I,array]
    f.spread.restype=None
    f.hermite=lib.hermite
    f.hermite.argtypes=[I,array,array]
    f.hermite.restype=None
    jaws=lib.jaws
    jaws.argtypes=[C.c_int]+[array]*4+[C.c_double,array]
    jaws.restype=None
    bed=lib.bed
    bed.argtypes=[C.c_int]+[array]*3+[C.c_int,array,C.c_double]
    bed.restype=None
    support=lib.support
    support.argtypes=[C.c_int,array,C.c_int]+[array]*5+[C.c_int,array,array]
    support.restype=None
    f.support=support
    f.pepper=lib.pepper
    f.pepper.argtypes=[C.c_int,array,C.c_int,array,array]
    f.pepper.restype=None
    surface=lib.surface
    float_array=np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
    surface.argtypes=[C.c_int]+[array]*6+[C.c_double,C.c_double,C.c_int]+[float_array]*3+[array]
    surface.restype=None
    f.extrema=lib.extrema
    f.extrema.argtypes=[C.c_int,float_array,float_array]
    f.extrema.restype=None
    f.surface=surface
    f.protein=lib.protein
    f.protein.argtypes=[C.c_int,C.c_int]+[array]*5
    f.protein.restype=None
    return f,jaws,bed

M=384
DRY=np.array([.89,.576,.920])
POT=np.array([1.629,.241,.970])
HOT=np.array([1.251,.241,.970])
COOL=np.array([.902,.381,.923])
PLATES=np.array([[x,y,.926] for y in [.451,.15] for x in [.162,.433]])
class Pasta:
    def __init__(self,rng):
        self.f,self.jaws,self.bed=solver()
        self.fork=Fork(M)
        self.idle=np.zeros(11)
        self.radius=np.full((M,25),.00092)
        self.jaw_impulse=np.zeros(8)
        self.pad=self.jaw_impulse[:3]
        self.squeeze=np.zeros(2)
        self.frame=None
        i=np.arange(M)
        self.offset=np.column_stack([rng.uniform(-.004,.004,M),((i%48)-23.5)*.00209, .001+(i//48)*.00208])
        self.offset+=rng.normal(0,.000055,self.offset.shape)
        self.line=np.linspace(-.123,.123,25)[None,:,None]*np.array([1.,0,0])
        self.x=np.ascontiguousarray(DRY+self.offset[:,None,:]+self.line)
        self.v=np.zeros_like(self.x)
        self.group=i%4
        self.loc=np.full(M,-2) # -2 tray, -1 pot, 0 skillet, 1..4 individual dishes
        self.h=0.
        self.load=np.zeros(3)
        self.cross=rng.normal(size=(M,1,3))*[.008,.010,.006]
        self.cross=np.clip(self.cross,-.021,.021)
        self.fan=rng.uniform(-1.4,1.4,(M,1))
        self.g=np.zeros_like(self.x)
        self.band=np.zeros(M)
        self.env=np.zeros((M,10))
        self.clamp=None
    def integrate(self,s,n,plated,bed,rad,frames=None,controls=None,dest=None):
        times=s.tick*.05+np.arange(n)*.05/n
        self.f.batch(M,self.x,self.v,self.g,self.band,self.env,float(self.h),float(s.coat),.05/n,
                     times,self.load,self.idle if controls is None else controls,self.fork.contacts,
                     self.fork.stats,self.radius,n,int(plated),int(controls is not None),
                     int(dest is not None),self.idle if dest is None else dest,
                     0 if bed is None else len(bed),self.idle if bed is None else bed,rad,
                     int(frames is not None),self.idle if frames is None else frames,self.jaw_impulse)
    def step(self,s):
        self.load.fill(0)
        self.jaw_impulse.fill(0)
        dry=s.action=='dry'
        if (self.loc==-2).all() and not dry:return
        active=s.action in ['dry','lift','toss']
        ids=(self.group==s.which) if not dry else np.ones(M,bool)
        self.band.fill(0)
        env=self.env
        env.fill(0)
        wet=self.loc==-1
        env[wet,:6]=[*POT,.14,.116,s.level()]
        pan=self.loc==0
        env[pan,:5]=[*s.pan,.131,.065]
        env[pan,7:10]=s.panv
        if s.action=='toss':
            env[pan,6]=3.7*np.sin(s.age*.19)
        for k,p in enumerate(PLATES):
            env[self.loc==k+1,:5]=[*p,.113,.029]
        if dry and self.loc[0]==-2:env[:,:5]=[*DRY,.0,.06]
        if active:
            if s.age==0:
                self.squeeze.fill(0.)
                self.clamp=self.x[ids].copy()
                self.anchor=self.clamp[:,12].mean(0)
                self.lastangle=0.
            u=s.u
            if u<.855:
                # Compliant narrow grip. Outside the jaws, ends fall freely.
                a=s.tool
                grab=np.clip((u-.055)/.16,0,1)
                tilt=s.theta
                R=np.array([[np.cos(tilt),np.sin(tilt),0],[-np.sin(tilt),np.cos(tilt),0],[0,0,1]])
                if dry:
                    profile=self.offset[:,None,:]+self.line-[0,0,.008]
                    self.band[:]=12
                else:
                    cross=self.cross[ids].copy()
                    if s.effector=='tongs':
                        cross[:,:,1]=np.clip(cross[:,:,1],-.015,.015)
                        cross=cross@R
                    profile=cross+self.line@R
                    profile=profile.copy()
                    profile[:,:,1]+=self.line[0,:,0]*self.fan[ids]*.34
                    # Keep the driven grip inside the loaded paddles.
                    cap=max(.001,s.opening-.00330-self.radius.max())
                    lateral=profile[:,:,:2]@R[1,:2]
                    profile[:,:,:2]+=(np.clip(lateral,-cap,cap)-lateral)[:,:,None]*R[1,:2]
                    self.band[ids]=2
                self.g[ids]=a+(1-grab)*(self.clamp-self.anchor)+grab*profile
                # The bounded compliant bundle clamp engages after actual
                # two-sided compression, and releases as the fixture opens.
                if u<.055 or not self.squeeze.all():self.band.fill(0)
                if self.squeeze.all() and u>.21 and u<.65 and s.action!='toss':
                    env[ids,:6]=[0,0,.925,0,.08,0]
                if self.squeeze.all() and u>=.65:
                    if dry:env[ids,:6]=[*POT,.14,.116,s.level()]
                    if s.action=='lift':env[ids,:6]=[*s.pan,.131,.065,0]
            elif self.squeeze.all() and self.loc[ids][0]!=(dest:=(-1 if dry else 0)):
                center=POT if dry else PLATES[s.which] if dest>0 else s.pan
                inside=np.linalg.norm(self.x[ids,12,:2]-center[:2],axis=1)<.125
                self.loc[np.where(ids)[0][inside]]=dest
                env[ids,:6]=[*center,.14 if dry else .113 if dest>0 else .131,.116 if dry else .029 if dest>0 else .065,s.level() if dry else 0.]
        # Pack the selected bite location with its half-width. Centre
        # nodes are used for the straight dry bundle and the tong lifts.
        self.band[self.band>0]+=16*32
        n=8
        pad=s.effector=='tongs'
        rad=.00092+.00045*self.h+.000118*s.coat
        if pad:
            mass=.350+.001*(s.uptake+s.coat*(s.poured*250+s.added+s.drop+50*s.melt+1.25*(s.render@s.fat)))
            pose=np.array([*s.tool,s.theta,s.opening,mass])
            if s.age==0 or self.frame is None:self.frame=pose.copy()
        bed=None
        if pan.any():
            m=s.hit & ~s.hold
            scale=1-.16*s.loss[m]
            bed=np.ascontiguousarray(np.column_stack((s.pork[m,:2],s.pork[m,2]+.00535*scale,np.cos(s.angle[m]),np.sin(s.angle[m]),.0055*scale)))
        self.radius[:]=emulsion.radii(s)
        if s.action=='twist':
            self.fork.step(s,PLATES[s.which],bed,rad)
            return
        frames=self.frame+(pose-self.frame)*(np.arange(1,n+1)[:,None]/n) if pad else None
        self.integrate(s,n,np.all(self.loc>0),bed,rad,frames=frames)
        if pad:
            self.frame=pose
            self.squeeze+=self.jaw_impulse[3:5]
        self.load[0]/=n
