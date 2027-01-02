"""Private build, loaded only from this runtime's scratch directory."""
import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
from .spec import HOT,COLD,TOOLS,CUPS

D=ct.c_double
P=ct.c_void_p
def build(directory):
    global lib
    target=Path(directory).resolve()/'kernels.so'
    cmd=['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(Path(__file__).with_suffix('.cpp')),'-o',str(target)]
    subprocess.run(cmd,check=True)
    # These tiny synchronous arithmetic calls operate on a few dozen rows.
    # Avoid a GIL handoff for each one. PhysX and Hydra keep their own fences.
    lib=ct.PyDLL(str(target))
    lib.service.argtypes=[P,D,D,D,D,P,P]
    lib.service.restype=ct.c_int
    lib.impulse.argtypes=[ct.c_int,D]+[P]*6
    lib.impulse.restype=None
    lib.fetched.argtypes=[ct.c_int,D]+[P]*10
    lib.fetched.restype=ct.c_int
    lib.reactions.argtypes=[ct.c_int]*4+[D]+[P]*7
    lib.reactions.restype=ct.c_int
    lib.loads.argtypes=[D,D]+[ct.c_int]*3+[P]*15+[D]
    lib.loads.restype=None
    lib.transfer.argtypes=[P,D,D]+[P]*13
    lib.handles.argtypes=[D,D,ct.c_int,ct.c_int,D,D]+[P]*14
    lib.transfer.restype=lib.handles.restype=None
    lib.albedo.argtypes=[ct.c_int,P,P,D,D,P]
    lib.lamina.argtypes=[ct.c_int,P,P,P,ct.c_int,P,P,D,D,P]
    lib.albedo.restype=lib.lamina.restype=None
    return cmd

def ptr(a,shape,dtype=np.float64):
    assert a.dtype==dtype and a.flags.c_contiguous and a.shape==shape,(a.shape,a.dtype,shape)
    return a.ctypes.data

def bind_thermal(s):
    # Compare owner identity to allow for independently copied thermal branches.
    if getattr(s,'owner',None)!=id(s):
        s.water=np.empty(7)
        s.buffers=[ptr(s.water,(7,)),ptr(s.mass,(12,)),ptr(s.width,(12,)),
              *[ptr(a,(12,6)) for a in (s.T,s.set,s.peak)],ptr(s.cover,(2,12)),
              *[ptr(a,(12,)) for a in (s.immersion,s.quench,s.film,s.denatured_loss)],ptr(HOT,(3,)),ptr(COLD,(3,))]
        s.owner=id(s)
    s.water[:]=s.hot,s.cold,s.hot_g,s.cold_g,s.vapour,s.drained,s.evap_rate

def thermal(s,pos,dt,power):
    bind_thermal(s)
    lib.transfer(ptr(pos,(12,3)),dt,power,*s.buffers)
    s.hot,s.cold,s.hot_g,s.cold_g,s.vapour,s.drained,s.evap_rate=s.water.tolist()
    s.heat_W=power

order=TOOLS+CUPS
def inputs(e):
    n=len(e.mass)
    assert len(order)==12 and set(order)==set(e.goal)
    if not hasattr(e,'record'):
        e.record=np.empty((12,9))
        e.servos=[ptr(e.hand,(12,),np.int64)]
        e.parameters=[ptr(e.mass,(n,)),ptr(e.inertia,(n,3)),ptr(e.arm_kp,(12,1)),ptr(e.arm_kd,(12,1))]
    e.record.fill(0.)
    e.targets=np.array([e.goal[t] for t in order],float)
    e.previous=np.array([e.goal_prev[t] for t in order],float)
    e.angle_set=np.array([e.angles.get(t,0.) for t in order],float)
    e.command=[*e.servos,ptr(e.targets,(12,3)),ptr(e.previous,(12,3)),ptr(e.angle_set,(12,)),*e.parameters]

def bind_feedback(e):
    # Both velocity buffers live for the lifetime of the episode. Their roles
    # swap immediately after *each* native fetch, including free travel.
    if hasattr(e,'feedback'):return
    n=len(e.mass)
    e.instant=np.empty((n,3))
    e.feedback={}
    for old,now in [(e.vel,e.prev_vel),(e.prev_vel,e.vel)]:
        e.feedback[id(now)]=(
            (ptr(e.pos,(n,3)),ptr(now,(n,6)),ptr(e.tf,(n,7),np.float32),
             ptr(e.forces,(n,3)),ptr(e.moments,(n,3)),ptr(e.record,(12,9))),
            (ptr(e.food,(36,),np.int64),ptr(e.mass,(n,)),ptr(e.pos,(n,3)),ptr(now,(n,6))),
            (ptr(e.mass,(n,)),ptr(e.forces,(n,3)),ptr(old,(n,6)),ptr(now,(n,6)),
             ptr(e.instant,(n,3)),ptr(e.contact_impulse,(n,3))))
    e.contact_buffers={}

def handles(e,dt,t,support):
    lib.handles(dt,t,e.docked,e.stage.startswith('fork_'),e.basket_payload,support,
                *e.command,*e.feedback[id(e.vel)][0])

def impulse(e,h):
    lib.impulse(len(e.mass),h,*e.feedback[id(e.vel)][2])
    return e.instant

def fetched(e,h,tf,vel):
    # The native view owns its input arrays. Bind storage, never their
    # contents. Refresh both bindings whenever either array is replaced.
    n=len(e.mass)
    entry=getattr(e,'read_buffers',None)
    if entry is None or entry[0] is not tf or entry[1] is not vel:
        # Preserve the original strided copy path on a different frontend.
        if (not tf.flags.c_contiguous or not vel.flags.c_contiguous or
                tf.dtype!=np.float32 or vel.dtype!=np.float32):
            e.tf[:]=tf
            e.pos[:]=tf[:,:3]
            e.vel,e.prev_vel=e.prev_vel,e.vel
            e.vel[:]=vel
            if not np.isfinite(e.pos).all():raise FloatingPointError('nonfinite native transforms')
            return impulse(e,h)
        entry=e.read_buffers=(tf,vel,(ptr(tf,(n,7),np.float32),ptr(vel,(n,6),np.float32),
                              ptr(e.tf,(n,7),np.float32),ptr(e.pos,(n,3))))
    e.vel,e.prev_vel=e.prev_vel,e.vel
    if not lib.fetched(n,h,*entry[2],*e.feedback[id(e.vel)][2]):
        raise FloatingPointError('nonfinite native transforms')
    return e.instant

def observe(e):
    for name,row in zip(order,e.record.tolist()):
        if row[2]:e.force_log['handle '+name]=[*row[:3],24. if name=='basket' else 15.,row[3:6]]
        if row[8]:e.torques['handle '+name]=[*row[6:],.18]

def albedo(raw,band,outer,internal):
    n=len(raw)
    rgb=np.empty((n,3),dtype='f')
    lib.albedo(n,ptr(raw,(n,3)),ptr(band,(n,)),outer,internal,rgb.ctypes.data)
    return rgb

def lamina(base,free,pos,j,wet,load):
    from .spec import HEIGHT,RADII
    pts=np.empty_like(base)
    n=len(base)
    lib.lamina(n,ptr(base,(n,3)),ptr(free,(n,)),ptr(pos,(36,3)),j,
               ptr(HEIGHT,(6,)),ptr(RADII,(6,)),wet,load,pts.ctypes.data)
    return pts

def bind_loads(e):
    from .spec import NAMES,NEST_BORE
    if not hasattr(e,'wet_log'):
        e.wet_log=np.empty((12,6))
        e.carried=np.zeros(12,'u1')
        e.fills=np.empty((len(e.mass),6))
        e.payload=np.empty(2)
        s=e.tissue
        e.load_args=[ptr(s.cover,(2,12)),ptr(s.denatured_loss,(12,)),ptr(s.film,(12,)),
            ptr(e.carried,(12,),np.uint8),*[ptr(a,(12,)) for a in [e.first_wet,e.last_wet,e.first_chill]],
            ptr(e.forces,(len(e.mass),3)),ptr(e.wet_log,(12,6)),ptr(e.fills,(len(e.mass),6)),
            ptr(e.payload,(2,)),NEST_BORE]
    e.carried.fill(0)
    for name in e.held:
        if name in NAMES:e.carried[NAMES.index(name)]=1
    e.wet_log.fill(0)
    for i,(j,v,_) in enumerate(e.fluid_loads):
        e.fills[i]=j,*v,0.,0.

def apply_loads(e,dt):
    lib.loads(dt,e.material_time,e.idx['basket'],e.docked,len(e.fluid_loads),
              *e.feedback[id(e.vel)][1],*e.load_args)
    e.basket_payload,support=e.payload.tolist()
    return support

def observe_loads(e):
    from .spec import NAMES
    for name,log in zip(NAMES,e.wet_log.tolist()):
        if log[2]:e.force_log['water / '+name]=[*log[:3],.35,log[3:]]
    for i,(_,_,log) in enumerate(e.fluid_loads):
        log[1]=float(e.fills[i,4])
        log[2]=float(e.fills[i,5])

def reactions(e,h,final=False):
    for view,order,bite in e.reaction_views:
        data=view.get_contact_data(h)
        if final:e.last_patches[id(view)]=data
        force,_,normal,_,count,first=data
        if not e.stage.startswith(('fork','released')):bite=-1
        # A native view refills the same six arrays on every query.
        # Rebind on any buffer change. Never cache contact values.
        entry=e.contact_buffers.get(id(view))
        if (entry is None or entry[0] is not force or entry[1] is not normal or
                entry[2] is not count or entry[3] is not first):
            r,c=count.shape
            n=force.size
            args=(ptr(order,(r,),np.int64),ptr(force,(n,1),np.float32),
                  ptr(normal,(n,3),np.float32),ptr(count,(r,c),np.uint32),
                  ptr(first,(r,c),np.uint32),ptr(e.bearing,(36,)),ptr(e.bite_pairs,(c,)))
            entry=e.contact_buffers[id(view)]=(force,normal,count,first,r,c,n,args)
        if not lib.reactions(entry[4],entry[5],bite,entry[6],h,*entry[7]):
            raise RuntimeError('native contact buffer overflow')

class ServiceData(ct.Structure):
    # All pointers refer to episode-owned arrays, except off and log which
    # live with the command for the duration of this control interval.
    _fields_=[(name,ct.c_int) for name in ('n','basket','dock','fork','fills','bite','tool')]+[
        (name,P) for name in ('pos','tf','force','moment','hand','goal','prev','angles','mass',
         'inertia','kp','kd','record','food','held','first','last','chill','wet','fill','payload',
         'off','log','water','grams','width','T','coag','peak','cover','immersed','quenched',
         'film','loss','hot','cold')]+[('bore',D)]

class Service:
    def __init__(self,e,dt):
        from .spec import NEST_BORE
        self.dt=dt
        self.bite=-1
        tool=-1
        self.off=np.zeros(3)
        self.log=np.zeros(10)
        self.slip=np.zeros(3)
        self.slip_ptr=ptr(self.slip,(3,))
        if e.held:
            from scipy.spatial.transform import Rotation
            self.name,(self.tool,offset)=next(iter(e.held.items()))
            self.off[:]=offset
            self.bite=e.idx[self.name]
            tool=e.idx[self.tool]
            self.rotation=Rotation.from_quat
            self.inverse=Rotation.from_quat(e.jaw_rot[self.name]).inv()
        s=e.tissue
        bind_thermal(s)
        n=len(e.mass)
        self.data=ServiceData(n,e.idx['basket'],e.docked,e.stage.startswith('fork_'),
             len(e.fluid_loads),self.bite,tool,ptr(e.pos,(n,3)),ptr(e.tf,(n,7),np.float32),
             ptr(e.forces,(n,3)),ptr(e.moments,(n,3)),*e.command,ptr(e.record,(12,9)),
             ptr(e.food,(36,),np.int64),*e.load_args[3:7],*e.load_args[8:11],
             ptr(self.off,(3,)),ptr(self.log,(10,)),*s.buffers,NEST_BORE)
        self.ref=ct.byref(self.data)

    def apply(self,e,frac):
        if self.bite>=0:
            self.slip[:]=(self.rotation(e.tf[self.bite,3:7])*self.inverse).as_rotvec()
        e.material_time+=self.dt
        # The velocity pointer alternates immediately after every fetch.
        if not lib.service(self.ref,self.dt,frac,e.material_time,e.power,e.feedback[id(e.vel)][0][1],self.slip_ptr):
            raise RuntimeError(f'grip lost {self.name}')

    def observe(self,e):
        s=e.tissue
        s.hot,s.cold,s.hot_g,s.cold_g,s.vapour,s.drained,s.evap_rate=s.water.tolist()
        s.heat_W=e.power
        e.basket_payload=float(e.payload[0])
        if self.bite>=0:
            q=self.log.tolist()
            e.grip_load=q[0]
            e.force_log[self.tool+' jaws / '+self.name]=[*q[:4],q[4:7]]
            e.torques['bite '+self.name]=[q[7],q[8],q[2],q[9]]
