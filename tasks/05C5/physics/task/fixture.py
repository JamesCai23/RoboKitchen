"""Small contiguous arrays for the drive, independent of the PhysX integrator."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import numpy as np

def prepare(runtime):
    global kernel
    path=Path(runtime)/'mousse_fixture.so'
    subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',
                    str(Path(__file__).with_suffix('.cpp')),str(Path(__file__).with_name('thermal.cpp')),'-o',str(path)],
                   check=True,env=dict(os.environ,TMPDIR=str(runtime)))
    # Tiny loops over eight bodies. Keep the GIL for this synchronous call.
    kernel=ct.PyDLL(str(path))
    F=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
    D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    kernel.fixture.argtypes=[ct.c_int]*3+[D,F,F,D,D]
    kernel.tooth.argtypes=[ct.c_int]*3+[F,F,D,D,D]
    kernel.fixture.restype=kernel.tooth.restype=None

class Drive:
    def __init__(self,n):
        self.n=n
        self.param=np.empty((n,12))
        self.commands=np.empty((2,n,3))
        self.contact=np.empty((5,3))
        # Consecutive samples for this tick only. These are measurements
        # and force histories, never integration inputs to a later control.
        self.history=np.empty((12,4,n,3))
        self.velocity=np.empty((13,n,6),np.float32)
        self.points=np.empty((12,n,3),np.float32)

    def summarize(self,p,dt):
        """Reduce the measured substeps in time order before material/audio use."""
        count=p.steps
        h=dt/count
        f,tau,external,couples=self.history[:count].transpose(1,0,2,3)
        before=self.velocity[:count]
        after=self.velocity[1:count+1]
        # Preserve float32 velocity differences and the prior order of
        # additions to accumulated work. No force feedback depends on these sums.
        work=(np.sum(f*before[:,:,:3],axis=2)+np.sum(tau*before[:,:,3:],axis=2))*h
        work[0]+=p.work
        p.work[:]=np.add.accumulate(work,axis=0)[-1]
        J=p.m*(after[:,:,:3]-before[:,:,:3])-h*(f+external)
        J[:,:,2]+=h*p.m[:,0]*9.81
        p.support[:]=np.add.accumulate(J/dt,axis=0)[-1]
        for dest,values in ((p.drive,f),(p.external,external),(p.external_tau,couples)):
            dest[:]=np.add.accumulate(values/count,axis=0)[-1]
        closing=np.maximum(0.,-before[:,:,2])
        for k,j in zip(*np.nonzero((closing>.023)&(J[:,:,2]>.00015))):
            p.impacts.append(dict(body=p.names[j],time_s=(int(k)+.5)*h,point_m=self.points[k,j].copy(),
                impulse_Ns=J[k,j,2],approach_m_s=closing[k,j],energy_J=.5*closing[k,j]*J[k,j,2]))

    def configure(self,p):
        a=self.param
        a[:,:3]=p.target
        a[:,3:6]=p.inertia
        a[:,6]=p.m[:,0]
        a[:,7]=p.cap/a[:,6]-9.81
        a[:,8]=p.cap
        a[:,9]=p.inertia.min(1)*3000.
        a[:,10]=p.on

    def command(self,pose,vel,error,bar=-1,grater=-1):
        if pose.shape!=(self.n,7) or vel.shape!=(self.n,6) or error.shape!=(self.n,3):
            raise ValueError('invalid measured body vectors')
        kernel.fixture(self.n,bar,grater,self.param,pose,vel,error,self.commands)
        return self.commands

    def tooth(self,bar,grater,tray,pose,vel,rotation,offset):
        if rotation.shape!=(self.n,3,3) or offset.shape!=(3,):
            raise ValueError('invalid contact transform')
        kernel.tooth(bar,grater,tray,pose,vel,rotation,offset,self.contact)
        # rasp_step retains relative coordinates for each separate audio hit.
        return self.contact.copy()

# SciPy 1.17 wraps every small Rotation operation in array namespace,
# broadcasting and dtype dispatch. Use its identical compiled NumPy kernels
# on the fixed (actors,4) batch between fetches. Fall back to public APIs
# for other builds and whenever the shafts need a Rotation object.
from scipy.spatial.transform import Rotation
try:
    from scipy.spatial.transform import _rotation_cy as _cy
except ImportError:
    _cy=None

def feedback_rotation(pose,goal,need_matrix):
    if _cy is None:
        r=Rotation.from_quat(pose[:,3:])
        return (-r.as_rotvec() if goal is None else (goal*r.inv()).as_rotvec(),
                r.as_matrix() if need_matrix else None)
    q=_cy.from_quat(pose[:,3:].astype(np.float64),normalize=True,copy=False)
    matrix=_cy.as_matrix(q) if need_matrix else None
    if goal is None:
        return -_cy.as_rotvec(q),matrix
    delta=_cy.compose_quat(goal,_cy.inv(q))
    return _cy.as_rotvec(_cy.from_quat(delta,normalize=True,copy=False)),matrix

def rotation_target(goal):
    return goal if _cy is None else goal.as_quat()
