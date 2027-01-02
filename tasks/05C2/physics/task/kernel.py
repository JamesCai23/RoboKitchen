import ctypes as ct
from pathlib import Path
import os, subprocess
import numpy as np

class Kernel:
    def __init__(self,s,pot,board,dishes,probes):
        library=Path.cwd()/'salad_contact104.so'
        if not library.exists():
            subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',
                            str(Path(__file__).with_name('contacts.cpp')),'-o',str(library)],
                            check=True,env=dict(os.environ,TMPDIR=str(Path.cwd())))
        self.lib=ct.CDLL(str(library))
        self.call=self.lib.forces
        self.call.restype=None
        self.call.argtypes=[ct.POINTER(ct.c_void_p),ct.c_int,ct.c_int,ct.c_int,ct.c_double]
        self.steel=len(probes)
        self.result=np.zeros(2)
        self.damping=np.zeros(32)
        self.rot=np.zeros((32,3,3))
        self.turn=np.zeros((3,3))
        self.f=np.zeros_like(s.p)
        self.vars=[s.p,s.v,self.f,s.effective,s.axes,s.rad,s.offset,s.sign,s.crush,s.landed,
            s.cut,s.hold,self.rot,s.angle,s.spin,s.contact,s.pair_shear,s.pair_slide,s.wall_shear,
            s.walls,s.base_shear,s.lastsupport,s.support_load,s.immersion,s.sfx,np.array([pot,board]),
            np.array([[*c,r,R,h] for c,r,R,h in dishes]),probes,self.turn,
            s.sp_gap,s.sp_peak,s.sp_J,s.contact_total,s.carry,s.tick_slip,s.tick_rub,
            s.max_slip_speed,s.fold_peak,s.core,s.soft,s.fold_min_margin,s.bearing,self.result,s.ground,self.damping]
        for i,v in enumerate(self.vars):
            assert v.dtype==(np.bool_ if i in (10,11,33) else np.float64) and v.flags.c_contiguous,(i,v.shape,v.dtype)
        self.ptr=(ct.c_void_p*len(self.vars))(*(v.ctypes.data for v in self.vars))
    def step(self,s,f,orientation,turn):
        self.rot[:]=orientation
        self.turn[:]=turn
        self.f[:]=f
        self.call(self.ptr,int(s.cut.all() and not s.hold[:32].all()),s.mode=='fold',self.steel,s.tiltvel)
        f[:]=self.f
        s.spoon_torque,s.max_overlap=self.result
