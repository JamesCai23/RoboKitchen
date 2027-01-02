"""Compliant spoon load, two-sided slit contact and elastic hinge, SI units."""
import numpy as np
from math import sqrt
import ctypes as ct
from functools import cache

@cache
def kernel():
    from .fast import lib
    step=lib.compress_pockets
    step.argtypes=[ct.c_void_p]*3+[ct.c_double]*3+[ct.c_int]*2+[ct.c_void_p]
    step.restype=ct.c_double
    return step

def mag(v):
    return sqrt(float(v@v))

def cap(v,limit):
    return v*min(1.,limit/(mag(v)+1.e-12))

def smooth(x):
    x=max(0.,min(x,1.))
    return x*x*(3-2*x)

class Packing:
    def __init__(self):
        self.spoon=np.zeros(3)
        self.walls=np.zeros((6,2))
        self.shear=np.zeros((6,3))
        self.open_N=np.zeros(6)
        self.press_Ns=np.zeros(6)
        self.hinge_work=np.zeros(6)
        self.rate=np.zeros(6)
        self.captured=np.zeros(6,bool)
        self.scrub=0.
        self.peak=np.zeros(6)
        self.adhesion_N=np.zeros(6)
        self.reg=np.zeros(6)
    def record(self):
        return dict(on_spoon_N=-self.spoon,spoon_on_food_N=self.spoon,wall_N=self.walls,
                    in_slot=self.captured,sliding_N=self.shear,opening_N=self.open_N,
                    clamp_Ns=self.press_Ns,opening_work_J=self.hinge_work,
                    hinge_mps=self.rate,peak_slip_m=self.peak,shear_limit_N=self.adhesion_N,
                    sliding_J=self.scrub,offset_m=self.reg)
    def scoop(self,b,f,i,tool,dt):
        k=i+6
        r=b.p[k]-b.p[tool]
        v=b.v[k]-b.v[tool]
        # Contact with the inside of the bowl, 2.25 mm below the spoon rim datum.
        err=r-[0.,0.,.007]
        if not b.lift_tool and mag(err)<.003 and b.tack>.35 and b.support[k]>.03:
            b.lift_tool=True
            b.events.append([b.t,'scoop',i,b.mass[k]*1000,b.p[k].copy()])
        if b.lift_tool and not b.shed[i] and mag(err)<.014 and not b.bond[i]:
            self.spoon[:]=cap(-280*err-1.80*v,1.55*b.tack)
        elif b.bond[i] and abs(r[0])<.020 and abs(r[1])<.030 and -.001<r[2]<.012:
            # Friction as the spoon slides out under the clamped mince. Driving
            # the lip up into the mince instead develops a much larger snag.
            lift=max(0.,.0023-r[2])
            b.snag_N=min(3.6,930*max(0.,lift-.001))*b.tack
            # An embedded rim loads in shear until it clears the portion.
            self.spoon[:2]=cap(-4*v[:2]-min(1.,b.snag_N)*220*r[:2],.055+b.snag_N)
            self.spoon[2]=min(.38,42*max(0.,.005-r[2]))
            self.scrub+=max(0.,-float(self.spoon@v))*dt
        f[k]+=self.spoon
        f[tool]-=self.spoon
    def solve(self,b,f,dt,tool,buffers):
        self.spoon.fill(0.)
        self.open_N.fill(0.)
        b.snag_N=0.
        i=b.i
        packing=b.tag=='pack'
        if packing:self.scoop(b,f,i,tool,dt)
        if i>=0 and b.notch[i]>.84 and b.hinge[i]:
            if packing:
                self.open_N[i]=.029*19*(smooth((b.u-.27)/.21)*(1-smooth((b.u-.70)/.045)))
            elif b.tag=='dust':
                self.open_N[i]=.029*19*(smooth((b.u-.25)/.33)*(1-smooth((b.u-.83)/.15)))
        slots,contact,events,_=buffers
        self.scrub=kernel()(slots,contact[12],contact[11],dt,b.tack,self.scrub,
                            i if packing else -1,b.lift_tool,events)
        for j in range(6):
            if not events[2*j]:continue
            bits,gap=int(events[2*j]),events[2*j+1]
            if bits&1:b.events.append([b.t,'entered',j,self.reg[j],gap])
            if bits&2:b.events.append([b.t,'shed',j,self.reg[j],gap])
            if bits&4:b.events.append([b.t,'compressed',j,*self.walls[j],gap,self.reg[j]])

@cache
def support_kernel():
    from .fast import lib
    step=lib.support_forces
    step.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
    step.restype=ct.c_int
    return step

def contact_buffers(b,radius,length):
    # References into solver-owned arrays, valid only inside one Batch.step.
    # p and v are refreshed *in place* from real PhysX tensors after each fetch.
    c=b.contact
    joint=(b.p,b.v,b.angle,b.w,length,b.notch,b.set,b.dust,b.gap,b.pack,b.slip,
           b.bond_load,b.shear_peak,b.strain,b.hinge,b.bond,b.shed,c.captured,
           c.walls,c.shear,c.open_N,c.press_Ns,c.hinge_work,c.rate,c.peak,c.adhesion_N,c.reg)
    fields=(b.p,b.v,b.mass,b.angle,b.soft,b.gap,None,b.bond,b.inpan,b.served,
            b.support,None,None,radius,length,b.landmarks)
    if not b.local:
        for j,x in enumerate(joint):
            assert x.flags.c_contiguous and x.dtype==(np.bool_ if 14<=j<=17 else np.float64)
            assert x.size>={0:36,1:36,18:12,19:18}.get(j,6)
        sizes=(81,81,27,6,6,6,27,6,6,6,27,6,81,6,6,39)
        for i,a in enumerate(fields):
            if a is None:continue
            assert a.flags.c_contiguous and a.size==sizes[i]
            assert a.dtype==(np.bool_ if 6<=i<=9 else np.float64)
    return ((ct.c_void_p*27)(*(x.ctypes.data for x in joint)),
            (ct.c_void_p*16)(*(x.ctypes.data if x is not None else None for x in fields)),
            (ct.c_double*12)(),(ct.c_double*2)())

def supports(b,force,active,dt,buffers):
    _,slots,_,result=buffers
    if not b.local:
        for a,size,dtype in ((active,27,np.bool_),(force,81,np.float64),(b.torque,6,np.float64)):
            assert a.flags.c_contiguous and a.size==size and a.dtype==dtype
    slots[6],slots[11],slots[12]=active.ctypes.data,b.torque.ctypes.data,force.ctypes.data
    b.herb_on=support_kernel()(slots,b.tag=='release',result)
    b.herb_gap=result[0]
    b.rattle+=result[1]*dt
