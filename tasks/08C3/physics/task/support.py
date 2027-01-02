"""Shared physical and rendered plate profiles. Heights in metres."""
import numpy as np
import ctypes as ct
from weakref import finalize
from .solver import lib,ptr,PLATES,LO,HI,KIND,SUPPORT,LOAD
from .geometry import combine

def ware(r=.131,h=.023,profile=None):
    if profile is None:
        profile=[(.002,.001),(.49*r,.001),(.64*r,.003),(.90*r,.58*h),
                 (r,.95*h),(.995*r,h),(.963*r,h+.0008),(.94*r,.94*h),(.82*r,.53*h),(.61*r,.006),(.42*r,.004),(.002,.004)]
    a=np.arange(72)*np.pi/36
    p=np.concatenate([np.c_[rr*np.cos(a),rr*np.sin(a),np.full(72,z)] for rr,z in profile])
    q=np.arange(len(p)).reshape(-1,72)
    f=np.stack([q[:-1],np.roll(q[:-1],-1,1),np.roll(q[1:],-1,1),q[1:]],-1).reshape(-1,4)
    return p,f,None

lib.new_surfaces.argtypes=[]
lib.new_surfaces.restype=ct.c_void_p
lib.free_surfaces.argtypes=[ct.c_void_p]
lib.free_surfaces.restype=None
lib.install.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ptr,ct.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')]
lib.install.restype=None
lib.inspect.argtypes=[ct.c_void_p,ptr,ct.c_int,ct.c_int,ptr]
lib.inspect.restype=None
lib.inspect_set.argtypes=[ct.c_void_p,ptr,ct.c_int,ct.c_int]
lib.inspect_set.restype=None

def install(k):
    # Final torn shape has been reached before plating. Refit triangles to
    # roll, yaw and displacement during the 240 Hz contact step.
    k.world=lib.new_surfaces()
    finalize(k,lib.free_surfaces,k.world)
    def add(i,p,f):
        triangles=np.ascontiguousarray(f[:,[0,1,2,0,2,3]].reshape(-1,3),dtype=np.int32)
        lib.install(k.world,i,len(p),np.ascontiguousarray(p,dtype=np.float64),len(triangles),triangles)
    for i in range(1,49):
        p,f,c=combine(k.geo[k.names[i]].values())
        if k.b[i,KIND]==3:p[:,2]*=sum(k.b[i,LO:HI+1])/np.ptp(p[:,2])
        add(i,p,f)
    p,f,_=ware()
    for j,plate in enumerate(PLATES):add(49+j,p+plate,f)

def witness(k,below,above):
    v=np.empty(6)
    lib.inspect(k.world,k.b,below,above,v)
    low=k.names[below] if below<49 else 'Plate'+str(below-48)
    data=dict(below=low,above=k.names[above],overlap=bool(v[0]>=0))
    if v[0]>=0:
        data.update(triangle_ids=v[:2].astype(int).tolist(),xy_m=v[2:4].tolist(),
                    surface_z_m=v[4:].tolist(),gap_mm=1000*(v[5]-v[4]))
    return data

def audit(k):
    a,b=[k.ix[name] for name in ('breastA_04','breastB_04')]
    lib.inspect_set(k.world,k.b,a,b)
    contacts=[]
    for i in range(1,49):
        who=int(k.b[i,SUPPORT])
        if not (1<=who<=48 or -10<=who<=-7):continue
        contacts.append(dict(**witness(k,who if who>0 else 49-7-who,i),own_load_N=k.b[i,LOAD]))
    pair=witness(k,b,a)
    pair.update(support_reported=bool(k.b[a,SUPPORT]==b),
                centers_m=k.p[[b,a]].tolist())
    return dict(tick=k.tick,pair=pair,contacts=contacts)
