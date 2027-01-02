"""Vertical contact for 29 fragments per pinch. Horizontal slip at the wall."""
import ctypes as c
from pathlib import Path
import subprocess
import numpy as np
from stations import profile
import plating
from functools import lru_cache

MESH=np.dtype([('v',np.uintp),('f',np.uintp),('n','i4'),('nf','i4'),('owner','i4'),
               ('R','d',(3,3)),('pos','d',3)],align=True)

@lru_cache(maxsize=1)
def library():
    src=Path(__file__).with_suffix('.cpp')
    lib=src.with_name('libmeal.so')
    if not lib.exists() or max(src.stat().st_mtime,src.with_name('supports.h').stat().st_mtime)>lib.stat().st_mtime:
        subprocess.run(['c++','-O3','-march=native','-fno-math-errno','-ffp-contract=off','-std=c++17','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
    a=c.CDLL(str(lib));P=c.c_void_p;I=c.c_int
    a.liquid_pixels.argtypes=[P,P,I,P,P,P,I,P,P];a.liquid_pixels.restype=None
    a.noodle_color.argtypes=[I,P,c.c_double,I,P,c.c_double,P,P,P,P];a.noodle_color.restype=None
    a.crust.argtypes=[P,P,c.c_double,I,P,P,P,P,P];a.crust.restype=None
    a.bend.argtypes=[P,P,P,P,I,c.c_double,I];a.bend.restype=None
    a.bed.argtypes=[c.c_double,P,I,P,P,P,I,I,I,P];a.bed.restype=None
    a.add_batch.argtypes=[P,P,I,P];a.add_batch.restype=None
    a.slide_wall.argtypes=[P,I]+[c.c_double]*5;a.slide_wall.restype=None
    a.begin_bowl.restype=P
    a.begin_bowl.argtypes=[c.c_double,P,I,I]
    a.lowest.argtypes=[P,P,P,I];a.lowest.restype=c.c_double
    a.wet_volume.argtypes=[P,I]+[c.c_double]*8+[P,P];a.wet_volume.restype=None
    a.plate_layers.argtypes=[P,I,c.c_double,P,P];a.plate_layers.restype=None
    a.project.argtypes=[P,P,P,I]+4*[c.c_double]+[P,P,P];a.project.restype=None
    a.add_pose.argtypes=[P,P,I,P,I,I,P,P,P];a.add_pose.restype=None
    a.tint.argtypes=[I,P,P,c.c_double,P,P,I,P,P];a.tint.restype=None
    a.mesh_normals.argtypes=[P,P,I,I,P];a.mesh_normals.restype=None
    a.section.argtypes=[P,P,P,P,P,P,P,I];a.section.restype=None
    a.clearance.argtypes=[P,P,I]+[c.c_double]*4;a.clearance.restype=None
    a.press_surface.argtypes=[P,I]+[c.c_double]*4+[P];a.press_surface.restype=None
    for op,keys in [(a.end_bowl,[P]),(a.settle,[P,P,P,I,I,I,P])]:
        op.argtypes=keys;op.restype=None
    return a

def drape(p,side,names,level,started=None):
    # A pinch keeps one mass, force, velocity and angular momentum in PhysX.
    # Its deformable skin can separate vertically once the pinch lands.
    chips=[n for n in names if n.startswith('crushed_peanuts') and n in p.grain_contacts]
    if not chips:return {}
    def xyz(n):
        return p.rot[n].apply(p.seated[n][0])+p.pos[n]-p.pos[side]
    surfaces=p.k.deforming_faces
    q=np.ascontiguousarray(np.vstack([xyz(n) for n in chips]),dtype='d').reshape(-1,170,3)
    lib=library()
    lib.slide_wall(q.ctypes.data,len(q),level-.007,*profile(side))
    # Ascending initial height determines which chips receive the next.
    order=np.argsort(q[:,:,2].mean(1),kind='stable')
    q=np.ascontiguousarray(q[order]);info=np.zeros((len(q),6))
    # Effective bulk density for loose, porous fragments in stock, g/ml.
    rho=.84
    info[:,0]=level-q[:,:,2].min(1)-rho*np.ptp(q[:,:,2],axis=1)
    minimum=float(np.min(q[:,:,2].min(1)+info[:,0]))
    batch=np.empty(len(names),MESH)
    count=0
    for i,n in enumerate(names):
        if n.startswith('crushed_peanuts') or p.seated[n][2].high<minimum-1.e-9:continue
        v=p.seated[n][0];f=surfaces[n]
        assert v.dtype==np.float32 and v.flags.c_contiguous and f.dtype==np.int32 and f.flags.c_contiguous
        batch[count]=(v.ctypes.data,f.ctypes.data,len(v),len(f),i,p.rotation_matrix(n),p.pos[n])
        count+=1
    origin=np.ascontiguousarray(p.pos[side],dtype='d')
    f=surfaces[chips[0]][:160]
    args=minimum,batch.ctypes.data,count,origin.ctypes.data,q.ctypes.data,f.ctypes.data,170,len(f),len(q),info.ctypes.data
    if started is not None:started.set()
    lib.bed(*args)
    inv=np.argsort(order)
    result={}
    for i,n in enumerate(chips):
        ids=inv[i*29:(i+1)*29]
        R=p.rotation_matrix(n);delta=p.pos[n]-p.pos[side]
        v,z,stats=plating.seat((q[ids].reshape(-1,3)-delta)@R,R,delta,profile(side))
        support=[]
        for index in ids:
            dz,shift,owner,hit,slide_x,slide_y=info[index];owner=int(owner)
            surface='broth' if owner<0 else names[owner] if owner<10000 else chips[order[owner-10000]//29]+'/'+str(order[owner-10000]%29)
            support.append([surface,int(hit),float(shift),float(slide_x),float(slide_y)])
        stats['fragment_support_point_dz_dx_dy_m']=support
        p.seated[n]=v,z,stats
        mass=p.food[n]['lots'].sum()
        h=z.reshape(29,-1);height=h.min(1);span=np.ptp(h,axis=1)
        result[n]=[(n,float(base),float(depth),mass/(rho*29)) for base,depth in zip(height,span)]
    return result

def immersed_color(rgb,heights,level,k,body,noodles):
    h=np.ascontiguousarray(heights,dtype='d')
    c=np.ascontiguousarray(rgb,dtype='d')
    k=np.ascontiguousarray(k,dtype='d');body=np.ascontiguousarray(body,dtype='d')
    assert c.shape==(len(h),3) and k.size==body.size==3
    out=np.empty(c.shape,dtype='f')
    stats=np.empty(3)
    library().tint(len(h),h.ctypes.data,c.ctypes.data,level,k.ctypes.data,body.ctypes.data,
                   int(noodles),out.ctypes.data,stats.ctypes.data)
    return out,stats

def noodle_color(raw,soft,h,optics):
    assert raw.dtype==np.float32 and raw.flags.c_contiguous and raw.shape[1]==3
    z=k=body=None
    level=0.
    if optics is not None:
        level,k,body=optics
        assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in (h,k,body))
        assert len(h)==len(raw) and k.size==body.size==3
        z,k,body=h.ctypes.data,k.ctypes.data,body.ctypes.data
    result=np.empty_like(raw);stats=np.empty(3)
    library().noodle_color(len(raw),raw.ctypes.data,soft,int(isinstance(soft,np.float64)),
                           z,level,k,body,result.ctypes.data,stats.ctypes.data)
    return result,stats

def wet_volume(side,items,liquid,displaced):
    import math,dip
    a,b,z0,z1=profile(side)
    limits=(b-a)/(z1-z0)
    batch=np.asarray([s[1:] for s in items],dtype='d')
    terms=np.empty(len(items));out=np.empty(2)
    library().wet_volume(batch.ctypes.data,len(items),liquid,displaced,a,limits,z0,z1,a**3,math.pi*dip.area_factor(side),terms.ctypes.data,out.ctypes.data)
    return out[0],out[1],terms

LAYERS=np.dtype([('z',np.uintp),('rgb',np.uintp),('colour',np.uintp),('stats',np.uintp),
                 ('v',np.uintp),('faces',np.uintp),('normals',np.uintp),('n','i4'),('m','i4')],align=True)

class Layers:
    def __init__(self,optics,size):
        self.height,k,body=optics
        self.k=np.ascontiguousarray(k,dtype='d')
        self.body=np.ascontiguousarray(body,dtype='d')
        self.records=np.empty(size,dtype=LAYERS)
        self.owned=[]
    def add(self,rgb,z,v,faces,normal):
        rgb=np.ascontiguousarray(rgb,dtype='d');z=np.ascontiguousarray(z,dtype='d')
        assert rgb.shape==(len(z),3) and self.k.size==self.body.size==3
        out=np.empty(rgb.shape,dtype='f');stats=np.empty(3)
        if normal is not None:
            assert v.dtype==np.float32 and v.flags.c_contiguous and v.shape==rgb.shape
            assert faces.dtype==np.int32 and faces.flags.c_contiguous and faces.shape[1]==4
            assert normal.dtype==np.float32 and normal.flags.c_contiguous and normal.shape==v.shape
            data=v.ctypes.data,faces.ctypes.data,normal.ctypes.data
        else:data=(0,0,0)
        self.records[len(self.owned)]=(z.ctypes.data,rgb.ctypes.data,out.ctypes.data,stats.ctypes.data,*data,len(z),len(faces))
        self.owned.append((z,rgb,out,stats,v,faces,normal))
        return out,stats
    def run(self):
        library().plate_layers(self.records.ctypes.data,len(self.owned),self.height,self.k.ctypes.data,self.body.ctypes.data)
