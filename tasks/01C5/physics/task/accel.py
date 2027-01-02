"""Compiled kernels in this run's scratch directory, no persistent binary."""
from pathlib import Path
import ctypes as ct
import subprocess, os
import numpy as np
from math import sin, cos, exp
here=Path(__file__).resolve().parent
build=Path(os.environ.get('EN26_TRIAL_ROOT',here.parents[1]))
lib=build/'geometry114.so'
src=here/'geometry.cpp'
if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fno-math-errno','-ffp-contract=off',
                    '-fPIC','-shared',str(src),'-o',str(lib)],env=dict(os.environ,TMPDIR=str(build)),check=True)
kernel=ct.CDLL(str(lib))
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
# Only private, fully overwritten C++ kernel outputs use this allocator.
# Without a verified USD layout, bench and native both use plain NumPy.
def output3(n):
    return np.empty((n,3),'f')

def normals(v,f):
    v=np.ascontiguousarray(v,dtype='d')
    f=np.ascontiguousarray(f,dtype='i')
    out=output3(len(v))
    tmp=np.empty_like(v)
    kernel.normals(len(v),ptr(v),len(f),ptr(f),ptr(tmp),ptr(out))
    return out
def bounds(v):
    assert v.dtype==np.float32 and len(v)
    box=np.empty((2,3),'f')
    kernel.bounds(len(v),ptr(v),ptr(box))
    return box
def params(m,g):
    return cos(m.turn[g]),sin(m.turn[g]),min(1.,m.evap[g].sum()/8),m.height_pat
def move(m,g,v):
    c,s,q,h=params(m,g)
    p=np.array([*m.pats[g],c,s,q,h])
    dst=np.empty_like(v)
    kernel.move(len(v),ptr(v),ptr(dst),ptr(p))
    return dst
def distance(m,g):
    from .contact import panels
    if not hasattr(m,'steel_cache'):m.steel_cache={}
    old=m.steel_cache.get(g)
    if old is None or old[0]!=m.bond[g]:
        # Steel needs only the contact triangles, in original layer order.
        parts=[cell(m,g,j) for j in range(3)]
        v=np.concatenate([part[0] for part in parts])
        f=np.concatenate([part[1] for part in parts])
        at=offset=0
        for points,faces,*_ in parts:
            f[at:at+len(faces)]+=offset
            at+=len(faces)
            offset+=len(points)
        f=np.ascontiguousarray(f,'i')
        boxes=np.empty(((len(f)+63)//64,2,3))
        kernel.enclose(len(f),ptr(f),ptr(v),ptr(boxes))
        old=m.steel_cache[g]=(m.bond[g],v,f,boxes,np.asarray(panels))
    _,v,f,boxes,steel=old
    c,s,q,h=params(m,g)
    cp=cos(m.pitch)
    p=np.array([*(m.pats[g]-m.spade),c,s,cos(m.handle_angle),sin(m.handle_angle),cp,sin(m.pitch)/cp,q,h])
    patch=np.empty(3)
    kernel.closest(len(f),ptr(f),ptr(v),ptr(boxes),ptr(p),ptr(steel),ptr(patch))
    dz=float(patch[2])
    if not np.isfinite(dz):return None,None
    patch[1]/=cp;patch[2]=0
    return dz,patch
def tone(m,g,j):
    return .38*np.mean(m.brown[g]) if j==1 else m.brown[g,j//2]
def palette(power,t):
    n,exponents=power
    if t==0.:return np.ones((4+n+len(exponents),3),'f')
    a=1-(1-t)**exponents
    # Ratio to the linear vertex albedo before application of the
    # (time-invariant) grain fields. Preserve the original gamma law.
    # Contiguous channel planes avoid creating many short broadcast rows.
    d=((1-a)**2+((2*a*(1-a))*np.array([185/179,116/165,48/111],'f')[:,None]+
                   a**2*np.array([92/179,37/165,12/111],'f')[:,None])).T
    bank=np.empty((2+n,3),'f')
    bank[0]=1
    bank[1]=1-.22*t
    bank[2:]=d[:n]
    return np.concatenate((bank,bank*(1-.44*t),d[n:])).astype("f",copy=False)**np.float32(2.2)
def cell(m,g,j):
    from . import shapes
    key=g,j
    if not hasattr(m,'cells'):m.cells={}
    if key not in m.cells or m.cells[key][3]!=m.bond[g]:
        fields=dict(power=[])
        v,f,c=shapes.layer(m,g,j,local=True,bake=fields)
        power=fields['power']
        offset=2*(2+len(power[0]))
        ids=np.concatenate((fields['index'],offset+np.arange(len(power[1]),dtype='i')))
        assert ids.dtype==np.int32 and len(ids)==len(v)
        power=(len(power[0]),np.concatenate(power).astype('f'))
        rgb=palette(power,tone(m,g,j))
        coeff=np.empty((len(v),11),'f')
        colours=shapes.color([[78,104,43],[193,145,75],[246,208,128]])
        fracture=np.clip((1-m.bond[g])*3.1+.20*m.comp[g],0.,1.)
        assert v.dtype==c.dtype==np.float64 and len(v)==len(c)
        kernel.local_fields(len(v),ptr(v),ptr(c),ptr(colours),int(g),ct.c_double(fracture),
                            ptr(ids),ptr(rgb),ptr(coeff))
        m.cells[key]=(v,f,None,m.bond[g],power,ids,coeff)
    return m.cells[key]
def prepare_bed(m,pool):
    """Factor the local contact surface of each already released bed.
    Only the detached numerical snapshot is passed to the worker. No
    world pose, display or sensor sample is computed by this job.
    """
    from types import SimpleNamespace
    if m.pats is not None or not getattr(m,'released_beds',None):return
    if not hasattr(m,'beds'):m.beds={}
    for g in sorted(m.released_beds-m.beds.keys()):
        ii=m.groups==g
        centre=np.average(m.P[ii],axis=0,weights=m.m[ii])
        bond=m.comp[g]*np.average(m.frac[ii],weights=m.m[ii])*exp(-m.liquid*.3)
        # Isolate the selected group. layer() masks off all other parcels.
        a=SimpleNamespace(**{k:getattr(m,k).copy() for k in
            ('groups','lot','comp','group_mass','migration','brown')})
        a.off=np.zeros_like(m.P)
        a.off[ii]=m.P[ii]-centre
        a.pats=centre[None]
        a.height_pat=m.height_pat
        a.half_width=.045*np.sqrt(a.group_mass/125)+.004
        a.bond=np.zeros(4)
        a.bond[g]=bond
        # Independent layer keys on a read-only numerical snapshot.
        # Start the two larger crusts first. No worker touches the stage.
        a.cells={};a.area={}
        jobs=[pool.submit(local_layer,a,g,j) for j in (0,2,1)]
        m.beds[g]=(m.tick,a,jobs)

def local_layer(a,g,j):
    import time
    start=time.monotonic()
    v,f=cell(a,g,j)[:2]
    area_basis(a,g,j,v,f)
    return start,time.monotonic()

def bound_cell_group(m,g):
    # Only join the current group. Project and publish the earlier
    # portions' packets while the last contact basis is being completed.
    if g not in getattr(m,'beds',{}):return
    if not hasattr(m,'bed_times'):
        m.bed_times=[]
        if not hasattr(m,'cells'):m.cells={}
        if not hasattr(m,'area'):m.area={}
    tick,a,jobs=m.beds.pop(g)
    starts,ends=zip(*(job.result() for job in jobs))
    start,end=min(starts),max(ends)
    ii=m.groups==g
    same=(m.bond[g]==a.bond[g] and m.comp[g]==a.comp[g]
          and m.half_width[g]==a.half_width[g] and m.height_pat==a.height_pat
          and m.group_mass[g]==a.group_mass[g]
          and np.array_equal(m.groups,a.groups) and np.array_equal(m.lot[ii],a.lot[ii])
          and np.array_equal(m.off[ii],a.off[ii])
          and np.array_equal(m.brown[g],a.brown[g])
          and np.array_equal(m.migration[g],a.migration[g]))
    if same:
        m.cells.update(a.cells)
        m.area.update(a.area)
    m.bed_times.append((g,tick,start,end,bool(same)))
    # On mismatch cell() must use current material data.

def pigment(m,g,j,t,moisture):
    v,f,c,bond,power,ids,coeff=cell(m,g,j)
    # Moisture can change without any additional browning.
    if not hasattr(m,'pigments'):m.pigments={}
    ink=m.pigments.get((g,j))
    if ink is None or ink[0] is not power or ink[1]!=t:
        ink=m.pigments[g,j]=(power,t,palette(power,t))
    rgb=ink[2]
    out=output3(len(v))
    kernel.shade(len(v),ptr(coeff),ptr(ids),ptr(rgb),ct.c_float(max(0.,moisture)),ptr(out))
    return out

def area_basis(m,g,j,v,f):
    # The contact solver and renderer share the same cell, height and
    # continuous contraction. Build a basis only when the cell itself changes.
    if not hasattr(m,'area'):m.area={}
    saved=m.area.get((g,j))
    if saved is None or saved[0] is not v:
        full=np.empty_like(v)
        dry=np.empty_like(v)
        z=np.empty(len(v))
        kernel.cell_areas(len(v),ptr(v),len(f),ptr(f),ct.c_double(m.height_pat),ptr(z),ptr(full),ptr(dry))
        saved=m.area[g,j]=(v,full,dry)
    return saved

def project(m,g,j,v,f,pose,rotate):
    out=output3(len(v))
    if not rotate:
        kernel.translate_cell(len(v),ptr(v),ptr(pose),ptr(out))
        return out,None
    saved=area_basis(m,g,j,v,f)
    normal=output3(len(out))
    kernel.project_cell(len(v),ptr(v),ptr(saved[1]),ptr(saved[2]),ptr(pose),ptr(out),ptr(normal))
    return out,normal

def toast(scale,rough,t,base,out):
    kernel.toast_surface(len(scale),ptr(scale),ptr(rough),ct.c_float(t),ptr(base),ptr(out))

kernel.circulate.restype=ct.c_double
class Circulation:
    """Bind the actual bed and all seven receiver masks for this simulation."""
    def __init__(self,m,center):
        self.hits=np.empty(len(m.P),'i')
        self.moments=np.empty(len(m.P),'d')
        self.owners=(m.P,m.V,m.m,m.core,m.phi,m.frac,center,self.hits,self.moments,m.work)
        assert m.P.shape==m.V.shape==(len(m.m),3)
        assert m.phi.shape==m.frac.shape==m.core.shape==m.m.shape
        self.bed=(len(m.P),*map(ptr,self.owners[:7]))
        self.buffers=tuple(map(ptr,self.owners[7:]))
        self.masks=tuple(x for c in m.measures for x in (c.inside,c.air))
        assert all(x.dtype==np.bool_ and x.flags.c_contiguous for x in self.masks)
        self.mask_ptrs=(ct.c_void_p*len(self.masks))(*(x.ctypes.data for x in self.masks))
        self.counts=(ct.c_int*len(self.masks))(*map(len,self.masks))
        self.negative_scale=m.m*(-.058)
    def __deepcopy__(self,memo):return None
    def transferred(self):
        return kernel.received(len(self.masks),self.mask_ptrs,self.counts)
    def solve(self,m,h):
        return kernel.circulate(*self.bed,ct.c_double(m.angle),ct.c_double(m.omega),
                               ct.c_double(m.sweep),ct.c_double(h),*self.buffers)

class Thermal:
    """Bind the recipe's fixed-size, in-place material arrays once per run."""
    def __init__(self,m,bread_mass):
        fields=(m.T,m.group_mass,m.contact_face,m.migration,m.wet,m.evap,
                m.vapour,m.flux,m.dwell,m.brown,m.fat,m.breadT,m.bread_loss,
                m.toast,m.turn,m.clamp,m.side_T,m.side_mass,
                np.asarray(bread_mass,'d')*1.50,m.served,m.fill,m.cap_layer)
        sizes=(12,4,8,8,8,8,8,8,8,8,8,4,4,4,4,4,24,24,4,24,4,4)
        for a,n,k in zip(fields,sizes,['d']*19+['?','?','int64'],strict=True):
            if a.dtype!=np.dtype(k) or a.size!=n or not a.flags.c_contiguous:
                raise ValueError(('thermal field layout',a.dtype,a.shape,n,k))
        self.fields=fields
        self.block=(ct.c_void_p*len(fields))(*(a.ctypes.data for a in fields))
        self.scalars=(ct.c_double*6)()

    def __deepcopy__(self,memo):
        # A new independent trajectory must bind its own arrays.
        return None

    def advance(self,m,t,h):
        s=self.scalars
        s[0],s[1],s[2],s[3]=m.panT,m.oilT,m.film,m.toaster
        kernel.exchange(ct.c_double(t),ct.c_double(h),s,self.block)
        m.panT,m.oilT,m.film,m.toaster,m.power,m.steam=s
kernel.exchange.restype=None

kernel.palm_step.restype=None
def palm_step(m,portion,span,blend,comp,h,floor):
    ids,kg,knots,packed,height,vz,loads=portion
    kernel.palm_step(len(ids),ptr(ids),ptr(kg),ptr(m.P),ptr(m.V),ptr(knots),ptr(packed),
                     span,ct.c_double(blend),ct.c_double(comp),ct.c_double(h),
                     ct.c_double(floor),ptr(height),ptr(vz),ptr(loads))
    return kg,height,vz,loads

kernel.gather3.restype=kernel.parcels.restype=kernel.support5.restype=None
def gather3(values,ids):
    # Gather directly into the unpublished Vt output, including the case
    # where the last visible subset is the full contiguous parent array.
    ids=np.ascontiguousarray(ids,dtype='i')
    assert ids.ndim==1 and ids.min()>=0 and ids.max()<len(values)
    assert values.dtype==np.float32 and values.shape[-1]==3
    stride=values.size//(len(values)*3)
    out=output3(len(ids)*stride)
    kernel.gather3(len(ids),stride,ptr(ids),ptr(values),ptr(out))
    return out
def parcels(offset,centres,ids=None,faces=None):
    offset=np.asarray(offset)
    centres=np.ascontiguousarray(centres,dtype='d').reshape(-1,3)
    n=len(centres)
    stride=offset.shape[-2]
    assert offset.dtype==np.float64 and offset.shape[-1]==3
    assert offset.size//(stride*3)==n if ids is None else len(ids)==n
    out=output3(n*stride)
    normals=None
    if ids is not None:
        ids=np.ascontiguousarray(ids,dtype='i')
        assert 0<=ids.min() and ids.max()<len(offset)
    if faces is not None:
        assert stride<=160 and faces.dtype==np.int32 and faces.shape[1]==3
        assert 0<=faces.min() and faces.max()<stride
        normals=output3(len(out))
    kernel.parcels(n,stride,None if ids is None else ptr(ids),ptr(offset),ptr(centres),ptr(out),
                   0 if faces is None else len(faces),None if faces is None else ptr(faces),
                   None if normals is None else ptr(normals))
    return out,normals

def support5(x):
    assert x.dtype==np.float64 and len(x) and x.shape[1]==5
    out=np.empty((2,5))
    kernel.support5(len(x),ptr(x),ptr(out))
    return out

def local_bounds(offset):
    return offset,offset.min(axis=-2),offset.max(axis=-2)

kernel.surface_slots.restype=None
def slots(fields,centres,live):
    """Translation-only pieces. Return a fresh Vt-sized point field and AABB."""
    offset,low,high=fields
    live=np.ascontiguousarray(live,np.uint8)
    centres=np.ascontiguousarray(centres,'d')
    width=offset.shape[-2]
    n=len(live)
    groups=centres.size//(n*3)
    if (not live.any() or offset.dtype!=np.float64 or
            offset.size!=n*groups*width*3 or centres.size!=n*groups*3):
        raise ValueError('inconsistent parent slots')
    out=output3(n*groups*width)
    box=np.empty((2,3),'f')
    kernel.surface_slots(n,groups,width,ptr(live),ptr(centres),ptr(offset),ptr(low),ptr(high),ptr(out),ptr(box))
    return out,box
