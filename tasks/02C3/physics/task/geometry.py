"""Mesh kernels only. No solver, clock or sensor dependencies."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os,subprocess
import numpy as np
lib=None

def init_library(runtime):
    global lib
    src=Path(__file__).with_name('mesh.cpp')
    dest=runtime/'mesh.so'
    flags=['g++','-std=c++17','-fPIC','-shared','-O3','-march=native','-ffast-math','-ffp-contract=off','-fopenmp-simd']
    print('Mesh compiler',flags,flush=True)
    subprocess.run([*flags,str(src),'-o',str(dest)],env=dict(os.environ,TMPDIR=str(runtime.resolve())),check=True)
    lib=ct.CDLL(str(dest.resolve()))
    I,P,D=ct.c_int,ct.c_void_p,ct.c_double
    lib.stats.argtypes=[I,P,I,P,P,P,P]
    lib.patch_index.argtypes=[I,I]+[P]*8
    lib.grain_mesh.argtypes=[I]+[P]*4+[D]+[P]*4
    lib.muscle_batch.argtypes=[I,I,P,P,P,P,I,P,P,I,P,I,P,I,P,I]+[P]*5
    lib.patch_index.restype=lib.grain_mesh.restype=lib.muscle_batch.restype=None
    lib.bed.argtypes=[I]+[P]*5+[D]*6+[P]
    lib.strands.argtypes=[P,I,I,P,P,P]
    lib.curds.argtypes=[I]+[P]*6
    lib.bend.argtypes=[I]+[P]*4
    lib.relief.argtypes=[I,P,P]
    lib.relief.restype=None
    lib.emulsion.argtypes=[I,P]+[D]*8
    lib.emulsion.restype=None
    lib.curds.restype=lib.bend.restype=None
    lib.stats.restype=lib.bed.restype=lib.strands.restype=None

def stats(pts,faces,shaded):
    f=np.ascontiguousarray(faces,dtype=np.int32)
    bounds=np.empty((2,3),'f')
    normal,tmp=None,None
    if shaded:
        normal=np.empty_like(pts)
        tmp=np.empty(pts.shape,dtype='d')
    lib.stats(len(pts),pts.ctypes.data,len(f),f.ctypes.data,bounds.ctypes.data,
              normal.ctypes.data if shaded else None,tmp.ctypes.data if shaded else None)
    return normal,bounds

def relief(v):
    points=np.ascontiguousarray(v,dtype='d')
    z=np.empty(len(points),'d')
    lib.relief(len(points),points.ctypes.data,z.ctypes.data)
    return z

def emulsion(top,h,tilt,rmax,offset,mix,amplitude):
    assert top.dtype==np.float64 and top.flags.c_contiguous and top.shape[1]==3
    lib.emulsion(len(top),top.ctypes.data,h,*tilt,rmax,*offset,mix,amplitude)

@lru_cache(None)
def lattice(i):
    from .surface import boxmesh,MESH_N,HALF,RADIUS,offset,pile_height,boundary
    q,f=boxmesh(MESH_N)
    a,b,z=q.T
    sx,sy,_=offset(i,1.)
    X,Y=.035*(a+sx),.035*(b+sy)
    t=(1+z)*.5
    x=X*(1-.145*(Y/.070)**6*(X/.070)**2-.035*(1-t)**8*(X/.070)**6)
    y=Y*(1-.072*(X/.070)**6*(Y/.070)**2-.035*(1-t)**8*(Y/.070)**6)
    u,v=np.clip([16+x*200,16+y*200],0,31.99999)
    idx=np.asarray(u,dtype='i')+np.asarray(v,dtype='i')*33
    coeff=[u%1,v%1,.0017*np.sin(207*y+58*x)*np.cos(99*x),pile_height(x,y),x,y]
    base,kerf,ridge=[],[],[]
    for sign,value,tangent,axis in [(sx,x,Y,a),(sy,y,X,b)]:
        d=axis*sign
        inner=np.maximum(0.,-d)**5
        base.append(value-sign*.035+inner*(.00049*np.sin(433*tangent+4*z)+.00041*np.cos(740*tangent-7*z)))
        kerf.append(inner*sign*.0008)
        ridge.append((sign*np.maximum(d,0)**4+.26*np.maximum(-d,0)**4)*np.clip(5+5*z,0,1))
    xx,yy=a*np.sqrt(1-b*b*.5)*RADIUS,b*np.sqrt(1-a*a*.5)*RADIUS
    r=boundary(xx,yy,i)*(1-.029*np.abs(z)**8)
    data=np.stack([*coeff,*base,*kerf,(1-z)*HALF,t,*ridge,xx*r,yy*r,z,.00028*np.sin(316*xx)*np.cos(185*yy)])
    return data,idx,f,.035*sx,.035*sy

def matrix(p):
    data,idx,f,x,y=lattice(p.i)
    arr=np.empty((3,len(idx)))
    fields=(data,idx,p.bed.J,p.bed.beat,p.bed.dent)
    lib.bed(len(idx),*(v.ctypes.data for v in fields),p.b.h,x,y,*p.opening,p.press,arr.ctypes.data)
    return arr.T,f

def strands(v,n,idx,uv,faces):
    out=np.empty_like(uv)
    top=np.ascontiguousarray(v[n*n:2*n*n],dtype='d')
    lib.strands(top.ctypes.data,len(idx),n,idx.ctypes.data,uv.ctypes.data,out.ctypes.data)
    return out,faces

def curds(p,x,y):
    out=np.empty(x.size)
    fields=(np.ascontiguousarray(x),np.ascontiguousarray(y),p.bed.J,p.bed.beat,p.bed.dent)
    lib.curds(x.size,*(v.ctypes.data for v in fields),out.ctypes.data)
    return out

def bend(ripped,raw,params):
    x,y=np.ascontiguousarray(ripped),np.ascontiguousarray(raw)
    out=np.empty_like(x)
    lib.bend(len(x),x.ctypes.data,y.ctypes.data,params.ctypes.data,out.ctypes.data)
    return out

def patch_index(faces,level,occupied,nv):
    nf=len(faces)
    ids=np.empty(nf*4,'i')
    polys=np.empty((nf,4),'i')
    vo,fo=np.empty((2,14),'i')
    lut=np.empty((13,nv),'i')
    arrays=(faces,level,occupied,ids,polys,vo,fo,lut)
    assert faces.dtype==level.dtype==np.int32 and occupied.dtype==np.bool_
    lib.patch_index(nf,nv,*(a.ctypes.data for a in arrays))
    return [(k,ids[vo[k]:vo[k+1]],polys[fo[k]:fo[k+1]]) for k in range(13) if fo[k]<fo[k+1]]

def grains(v,slope,level,live,dry,R,pos):
    out=np.empty((len(v)*24,3),'f')
    off=np.empty(14,'i')
    assert v.shape==(len(live),24,3) and slope.shape==v.shape[:2]
    assert v.flags.c_contiguous and slope.flags.c_contiguous and level.dtype==np.int32
    lib.grain_mesh(len(v),v.ctypes.data,slope.ctypes.data,level.ctypes.data,live.ctypes.data,
                   dry,R.ctypes.data,pos.ctypes.data,out.ctypes.data,off.ctypes.data)
    return [(k,out[off[k]:off[k+1]]) for k in range(13) if off[k]<off[k+1]]

@lru_cache(6)
def loin_plan(i,broken):
    from .surface import tear,grid,filet
    from .muscle_surface import fibre_plan
    raw=[tear(i,k,broken) for k in range(12)]
    ripped,rest,shift,skins=zip(*raw)
    ids,mf=skins[0]
    assert all(np.array_equal(idx,ids) and np.array_equal(f,mf) for idx,f in skins)
    site,uv,sf=zip(*(fibre_plan(12*i+k,23,grid) for k in range(12)))
    return (np.stack(rest),np.stack(ripped),np.stack(shift),np.asarray(ids,'i'),
            np.stack(site),np.stack(uv),*[np.ascontiguousarray(f,'i') for f in (filet(i)[0][2],mf,sf[0])])

def loin(c,i,broken):
    from .model import POT
    rest,ripped,shift,ids,site,uv,f,mf,sf=loin_plan(i,broken)
    b=c.fish[i]
    bed=c.muscle
    params=np.zeros((12,16))
    if bed is not None:
        sl=slice(12*i,12*i+12)
        k=np.arange(12)
        params[:,0]=np.sin(2.1*i+1.75*k+bed.spin[sl])
        params[:,1]=1.-np.exp(-bed.strain[sl]/.005)
        params[:,2]=bed.spin[sl]
        params[:,3]=1.1*k
        params[:,4:7]=bed.x[sl]+POT
        params[:,7:10]=bed.start[sl]+POT
        params[:,10]=POT[2]+.0003
    params[:,11]=1.-.036*c.cod[i][2]
    params[:,12:15]=shift+b.p
    params[:,15]=b.p[2]-b.h
    if c.drops[i] is not None:params[:,14:16]+=c.drops[i][:,None]
    n,nm,ns=rest.shape[1],len(ids),site.shape[1] if broken else 0
    work=np.empty((12,n+nm+ns,3))
    xyz=np.empty(work.shape,'f')
    normals=np.empty_like(xyz)
    bounds=np.empty((12,3,2,3),'f')
    tmp=np.empty((max(n,nm,ns),3))
    lib.muscle_batch(12,n,rest.ctypes.data,ripped.ctypes.data if bed is not None else None,params.ctypes.data,
        ids.ctypes.data,nm,site.ctypes.data,uv.ctypes.data,ns,f.ctypes.data,len(f),mf.ctypes.data,len(mf),
        sf.ctypes.data,len(sf),work.ctypes.data,xyz.ctypes.data,normals.ctypes.data,bounds.ctypes.data,tmp.ctypes.data)
    def piece(k):
        def panel(j,s,t,faces):
            return xyz[k,s:t],faces,normals[k,s:t],bounds[k,j]
        return work[k,:n],panel(0,0,n,f),panel(1,n,n+nm,mf),panel(2,n+nm,None,sf) if ns else None
    return [piece(k) for k in range(12)]
