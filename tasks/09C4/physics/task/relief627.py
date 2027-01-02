"""Original 96x252 surface on disjoint double-precision row strips."""
from .model import here,ct,np,os,subprocess,cos,sin
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

@lru_cache(None)
def kernels():
 src=here/'strict627.cpp';dst=here.parent/'strict627.so'
 if not dst.is_file() or dst.stat().st_mtime<src.stat().st_mtime:
  subprocess.run(['g++','-O3','-std=c++17','-march=native','-fno-fast-math','-ffp-contract=off','-shared','-fPIC',str(src),'-o',str(dst)],
                 check=True,env=dict(os.environ,TMPDIR=str(here.parent)))
 lib=ct.CDLL(str(dst))
 for name,fmt in dict(bowl_vertices='iippppppppddp',lens_vertices='iiippppp',emulsion_basis='ipppdddpp',relative='iipppppp',coeff='iipppppppp',ordered='iippp').items():
  fn=getattr(lib,name);fn.restype=None
  fn.argtypes=[{'i':ct.c_int,'p':ct.c_void_p,'d':ct.c_double}[k] for k in fmt]
 return lib

def emulsion(m,i,x,y,u,rr,dairy,field):
 turn=m.film_turn[i]
 base=np.empty_like(x);oil=np.empty_like(x)
 kernels().emulsion_basis(x.size,x.ctypes.data,y.ctypes.data,field.ctypes.data,
    cos(turn),sin(turn),u[52],base.ctypes.data,oil.ctypes.data)
 lipid=np.clip((u[42]+u[33]+.18*u[38])/u[50]*17.,0,1)
 # Keep platform ufunc dispatch and the original full-grid mean.
 oil=lipid*oil**1.55
 wet=np.clip(u[50]/.015,0,1)*dairy
 dz=wet*(base+.00011*oil)*(1-rr**14)
 dz-=np.mean(2*rr*dz)
 return None,dz

def strips(lib,dz,x,y,u,q,radii):
 n=x.size;count=len(q)
 rx,ry,dist,coef=np.empty((4,count,n))
 args=np.empty((2*count,n))
 lib.relative(n,count,x.ctypes.data,y.ctypes.data,u.ctypes.data,q.ctypes.data,
              rx.ctypes.data,ry.ctypes.data)
 np.hypot(rx,ry,out=dist)
 lib.coeff(n,count,rx.ctypes.data,ry.ctypes.data,u.ctypes.data,q.ctypes.data,
            radii.ctypes.data,dist.ctypes.data,coef.ctypes.data,args.ctypes.data)
 np.exp(args,out=args)
 lib.ordered(n,count,coef.ctypes.data,args.ctypes.data,dz.ctypes.data)

def mask():
 cpus=os.environ.get('CHOWDER_SURFACES')
 if cpus:os.sched_setaffinity(0,set(map(int,cpus.split(','))))
@lru_cache(None)
def workers():
 return ThreadPoolExecutor(2,thread_name_prefix='wake',initializer=mask)

def wakes(dz,x,y,u,q,radii):
 lib=kernels()
 if len(q)<8:return strips(lib,dz,x,y,u,q,radii)
 # The third strip runs on the cook's own thread. No reductions across
 # strips, and no physics call before both workers have finished.
 pool=workers()
 jobs=[pool.submit(strips,lib,dz[i:i+32],x[i:i+32],y[i:i+32],u,q,radii)for i in (0,32)]
 strips(lib,dz[64:],x[64:],y[64:],u,q,radii)
 for j in jobs:j.result()
