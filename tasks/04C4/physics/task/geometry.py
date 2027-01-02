"""Shared material coordinates. Cached arrays are independent of the mechanical state."""
from .recipe import np,Path,PAN
import ctypes as ct
lib=ct.CDLL(str(Path(__file__).with_name("geometry73.so")))
P=ct.c_void_p
D=ct.c_double
I=ct.c_int
for fn,args in [(lib.pose,[P]*5+[D,P,I,P]),(lib.appearance,[P]*6+[D]*3+[P]*3+[I]),
                (lib.extent,[I,P,P]),(lib.normals,[I,P,P])]:
 fn.argtypes=args;fn.restype=None
lib.clearance.argtypes=[I,P,P,P];lib.clearance.restype=D
def ptr(*arr):
 return [x.ctypes.data for x in arr]
def clearance(p,r):
 p,r=map(np.ascontiguousarray,(p,r))
 assert p.dtype==r.dtype==np.float64 and p.shape==r.shape
 n=I()
 g=lib.clearance(len(p),*ptr(p,r),ct.byref(n))
 return dict(onion_overlap_pairs=n.value,min_box_clearance_mm=1000*g)
# A per-slice extent is a very short loop. Keep the packing thread's
# GIL for these calls only, rather than yielding on each of 60 slices.
extent=ct.PyDLL(str(Path(__file__).with_name("geometry73.so"))).extent
extent.argtypes=[I,P,P];extent.restype=None
def bounds(p):
 b=np.empty((2,3),'f')
 assert p.flags.c_contiguous and p.dtype==np.float32
 extent(len(p),*ptr(p,b))
 return b
def normals(p):
 n=np.empty_like(p)
 assert p.shape[1]==3 and len(p)%(65*13)==0 and p.dtype==np.float32 and p.flags.c_contiguous
 lib.normals(len(p)//(65*13),*ptr(p,n))
 return n
def prepare(s):
 if not hasattr(s,'geo'):
  from .surface import cap_section
  s.geo=cap_section(s)
 if hasattr(s,'basis'):return
 p,faces,col,_,ids=s.geo
 idx=(ids-1000)//10
 starts=np.searchsorted(idx,np.arange(61)).astype('i')
 k=idx//5
 a,b,c=p.T
 y=b+s.yoff[idx]
 theta=np.arctan2(a,y)
 phase=(29+3*(k%7))*theta+2.2*np.sin(3*theta+k)+c*174
 age=.5+.5*np.sin(k*1.86+.73)
 ridge=np.column_stack((.00017+.00027*age,np.where(ids%10==2,np.cos(phase),0.),.67+.33*np.sin(a*620+k)))
 uv=np.column_stack([y,5*theta+1.93*k,.5+.5*np.sin(phase)])
 s.basis=idx,starts,ridge,uv
lib.display_pose.argtypes=[P]*5+[D,P]
lib.display_pose.restype=None
def points(s,mode=0,display=False):
 prepare(s)
 idx,start,ridge,_=s.basis
 p,f,_,_,_=s.geo
 u=s.m/s.m0
 w=np.column_stack((u**.32,u**.46,u**.29,np.sin(s.rot),np.cos(s.rot),np.sin(s.yaw),np.cos(s.yaw)))
 o=np.ascontiguousarray(s.mp,'d')
 if display:
  assert mode==0
  out=np.empty(p.shape,'f')
  lib.display_pose(*ptr(start,p,ridge,w,o),s.bind,out.ctypes.data)
  return out,f,idx
 out=np.empty(p.shape,'d')
 lib.pose(*ptr(start,p,ridge,w,o),s.bind,out.ctypes.data,mode,PAN.ctypes.data)
 return out,f,idx
def color(s):
 _,start,_,uv=s.basis
 p,_,c,_,ids=s.geo
 moist=s.m/s.m0
 w=np.column_stack([moist**.32,moist**.29,s.brown*.78+s.soft*.18,1-.12*(1-moist),s.ts,s.tc,s.soft,
    np.where((s.group>=0)&s.filled[s.group],s.plateTemps[s.group],np.nan)])
 col=np.empty_like(c);t=np.empty(len(p),'f')
 # Geometry-dependent pore, ridge and sauce terms only. Temperatures,
 # cooking, browning and plate state are recomputed from the current tick.
 cache=getattr(s,'visual_cache',{})
 wet=min(1.,s.cover/510)*s.bind
 key=(moist.tobytes(),s.bind>0)
 rebuild=cache.get('term_key')!=key
 terms=np.empty((len(p),5)) if rebuild else cache['terms']
 lib.appearance(*ptr(start,p,c,ids,w,uv),s.bind,wet,s.metal,*ptr(col,t,terms),int(rebuild))
 if rebuild:cache.update(term_key=key,terms=terms)
 return col,t
lib.stripframe.argtypes=[P]*9;lib.stripframe.restype=None
def stripframe(q,tangent,co,sn,width,film):
 pts=np.empty((96,65,13,3))
 n=np.empty_like(q);v=np.empty_like(q)
 arrays=(q,tangent,n,v,pts,co,sn,width,film)
 assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in arrays)
 lib.stripframe(*ptr(*arrays))
 return pts,n,v
lib.nearest.argtypes=[I,P,I,P,P];lib.nearest.restype=None
def nearest(vertices,p):
 hit=np.empty(len(p),np.int64)
 assert vertices.flags.c_contiguous and p.flags.c_contiguous and vertices.dtype==p.dtype==np.float64
 lib.nearest(len(vertices)//13,vertices.ctypes.data,len(p),p.ctypes.data,hit.ctypes.data)
 return hit
lib.support_heights.argtypes=[I]+[P]*7
lib.support_heights.restype=None
def support_heights(sections,site,r,lot,p,old):
 height=np.empty(len(site))
 arrays=sections,site,r,lot,p,old,height
 assert sections.shape==(3168,13,3) and site.min()>=0 and site.max()<3168
 assert all(a.flags.c_contiguous for a in arrays)
 assert site.dtype==lot.dtype==np.int64 and all(a.dtype==np.float64 for a in (sections,r,p,old))
 lib.support_heights(len(site),*ptr(*arrays))
 return height

lib.pigment.argtypes=[P]*6+[D,P]
lib.pigment.restype=None
lib.deposits.argtypes=[I]+[P]*9
lib.deposits.restype=None
def pigment(fixed,wheat,coat):
 out=np.empty((96,65,13,3),'f')
 assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in (*fixed,wheat))
 lib.pigment(*ptr(*fixed,wheat),coat,out.ctypes.data)
 return out
def deposits(nodes,edges,shape,size,pts,tangent,n,v):
 out=np.empty((len(nodes),5,8,3),'f')
 assert nodes.dtype==edges.dtype==np.int32 and nodes.flags.c_contiguous and edges.flags.c_contiguous
 assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in (shape,size,pts,tangent,n,v))
 lib.deposits(len(nodes),*ptr(nodes,edges,shape,size,pts,tangent,n,v,out))
 return out

lib.bevels.argtypes=[I]+[P]*7
lib.bevels.restype=None
def bevels(p,rad,offset,tint,grain):
 n=len(p)
 pts=np.empty((n*80,3),'f');col=np.empty_like(pts)
 arr=tuple(np.ascontiguousarray(x,'d') for x in (p,rad,offset,tint))
 assert [x.size for x in arr]==[n*3,n*3,n*144,n*3]
 if grain is not None:
  grain=np.ascontiguousarray(grain,'d')
  assert grain.size==n*48
 lib.bevels(n,*ptr(*arr),None if grain is None else grain.ctypes.data,*ptr(pts,col))
 def rows(x):
  return (x[:n*16].reshape(n,2,8,3),x[n*16:n*32].reshape(n,2,8,3),x[n*32:].reshape(n,6,8,3))
 return zip(rows(pts),rows(col))
