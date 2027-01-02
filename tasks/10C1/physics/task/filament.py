"""Current material in flight (oldest first), and deposited cream."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from math import pi
import streams
from process import B,cream,ladle_lip
def line(s):
    # Impact sample and last emitted sample are real solver positions.
    # Neither end is extrapolated once the head or tail detaches.
    if not s.inflight:return
    path=s.hits[-1:]+s.inflight
    g,p,v,T,j=zip(*path)
    milk=g[0][cream]>0
    vel=np.linalg.norm(v,axis=1)
    flux=np.sum(g,axis=1)*1.e-6/streams.dt/(.99 if milk else 1.)
    r=np.sqrt(flux/(pi*np.maximum(vel,.08)))
    return np.array(p),r,np.array(T),milk,j[0]
def render(o,s):
    row=line(s)
    if row is None:return
    pts,r,T,milk,j=row
    c=[.954,.863,.684] if milk else [.758,.136,.021]
    i=105 if milk else 114
    if len(pts)>1:o.tube(pts,r,c,i,T[:,None],'milk' if milk else 'wet',16)
    else:o.oval(pts[0],[r[0]]*3,c,i,T[0],'wet',12)
    if s.hits:o.oval(pts[0],r[0]*np.array([1.47,1.25,.55]),c,i,T[0],'wet',16)
def ribbon(f):
    """Area per metre from the actual deposited grams, shared by neighbouring
    contacts on the free surface. Keep endpoints and integrated cream volume."""
    delta=np.linalg.norm(np.diff(f[:,:2],axis=0),axis=1)
    arclen=np.r_[0.,np.cumsum(delta)]
    n=max(6,int(np.ceil(arclen[-1]/.00055))+1)
    x=np.linspace(0.,max(.000001,arclen[-1]),n)
    # Smooth short variations in landing velocity on the wetted arc.
    h=x[1]-x[0]
    coords=np.column_stack([np.interp(x,arclen,c) for c in f[:,:2].T])
    sigma=min(.0035/h,n/5.)
    spine=gaussian_filter1d(coords,sigma,axis=0,mode='nearest')
    # Preserve the real first and last contact, including the live jet.
    spine+=(coords[0]-spine[0])*np.exp(-x[:,None]/.004)
    spine+=(coords[-1]-spine[-1])*np.exp((x[:,None]-x[-1])/.004)
    spine[0]=coords[0];spine[-1]=coords[-1]
    q=np.interp(x,arclen,f[:,3])
    load=np.histogram(arclen,bins=np.r_[x-h/2,x[-1]+h/2],weights=f[:,2])[0]
    load=gaussian_filter1d(load,min(.007/h,n/4.),mode='reflect')
    area=load*1e-6/(.99*h)
    # Cream spreads sideways on the broth. The thicker centre diffuses
    # into the soup instead of stacking circular beads.
    width=np.clip(np.sqrt(np.maximum(area,1e-14)/np.pi)*1.44,.00137,.00495)
    depth=area/(np.pi*width)
    dl=np.linalg.norm(np.diff(spine,axis=0),axis=1)
    measured=.5*np.dot(dl,(area[1:]+area[:-1]))
    if measured>0:depth*=f[:,2].sum()*1e-6/(.99*measured)
    return spine,q,width,depth

def film(o,s,j):
    f=np.asarray(s.film[j])
    if not len(f):return
    if len(f)<4:
        for x,y,g,T,t in f:
            r=(.75*g*1.e-6/(.99*pi))**(1/3)
            o.oval(B[j]+[x,y,streams.bowl_surface(s,j,x,y)],[r,r,r],[.96,.869,.715],60+j,T,'milk',14)
        return
    xy,T,w,depth=ribbon(f)
    t=np.gradient(xy,axis=0)
    normal=np.column_stack([-t[:,1],t[:,0]])/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1.e-13)
    a=np.linspace(0,pi,15)[None,:]
    x,y=(xy[:,None]+normal[:,None]*(w[:,None]*np.cos(a))[:,:,None]).transpose(2,0,1)
    relief=streams.bowl_surface(s,j,x,y)
    z=relief+np.sin(a)*np.minimum(.00126,.47*depth[:,None])
    fade=np.sin(a)**.37
    col=np.array([.958,.884,.708])*fade[...,None]+np.array([.856,.364,.138])*(1-fade[...,None])
    o.mesh(np.stack([x,y,z],-1),col,60+j,T[:,None],'milk',B[j])
    for k in [0,-1]:
        x,y=xy[k]
        p=B[j]+[x,y,streams.bowl_surface(s,j,x,y)]
        o.oval(p,[w[k],w[k],min(.00125,.38*depth[k])],[.949,.854,.7],60+j,T[k],'milk',18)
def record(s):
    row=line(s)
    if not row:return None
    p,r,T,milk,j=row
    tip=s.d['cream'].p if milk else ladle_lip(s.d['ladle'])
    target=B[j,2]+streams.bowl_surface(s,j,*(p[0,:2]-B[j,:2]))
    return dict(bowl=j,milk=bool(milk),head=p[0],tail=p[-1],tip=tip.copy(),r_m=r[[0,-1]],C=T[0],
                emitting=s.flowing,spout_gap_m=float(np.linalg.norm(p[-1]-tip)) if s.flowing else None,
                surface_z=target,contact=bool(s.hits),surface_gap_m=p[0,2]-target,
                film_gap_m=np.linalg.norm(p[0,:2]-B[j,:2]-s.film[j][-1][:2]) if milk and s.hits else None,
                airborne_g=sum(m.sum() for m,*_ in s.inflight),hit_g=sum(m.sum() for m,*_ in s.hits))
