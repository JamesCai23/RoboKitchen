"""Pan-frame hydrostatics and the solid spoon profile, in metres, s and ml."""
import numpy as np

R=.119
PIVOT=.122
RX,RY=.034,.026
LIP=.002
BASE=-.008
SKIN=.00065
N=64
THETA=np.arange(N)*2*np.pi/N
RING=np.c_[RX*np.cos(THETA),RY*np.sin(THETA),np.zeros(N)]
RIM=RING+[0,0,LIP]
# Matched piecewise linear sections, from the well to a thin rolled rim.
U=np.array([.0001,.32,.50,.61,.80,1.])
Z=np.array([BASE,-.0079,-.0075,-.0061,-.00235,LIP])
INSIDE=RING[None,:,:]*U[:,None,None]+Z[:,None,None]*[0,0,1]
OUTSIDE=INSIDE*[1.016,1.016,1]-[0,0,SKIN]
SHELL=np.concatenate((INSIDE,OUTSIDE[::-1]),axis=0).reshape(-1,3)
EDGE=np.linalg.norm(RIM-np.roll(RIM,1,axis=0),axis=1)
# Equal area vertical columns for the free liquid still retained at a given pitch.
s=np.sqrt((np.arange(32)+.5)/32)
COLUMNS=(s[:,None,None]*RING+np.interp(s,U,Z)[:,None,None]*[0,0,1]).reshape(-1,3)
DA=np.pi*RX*RY/len(COLUMNS)
X=R*((np.arange(256)+.5)/128-1)
A=np.sqrt(R**2-X**2)
A*=np.pi*R**2/A.sum()

def pitch(angle):
    c,sn=np.cos(angle),np.sin(angle)
    return np.array([[c,0,sn],[0,1,0],[-sn,0,c]])

def pool(ml,rot):
    """Horizontal water plane clipped to the tilted pan floor. No solids during tilt."""
    slope=-rot[2,0]/rot[2,2]
    low=-abs(slope)*R
    high=ml*1e-6/(np.pi*R**2)
    for _ in range(24):
        mid=.5*(low+high)
        if A@np.maximum(0,mid+slope*X)<ml*1e-6: low=mid
        else: high=mid
    v=A*np.maximum(0,high+slope*X)
    return high,float(v@X/max(1e-12,v.sum()))

def clearance(turn,pan):
    return -np.min(SHELL@(pan.T@turn)[2])

def volume(turn,plane):
    """Volume below a horizontal plane relative to the spoon centre."""
    if turn[2,2]<=.04:return 0.
    return float(1e6*DA*np.clip((plane-COLUMNS@turn[2])/turn[2,2],0,LIP-COLUMNS[:,2]).sum())

def capacity(turn):
    return volume(turn,np.min(RIM@turn[2]))

def dip(center,turn,origin,pan,h,waves,ml,held,dt):
    """Only immersed lip elements inside the wetted disk can admit liquid or scum."""
    rim=center+RIM@turn.T
    local=(rim-origin)@pan
    radius=np.hypot(local[:,0],local[:,1])
    # Interpolate the same polar ripple field and wall meniscus as the visible mesh.
    r=np.clip(radius/R*12,0,12)
    a=np.mod(np.arctan2(local[:,1],local[:,0])*N/(2*np.pi),N)
    i=np.minimum(r.astype(int),11);j=np.minimum(a.astype(int),N-1)
    def ring(k):return waves[k,j]*(1-(a-j))+waves[k,j+1]*(a-j)
    ripple=ring(i)*(1-(r-i))+ring(i+1)*(r-i)+.0011*np.maximum(0,r-11)
    level=h-(local[:,:2]@pan[2,:2])/pan[2,2]
    level+=np.maximum(-.85*np.maximum(level,0),ripple)
    gap=local[:,2]-level
    heel=(center-origin)@pan[:,2]-clearance(turn,pan)
    wet=(radius<R)&(gap<0)&(local[:,2]>0)&(level>0)&(heel>=-1.e-5)&(ml>0)
    head=np.where(wet,-gap*pan[2,2],0)
    # Free overfall integrated over the wet crest, bounded by the actual
    # volume below the lowest lip at this orientation. No suction or timed charge.
    flux=.62*(2/3)*np.sqrt(2*9.81)*np.dot(EDGE,head**1.5)*1e6
    cap=capacity(turn)
    dm=min(ml,dt*flux,max(0.,cap-held))
    k=int(np.argmax(head) if wet.any() else np.argmin(gap))
    report=dict(rim_xyz_m=rim[k],rim_normal_m=local[k,2],surface_normal_m=level[k],
                clearance_m=heel,head_m=head[k],wet_edge_m=EDGE@wet,capacity_ml=cap,
                before_ml=ml,flow_ml_s=flux,draw_ml=dm)
    return dm,local[wet,:2],report

def fill_points(turn,ml):
    """Intersect the visible inside facets with a gravity-level fill surface."""
    lo=np.min(INSIDE@turn[2]);hi=np.min(RIM@turn[2])
    for _ in range(14):
        mid=.5*(hi+lo)
        if volume(turn,mid)<ml:lo=mid
        else:hi=mid
    d=INSIDE@turn[2]-hi
    # Clip wall triangles against the level, then form the convex waterline.
    a=INSIDE[:-1];b=INSIDE[1:]
    mask=(d[:-1]<=0)!=(d[1:]<=0)
    pts=[a[mask]+(b[mask]-a[mask])*(-d[:-1][mask]/(d[1:]-d[:-1])[mask])[:,None]]
    other=np.roll(INSIDE,1,axis=1)
    e=np.roll(d,1,axis=1)
    mask=(d<=0)!=(e<=0)
    pts.append(INSIDE[mask]+(other[mask]-INSIDE[mask])*(-d[mask]/(e-d)[mask])[:,None])
    pts.append(RIM[d[-1]<=1.e-8])
    edge=np.vstack(pts)
    if len(edge)<3:return None
    mid=edge.mean(axis=0)
    edge=edge[np.argsort(np.arctan2(edge[:,1]-mid[1],edge[:,0]-mid[0]))]
    edge=np.vstack([edge,edge[0]])
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(edge,axis=0),axis=1))]
    contour=np.stack([np.interp(np.linspace(0,t[-1],N+1),t,col) for col in edge.T],axis=1)
    return np.vstack([mid+(contour-mid)*scale for scale in (.0001,.93,1.)])

def service_plan(ml,pan,h,waves):
    # Pick the shallowest pitch that can wet and load the spoon with a
    # useful portion even after that portion leaves the pool.
    for degrees in np.arange(1.5,14.,.75):
        turn=pitch(np.radians(degrees))
        location=np.array([.0815,0.,clearance(turn,pan)+.00050])
        cap=capacity(turn)
        low,_=pool(max(0.,ml-cap),pan)
        _,_,test=dip(pan@location,turn,np.zeros(3),pan,min(h,low),waves,ml,0.,.05)
        if test['flow_ml_s']>.95*cap and cap>5.5:
            return turn,location
    return None
