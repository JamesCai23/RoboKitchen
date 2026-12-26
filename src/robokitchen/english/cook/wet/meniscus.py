"""Level the uncoagulated mixture inside the measured flared mixing cup."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree


@lru_cache(maxsize=1)
def grid():
    # A closed, consistently wound shell. The bottom and top center are
    # distinct. Six extra annuli track the turned foot and inner wall.
    n=128
    a=2.*np.pi*np.arange(n)/n
    circle=np.c_[np.cos(a),np.sin(a)]
    edge=np.linspace(1.,0.,39,endpoint=False)
    rings=len(edge)+6
    ring=np.arange(1,rings*n+1).reshape(-1,n)
    nxt=np.roll(ring,-1,axis=1)
    bottom=np.c_[np.zeros(n,int),nxt[0],ring[0]]
    outer,inner=ring[:-1].ravel(),ring[1:].ravel()
    d,e=nxt[:-1].ravel(),nxt[1:].ravel()
    top=np.c_[ring[-1],nxt[-1],np.full(n,1+n*rings)]
    return circle,edge,np.vstack([bottom,np.c_[outer,d,e],np.c_[outer,e,inner],top])


def volume(v,f):
    # Divergence theorem with the local floor as the reference.
    a,b,c=(v[x] for x in f.T)
    return float(np.einsum('ij,ij->',a,np.cross(b,c))/6.)


def radius(h,scale):
    # Metric lathe matches geometry.cup at the 6 mm and 90 mm wall rings.
    return (np.interp(h,[0.,.006,.090],[.046,.049,.059])*scale)-.00014


def build(pos,vol,yolk,temp,speed,tip,scale):
    """Local positions and volumes in SI. Only for a nearly upright vessel."""
    circle,edge,f=grid()
    amount=float(np.sum(vol))
    if not .00006<amount<.00026:
        raise ValueError('cup fill outside wet model')
    r0=radius(0.,scale)
    h=amount/(np.pi*r0*r0)
    xy=np.vstack([(edge[:,None,None]*circle).reshape(-1,2),[0.,0.]])
    rr=np.linalg.norm(xy,axis=1)
    # Reduced free surface. Dynamic head from supported in-cup velocities,
    # with local depression at the touching paddle and rise along the wall.
    head=min(.003,speed**2/(2.*9.81)*8.)
    dist=np.linalg.norm(xy*r0-np.asarray(tip[:2]),axis=1)
    shape=.0012*np.exp(-(1.-rr)*r0/.0017)
    shape+=head*(rr**2-1.85*np.exp(-.5*(dist/.014)**2))
    # Solve against the volume of the triangular shell, not a cylinder.
    for _ in range(6):
        height=h+shape
        top=np.c_[xy*radius(height[:len(circle)].mean(),scale),height]
        wall_z=np.array([.00015,.002,.004,.006,.006+.32*(h-.006),.006+.64*(h-.006)])
        side=np.c_[(radius(wall_z,scale)[:,None,None]*circle).reshape(-1,2),np.repeat(wall_z,len(circle))]
        v=np.vstack([[0.,0.,wall_z[0]],side,top])
        actual=volume(v,f)
        if abs(actual-amount)<1.e-12:break
        h+=(amount-actual)/(np.pi*radius(h,scale)**2)
    if abs(actual-amount)>1.e-10:raise ValueError('cup volume solve failed')
    distance,idx=cKDTree(pos).query(v,k=np.arange(1,min(6,len(pos))+1))
    weight=vol[idx]*np.exp(-(distance-distance[:,:1])/.006)
    weight/=weight.sum(axis=1,keepdims=True)
    egg=np.sum(yolk[idx]*weight,axis=1)
    field=np.sum(temp[idx]*weight,axis=1)
    # Local cream streaks disappear only as measured composition converges.
    color=np.array([1.,.963,.797])+egg[:,None]*[0.,-.412,-.762]
    return v,f,field,color**2.2,actual
