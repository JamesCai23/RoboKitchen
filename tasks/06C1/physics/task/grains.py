"""Prepared basmati. Settle the measured serving once in its rice bowl."""
from .anatomy import *

@lru_cache(None)
def basmati(i):
    rng=np.random.default_rng(6011+i)
    n=3760
    # Different taper at the germ and tip, with a bowed starch body.
    s=np.linspace(-1.52,1.52,10)
    u=np.sin(s)
    w=np.cos(s)**.76*(1-.11*u)
    theta=np.arange(8)*pi/4
    dim=np.clip(rng.normal(1,[.112,.089,.095],(n,3)),.65,1.34)*[.00454,.00142,.00128]
    # Integrate section area and match each 150 g portion at hydrated density.
    ml=pi*np.sum(np.prod(dim,axis=1))*np.sum(np.diff(u)*(w[:-1]**2+w[:-1]*w[1:]+w[1:]**2)/3)*1e6
    dim*=(150/(ml*1.033))**(1/3)
    bow=rng.normal(.00023,.00021,(n,1))
    tilt=rng.uniform(-.0007,.0007,(n,1))
    # Candidate translations compete on resting height. Sample upper and
    # lower envelopes at contact points, with slight compression of starch.
    trials=18
    phi=rng.uniform(0,2*pi,(n,trials))
    rho=np.sqrt(rng.uniform(0,1,(n,trials)))
    rr=rho*(1+.036*np.sin(5*phi+i)+.032*np.cos(7*phi+1.3))
    cx=.048*rr*np.cos(phi)
    cy=.071*rr*np.sin(phi)
    yaw=rng.normal(0,1.06,(n,trials))+1.28*np.sin(47*cx+33*cy+i)+.79*np.cos(65*cy)
    cs,sn=np.cos(yaw),np.sin(yaw)
    U,V=np.meshgrid(np.linspace(-.91,.91,9),[-.76,0,.76])
    U=U.ravel();V=V.ravel()
    W=(1-U*U)**.38*(1-.11*U)
    dx=dim[:,0:1]*U
    dy=dim[:,1:2]*(V*W)+bow*(1-U*U)
    rise=dim[:,2:3]*(W*np.sqrt(1-V*V))
    high=rise+tilt*U
    under=.86*rise-tilt*U
    xmap=np.rint((cx[...,None]+cs[...,None]*dx[:,None]-sn[...,None]*dy[:,None])/.001).astype(int)+85
    ymap=np.rint((cy[...,None]+sn[...,None]*dx[:,None]+cs[...,None]*dy[:,None])/.001).astype(int)+85
    atlas=np.zeros(171*171)
    samples=ymap*171+xmap
    points=np.empty((n,3))
    angles=np.empty((n,1))
    bias=.015*rho**3+.002*np.cos(phi*3+38*cx)
    for j in range(n):
        low=(atlas[samples[j]]+under[j]).max(1)
        k=np.argmin(low+bias[j])
        z=max(low[k],np.max(rise[j]-tilt[j]*U))
        points[j]=[cx[j,k],cy[j,k],z]
        angles[j]=yaw[j,k]
        np.maximum.at(atlas,samples[j,k],z+high[j])
    U,B=np.meshgrid(u,theta,indexing='ij')
    W=np.broadcast_to(w[:,None],U.shape).ravel()
    U=U.ravel();B=B.ravel()
    x=dim[:,0:1]*U
    y=dim[:,1:2]*W*np.cos(B)+bow*(1-U*U)
    z=dim[:,2:3]*W*np.sin(B)*(1-.073*np.cos(3*B+U))+tilt*U
    a=np.cos(angles);b=np.sin(angles)
    v=points[:,None,:]+np.stack([x*a-y*b,x*b+y*a,z],axis=2)
    v[:,:,2]=np.maximum(v[:,:,2],0.)
    count=len(U)
    f=grid(len(u),len(theta),True)[None]+np.arange(n)[:,None,None]*count
    shade=np.clip(rng.normal(.977,.041,(n,1))+.032*U-.018*np.cos(2*B),.8,1.08)
    c=shade[...,None]*[.943,.832,.645]
    return v.reshape(-1,3),f.reshape(-1,3),c.reshape(-1,3),np.full(n*count,T)
