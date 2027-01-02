"""Vertical unilateral contact on the actual slotted steel surface, in metres."""
import numpy as np
from math import sin, cos
# Plane rectangles in the blade coordinates. They define the drawing as well.
length=.110
reach=.054
panels=[(-.030,.030,-.005,0.),(-.030,.030,-length,-length+.009)]
panels += [(x-.003,x+.003,-length+.009,-.005) for x in np.linspace(-.027,.027,7)]

def head(tint,metal):
    for left,right,back,front in panels:
        ring=np.array([[left,back],[right,back],[right,front],[left,front]])
        # The sharpened wedge tapers continuously on the underside.
        depth=np.clip(.00026-.048*ring[:,1],0,.00110)
        v=np.r_[np.c_[ring,np.zeros(4)],np.c_[ring,-depth]]
        f=[[0,1,2],[2,3,0],[4,6,5],[6,4,7]]
        for i in range(4):
            j=(i+1)%4
            f.extend([[i,i+4,j+4],[j+4,j,i]])
        yield v,np.array(f),tint(metal,8)

def trim(tri,dim,limit,sign):
    # Clip a convex polygon batch to one halfspace. Padded vertices are
    # duplicate endpoints. Only pieces near an opening need this narrow phase.
    a=tri[:,:,dim]
    outside=(a-limit)*sign<0
    if not outside.any():return tri
    keep=~outside.all(axis=1)
    tri=tri[keep]
    if not len(tri):return tri
    outside=outside[keep]
    a=tri[:,:,dim]
    b=np.roll(a,-1,axis=1)
    crossing=outside!=np.roll(outside,-1,axis=1)
    i,j=np.nonzero(crossing)
    if not len(i):return tri
    t=(limit-a[i,j])/(b[i,j]-a[i,j])
    pts=tri[i,j]+t[:,None]*(tri[i,(j+1)%tri.shape[1]]-tri[i,j])
    flag=np.stack([~outside,crossing],axis=2).reshape(len(tri),-1)
    order=(flag.cumsum(1)-1)
    out=np.empty((len(tri),order.max()+1,3))
    i0,j0=np.nonzero(~outside)
    out[i0,order[i0,2*j0]]=tri[i0,j0]
    out[i,order[i,2*j+1]]=pts
    ii,jj=np.nonzero(np.arange(out.shape[1])[None,:]>order[:, -1:])
    out[ii,jj]=out[ii,0]
    return out

def closest(x,y,z,faces,cp):
    # y is horizontal distance from the tip. z is *vertical* separation
    # from the infinite plane. Both are affine over each triangle.
    # First locate a feasible upper bound, then clip any lower facets
    # crossing a slot, heel, side or leading edge.
    over=(abs(x)<=.030)&(y>=-length*cp)&(y<=0)
    over&=(y>=-.005*cp)|(y<=(-length+.009)*cp)|(abs(x-.009*np.rint(x/.009))<=.003)
    ix=np.argmin(np.where(over,z,np.inf))
    if over[ix]:
        best=z[ix]
        pt=(x[ix],y[ix],best)
    else:
        if y.min()>0 or y.max()<-length*cp or np.min(abs(x))>.030:return None,None
        best=np.inf
        pt=None
    # A face cannot lower the distance unless at least one of its
    # vertices is lower. Unconstrained minima usually lie on a tine.
    lower=z<best-1.e-10
    if not lower.any():return best,pt
    f=faces[lower[faces[:,0]]|lower[faces[:,1]]|lower[faces[:,2]]]
    xx,yy,zz=x[f],y[f],z[f]
    loX=xx.min(1);hiX=xx.max(1);loY=yy.min(1);hiY=yy.max(1)
    zz0=zz.min(1)
    for l,r,b,t in panels:
        b,t=b*cp,t*cp
        ids=(hiX>=l)&(loX<=r)&(hiY>=b)&(loY<=t)&(zz0<best-1.e-10)
        if not ids.any():continue
        q=np.stack([xx[ids],yy[ids],zz[ids]],axis=2)
        for d,w,s in ((1,t,-1),(1,b,1),(0,l,1),(0,r,-1)):
            q=trim(q,d,w,s)
            if not len(q):break
        if not len(q):continue
        q=q.reshape(-1,3)
        p=q[np.argmin(q[:,2])]
        if p[2]<best:best=p[2];pt=p
    return (best,pt) if pt is not None else (None,None)

def distance(m,g):
    from . import shapes
    # Shared compacted local mesh. Its topology changes with cohesion.
    # Continuous moisture shrinkage is applied separately on every substep.
    if not hasattr(m,'contact_mesh'):m.contact_mesh={}
    old=m.contact_mesh.get(g)
    if old is None or old[0]!=m.bond[g]:
        v,f,_=shapes.merge([shapes.layer(m,g,j,local=True) for j in range(3)])
        f=np.asarray(f,dtype=np.int32)
        old=m.contact_mesh[g]=(m.bond[g],v.T.copy(),f)
    _,(x,y,z0),f=old
    z=shapes.dry_z(m,g,z0)
    c,s=cos(m.turn[g]),sin(m.turn[g])
    dx,dy,dz=m.pats[g]-m.spade
    cy,sy=cos(m.handle_angle),sin(m.handle_angle)
    cp,sp=cos(m.pitch),sin(m.pitch)
    X=x+dx
    Y=y*c-z*s+dy
    along=cy*Y-sy*X
    val,pt=closest(cy*X+sy*Y,along,dz+y*s+z*c+(sp/cp)*along,f,cp)
    if pt is None:return None,None
    return val,np.array([pt[0],pt[1]/cp,0.])
