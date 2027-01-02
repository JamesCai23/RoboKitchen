"""Dry-lot deposition with face-local attachment. SI, geometry and thermal share support."""
import numpy as np
from scipy.spatial import cKDTree
from .anatomy import Mesh

def intersect(m,source,speed):
    # Thin horizontal columns of flight. Iterate time-of-flight over the actual sloped top.
    inds=m.face[np.all(m.uvw[m.face,2]>.99999,axis=1)]
    tri=m.xyz[inds]
    search=cKDTree(tri[:,:,:2].mean(1))
    z=np.full(len(speed),.021)
    for _ in range(4):
        xy=np.asarray(source[:2])+speed*np.sqrt(2*(source[2]-z[:,None])/9.81)
        _,index=search.query(xy,k=36)
        verts=tri[index]
        a,b,c=verts.transpose(2,0,1,3)
        ab=b-a
        ac=c-a
        ap=xy[:,None,:]-a[:,:,:2]
        def cross(u,v):return u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
        det=cross(ab,ac)
        u=cross(ap,ac)/np.where(abs(det)>1.e-15,det,1.)
        v=cross(ab,ap)/np.where(abs(det)>1.e-15,det,1.)
        valid=(u>=0)&(v>=0)&(u+v<=1)&(abs(det)>1.e-15)
        nz=a[:,:,2]+u*ab[:,:,2]+v*ac[:,:,2]
        hit=np.where(valid,nz,-1).argmax(1)
        j=np.arange(len(xy)),hit
        ok=valid.any(1)
        z=np.where(ok,nz[j],0.)
    bary=np.stack([1-u[j]-v[j],u[j],v[j]],1)
    return ok,inds[index[j]],bary,z,xy

def shards(kg,salt):
    """A chipped prism per measured particle, conserved through flight and impact.

    The sample's actual mass is an immutable seed. A height and aspect spectrum
    distinguishes split pepper husks from the more equant salt crystals.
    """
    keep=kg[:,None]
    phi=keep*1.25374e8
    cos=np.cos;sin=np.sin
    salt=salt[:,None]
    j=np.arange(5)[None,:]
    angle=j*(2*np.pi/5)+.136*sin(2.51*j+phi)+.098*cos(3.4*j-3.4*phi)
    radius=.904+.11*sin(1.7*phi+3.3*j)+.105*cos(5*phi-1.6*j)
    aspect=np.where(salt,1.21+.227*sin(2.45*phi),1.01+.144*sin(2.45*phi))
    a=radius*cos(angle)*aspect
    b=radius*sin(angle)/np.sqrt(aspect)
    taper=.69+.145*cos(3.34*phi+1.9*j)+.105*sin(1.57*phi-2.1*j)
    high=np.where(salt,1.23,1.54)*(.90+.215*sin(3*phi)+.16*cos(1.6*phi+2.3*j))
    u=np.column_stack((a,a*taper+.14*sin(2.81*phi)))
    v=np.column_stack((b,b*taper+.093*cos(1.74*phi)))
    # The basal face sits on its actual support tangent after landing.
    pos=np.stack((u*cos(phi)-v*sin(phi),u*sin(phi)+v*cos(phi),
                  np.column_stack((np.zeros_like(a),high))),axis=2)
    face=[]
    for k in range(5):
        h=(k+1)%5
        face.extend([[k,h,h+5],[k,h+5,k+5]])
    for k in range(1,4):face.extend([[0,k+1,k],[5,k+5,k+6]])
    face=np.array(face)
    a,b,c=pos[:,face,:].transpose(2,0,1,3)
    volume=np.sum(np.cross(a,b)*c,axis=(1,2))/6
    if np.any(volume<=0.):raise ArithmeticError('degenerate grain')
    scale=(kg/np.where(salt[:,0],2165,840)/volume)**(1/3)
    pos*=scale[:,None,None]
    # Vary the transmitted path at each chipped top and edge.
    depth=scale[:,None]*.19+.81*pos[:,:,2]
    trans=np.exp(-depth*875.)
    kernel=.5+.5*sin(phi*1.72+keep*2.08e7+np.arange(10)*.28)
    pepper=np.array([.012,.007,.003])+np.array([.171,.104,.041])*kernel[:,:,None]**2.73
    gain=1+.142*sin(phi+.67*np.arange(10))
    through=np.where(salt,trans*gain,0.)
    base=np.where(salt[:,:,None],np.array([.927,.887,.831])*(1-trans[:,:,None]),pepper)*gain[:,:,None]
    rough=np.where(salt,.204,.47)+.061*cos(phi+np.arange(10)*1.48)
    return pos,face,base,through,rough

def shard_faces(n,face):
    return (face[None]+(np.arange(n)*10)[:,None,None]).reshape(-1,3)

def deposited(f,m,C=None):
    if not f.grains:return None
    salt=np.array([g[0]=='salt' for g in f.grains])
    kg=np.array([g[1] for g in f.grains])
    indices=np.array([g[2] for g in f.grains])
    bary=np.array([g[3] for g in f.grains])
    a,b,c=m.xyz[indices].transpose(1,0,2)
    p=np.sum(m.xyz[indices]*bary[:,:,None],axis=1)
    N=np.cross(b-a,c-a)
    N/=np.maximum(1e-13,np.linalg.norm(N,axis=1)[:,None])
    X=np.cross(N,[0.,1.,0.])
    X/=np.maximum(1e-13,np.linalg.norm(X,axis=1)[:,None])
    Y=np.cross(N,X)
    raw,face,base,through,rough=shards(kg,salt)
    pts=p[:,None]+raw@np.stack((X,Y,N),axis=1)
    faces=shard_faces(len(raw),face)
    substrate=np.sum(m.rgb[indices]*bary[:,:,None],axis=1)
    color=np.clip(base+through[:,:,None]*substrate[:,None],.001,1.)
    uvw=(m.uvw[indices]*bary[:,:,None]).sum(1)
    if C is None:C=f.mapped()[0][:,3]
    temp=(C[indices]*bary).sum(1)
    g=Mesh(pts.reshape(-1,3),faces,color.reshape(-1,3),rough.ravel(),
           np.repeat(uvw,10,0),np.repeat(np.where(salt,4,5),10),np.repeat(m.block[indices[:,0]],10))
    g.transmission=np.ascontiguousarray(np.column_stack([base.reshape(-1,3),through.ravel()]),np.float64)
    return g,np.repeat(temp,10)
