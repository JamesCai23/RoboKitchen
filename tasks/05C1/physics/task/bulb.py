"""One peeled onion. Material coordinates x (pole axis), scale and azimuth.
The two sides of each prospective seam share points until the edge passes.
SI, estimated scale adhesion and resistance for this lot.
"""
import numpy as np
from scipy.spatial import cKDTree
from kernel import api, addresses
from math import pi, sin, cos
from functools import lru_cache

# Pole, transverse cuts and root. Index zero of the cut table bisects y.
planes=np.array([-35.6,-29,-23,-16.5,-10,-4.6,1.6,7,13.6,19,25,30.2,35.6])*1e-3
scales=np.array([0,.114,.232,.345,.462,.596,.722,.854,1.])
cuts=np.r_[0.,planes[1:-1]]
N=len(cuts)
EDGE=.042
@lru_cache(None)
def tissue():
    # Adjacent scales meet on the SAME eccentrically corrugated boundary.
    # The shorter inner ones taper away at the poles.
    idx,layer,side=np.indices((N,8,2)).reshape(3,-1)
    side=2*side-1
    keep=np.minimum(abs(planes[idx]),abs(planes[idx+1]))<planes[-1]*scales[layer+1]
    idx,layer,side=[p[keep] for p in (idx,layer,side)]
    a,r,t=np.mgrid[0:1:5j,0:1:2j,-pi/2:pi/2:25j]
    # Use common x samples even where inner scales terminate inside a slice.
    x=planes[idx,None]+np.diff(planes)[idx,None]*a.ravel()
    R=scales[layer[:,None]+r.astype(int).ravel()]
    u=x/planes[-1]; t=t.ravel()
    q=np.sqrt(np.maximum(0.,R**2-u**2))
    phi=np.where(side[:,None]>0,t,pi-t)
    ripple=1+.018*np.sin(3*phi+3*u)+.008*np.cos(7*phi+u)+.009*np.sin(11*phi+5*u+3*R)
    y=.033*q*np.cos(phi)*ripple*(1+.071*u)
    z=.031*q*np.sin(phi)*ripple*(1-.08*u)
    z=np.maximum(-.0304,z+.00093*u)+.0304
    xyz=np.stack([x,y,z],-1)
    # Six oriented patches of a closed cell. Split normals across cut edges.
    ix=np.arange(a.size).reshape(a.shape)
    nodes=[];faces=[];edge=[]
    for dim in range(3):
        for end in (0,-1):
            v=np.moveaxis(ix,dim,0)[end]
            s=np.arange(v.size).reshape(v.shape)+len(nodes)
            nodes.extend(v.ravel())
            edge.extend([1. if dim==1 else 0.]*v.size)
            i,j,k,l=[w.ravel() for w in (s[:-1,:-1],s[1:,:-1],s[1:,1:],s[:-1,1:])]
            f=np.vstack([np.stack([i,j,k],1),np.stack([k,l,i],1)])
            faces.extend(f[:,::(1 if end else -1)*(-1)**dim])
    xyz=xyz[:,nodes]
    f=np.asarray(faces)
    fc=np.where(side[:,None,None]>0,f,f[:,::-1])
    tri=xyz[np.arange(len(idx))[:,None,None],fc]
    v6=np.einsum('ijk,ijk->ij',tri[:,:,0],np.cross(tri[:,:,1],tri[:,:,2]))
    vol=v6.sum(1)/6
    chosen=vol>1e-12
    idx,layer,side,xyz,fc,vol=[v[chosen] for v in (idx,layer,side,xyz,fc,vol)]
    center=(v6[chosen,:,None]*tri[chosen].sum(2)).sum(1)/(24*vol[:,None])
    membrane=np.array(edge)[None,:]
    tone=.06*np.cos(phi[:,nodes]*9+u[:,nodes]*2)+.06*(r.ravel()[nodes]-.5)
    tone=tone[chosen]+.04*np.sin(22*layer[:,None])-.135*membrane
    return idx,layer,side,xyz,fc,vol,center,tone,membrane

class Bulb:
    def __init__(s,mass):
        s.idx,s.layer,s.side,s.v,s.faces,vol,s.center,s.tone,s.membrane=tissue()
        s.mass=mass*vol/vol.sum()
        s.damage=np.zeros(N);s.work=np.zeros(N);s.kerf=np.zeros(N)
        s.top=np.empty(N);s.low=np.empty(N);s.span=np.empty(N)
        for j,x in enumerate(cuts):
            dim=0 if j else 1
            edge=s.v[np.abs(s.v[:,:,dim]-x)<1e-8]
            s.top[j]=edge[:,2].max();s.low[j]=edge[:,2].min()
            s.span[j]=np.max(abs(edge[:,1-dim]))
        s.free=False;s.impulse=s.shear=0.
        s.bond_cache=None
        s.ids=500+np.arange(len(vol))
        stride=s.v.shape[1]
        s.tri=np.ascontiguousarray((s.faces+np.arange(len(vol))[:,None,None]*stride).reshape(-1,3),'i')
        s.point_ids=np.repeat(s.ids,stride).astype('i')
        s.base_color=np.array([.94,.902,.714])+s.tone[:,:,None]
        s.base_color[:,:,2]-=.09*s.membrane
        s.draw_key=None
        s.rest=s.v-s.center[:,None,:]
        s.active=False
    def resistance(s,blade,base,j,goal):
        # Check lateral error, edge direction, full span and actual descent.
        x,y,z=blade.p-base
        align=abs(cos(blade.yaw)) if not j else abs(sin(blade.yaw))
        error=abs(x-cuts[j]) if j else abs(y)
        if error+align*s.span[j]>.00075 or s.span[j]+abs(y if j else x)>EDGE:return 0.
        if z>s.top[j] or z<s.low[j]-.0005 or goal[2]>=blade.p[2]:return 0.
        return min(6.,1.6+3.8*s.span[j]/.036+.55*sin(1400*z))
    def sever(s,blade,base,j,force,area,before):
        if force/area<30000 or before[2]<=blade.p[2]:return 0.
        z=blade.p[2]-base[2]
        d=s.top[j]-s.low[j]
        old=s.damage[j]
        # Only swept material can fracture. Never bridge a missed pass.
        if before[2]-base[2]>s.top[j]-old*d+.0035:return 0.
        s.damage[j]=max(old,min(1.,(s.top[j]-z)/d))
        energy=force*(s.damage[j]-old)*d
        s.work[j]+=energy
        s.kerf[j]=min(.00257,s.work[j]*.064)+.00146*s.work[j]
        return energy
    def bonded(s):
        key=(s.damage.tobytes(),s.kerf.tobytes())
        if s.bond_cache is not None and s.bond_cache[0]==key:return s.bond_cache[1]
        v=s.v.copy()
        for j in np.flatnonzero(s.damage):
            bottom=s.top[j]-s.damage[j]*(s.top[j]-s.low[j])
            open_ratio=np.clip((s.v[:,:,2]-bottom)/.002,0,1) if s.damage[j]<1 else 1.
            if not j:v[:,:,1]+=s.side[:,None]*s.kerf[j]*.5*open_ratio
            else:
                # Cut from right to left. Wedge acts on the already free side,
                # with elastic indentation of the stationary face.
                v[:,:,0]+=((s.idx>=j)[:,None]-.5*np.exp(-((s.v[:,:,0]-cuts[j])/.003)**2))*s.kerf[j]*open_ratio
        s.bond_cache=(key,v)
        return v
    def strike(s,b,pan,dt):
        # The fixture carries the sliced lot. Slip between scales needs
        # impact on the cooking surface after all load-bearing seams fail.
        if s.free or s.damage.min()<.99999 or min(s.work)<=0:return
        impulse=max(0.,b.normal-b.m*9.81)*dt
        if impulse<.012:return
        s.impulse=impulse
        s.free=s.active=True
        released=s.bonded()
        s.pos=s.center+b.p-pan.p+(released-s.v).mean(1)
        s.rest=released-(s.center+(released-s.v).mean(1))[:,None,:]
        # Rebound and sliding depend on the normal impulse and scale mass.
        rng=np.random.default_rng(592)
        angle=np.arctan2(s.center[:,1],s.center[:,0])+rng.uniform(-.74,.74,len(s.mass))
        speed=impulse/b.m
        speed_xy=speed*rng.uniform(.24,.75,len(s.mass))
        s.vel=np.column_stack([speed_xy*np.cos(angle),speed_xy*np.sin(angle),speed*rng.uniform(.04,.31,len(s.mass))])
        s.roll=np.zeros_like(angle);s.yaw=s.roll.copy()
        s.spin=rng.uniform(-1,1,len(angle))*speed/.046
        s.fall=np.sign(s.center[:,0])*speed*rng.uniform(6,11,len(s.mass))
        s.bound=np.max(np.linalg.norm(s.rest,axis=2),axis=1)
        # Samples on the middle of each arc. Use their swept positions
        # for shear and contact between scales, rather than a filled disk.
        s.arc=(s.rest[:,0:25:3]+s.rest[:,25:50:3]+s.rest[:,50:75:3]+s.rest[:,75:100:3])*.25
        s.pitch=0
        # Directional support of the actual cut shell about its centroid.
        angles=np.linspace(-pi/2,pi/2,101)
        cs=np.array([(sin(a),cos(a)) for a in angles])
        s.feet=np.empty((len(angles),len(s.pos)))
        s.rest=np.ascontiguousarray(s.rest)
        s.arc=np.ascontiguousarray(s.arc)
        assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in
                   (s.pos,s.vel,s.mass,s.spin,s.roll,s.bound))
        s.m_contact=np.empty_like(s.mass);s.v_contact=np.empty_like(s.mass)
        s.force=np.empty((len(s.mass),2));s.length=np.empty_like(s.mass)
        s.xy=np.empty((s.arc.shape[0]*s.arc.shape[1],2))
        api().ribbon_feet(*s.rest.shape[:2],len(angles),*addresses(s.rest,cs,s.feet))
    def advance(s,dt,world,spoon):
        if not s.active:return 0.
        p=s.pos;v=s.vel
        # Rollover under gravity, unilateral floor, viscous oil and rim.
        if s.pitch==0:
            s.roll+=dt*s.fall
            flat=abs(s.roll)>=pi/2
            s.roll=np.clip(s.roll,-pi/2,pi/2)
            s.fall+=dt*np.sign(s.fall)*34*np.cos(s.roll)
            s.fall[flat]=0.
            settled_roll=flat.all()
        else:
            # All rolls reached a stop and their angular rates are zero.
            settled_roll=True
        s.yaw+=dt*s.spin;s.spin*=1-6*dt
        tip=d=None
        if spoon is not None:
            tip=spoon.p-world.pan.p
            d=p-tip
        if settled_roll:
            collide=s.pitch%3==0
            if collide or tip is not None:
                c=np.cos(s.yaw);sn=np.sin(s.yaw)
                api().ribbon_arcs(*s.arc.shape[:2],*addresses(s.arc,p,s.roll,c,sn,s.xy),
                                  tip.ctypes.data if tip is not None else None,
                                  d.ctypes.data if d is not None else None)
            if collide:
                pairs=cKDTree(s.xy).query_pairs(.0052,output_type='ndarray')
                assert pairs.dtype==np.int64 and pairs.flags.c_contiguous
                api().ribbon_impulses(*s.arc.shape[:2],len(pairs),*addresses(pairs,s.xy,s.mass,v))
            s.pitch+=1
        if spoon is not None:
            force=s.force
            api().ribbon_force(len(p),*addresses(d,spoon.v,v,s.mass,force,s.length))
            scale=min(1.,2./max(1.e-10,s.length.sum()))
            api().ribbon_push(len(p),dt,scale,*addresses(d,s.mass,v,s.spin,force,s.length))
            spoon.v[:2]-=dt*force.sum(0)/spoon.m
            work=dt*s.length.sum()*np.linalg.norm(spoon.v[:2])
            s.shear+=work
            world.drag+=work
        touched=api().ribbon_floor(len(p),dt,*addresses(s.roll,s.feet,s.bound,s.mass,p,v,s.m_contact,s.v_contact))
        rep=s.m_contact[:touched]@s.v_contact[:touched]/dt
        if settled_roll and touched==len(p) and spoon is None and np.max(abs(v))<.006 and np.max(abs(s.spin))<.06:
            v[:]=0.;s.spin[:]=0.
            s.active=False
        return rep
    def vertices(s,w):
        if not s.free:return w.bodies['onion'].p+s.bonded()
        x,y,z=s.rest.transpose(2,0,1)
        c=np.cos(s.roll)[:,None];sn=np.sin(s.roll)[:,None]
        X=x*c+z*sn;Z=z*c-x*sn
        c=np.cos(s.yaw)[:,None];sn=np.sin(s.yaw)[:,None]
        return w.pan.p+s.pos[:,None,:]+np.stack([X*c-y*sn,X*sn+y*c,Z],-1)
    def surface(s,w):
        H=w.heat
        pose=(*w.pan.p,s.pos.tobytes(),s.roll.tobytes(),s.yaw.tobytes()) if s.free else (
            *w.bodies['onion'].p,s.damage.tobytes(),s.kerf.tobytes())
        key=(s.free,pose)
        if key!=s.draw_key:
            s.world_xyz=s.vertices(w)
            s.points=np.ascontiguousarray(s.world_xyz.reshape(-1,3),'f')
            s.draw_key=key
        # Retain double precision until wetting has been evaluated. Thermal
        # updates never require re-uploading unchanged normals or topology.
        wetting=(key,w.pan.p[2]+w.level,w.soup) if s.free and w.soup else None
        color_key=(H.soft,wetting)
        if color_key!=getattr(s,'color_key',None):
            c=s.base_color*(1.+H.soft*np.array([-.14,-.29,-.53]))
            if wetting:
                wet=np.clip((wetting[1]-s.world_xyz[:,:,2])*530,0,1)*min(1.,w.soup/300)
                c+=wet[...,None]*(np.array([.58,.061,.009])-c)*.79
            s.colors=np.ascontiguousarray(c.reshape(-1,3),'f')
            s.color_key=color_key
        return s.points,s.tri,s.colors,np.full(len(s.points),H.onion,'f'),s.point_ids
    def report(s):
        return dict(cuts=s.damage.copy(),work_J=s.work.copy(),kerf_m=s.kerf.copy(),layers=len(s.mass),
                    first_id=500,mass_g=s.mass*1000,impact_Ns=s.impulse,free=s.free,stir_J=s.shear,
                    pan_xyz=s.pos.copy() if s.free else None,yaw=s.yaw.copy() if s.free else None,
                    velocity=s.vel.copy() if s.active else None,roll=s.roll.copy() if s.free else None)
