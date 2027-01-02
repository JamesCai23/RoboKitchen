"""Wet solids in the ladle, free flight, and rice-supported settling (m, s, kg).
The moving ladle carries material axes. Shell supports bound the metal
contacts. Compliant lobes resolve food against food in three dimensions.
"""
import math,ctypes as ct
from functools import lru_cache
import numpy as np
from .interfaces import tilt
from .ladle import INNER
from .basin import radius
from .lots import sites, bowls

A=np.array
G=A([0.,0.,-9.81])
phi=(np.arange(88)+.5)*2*math.pi/88
N=np.stack((np.cos(phi),np.sin(phi)),axis=1)
@lru_cache(None)
def contact_kernel():
    from .lots import BASE
    f=ct.CDLL(str(BASE / 'project.so')).separate5
    f.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*7
    f.restype=None
    return f

@lru_cache(None)
def disk_kernel():
    from .lots import BASE
    f=ct.CDLL(str(BASE/'project.so')).pan_disks
    f.argtypes=[ct.c_int]+[ct.c_void_p]*3
    f.restype=ct.c_double
    return f

def pan_disks(p,r):
    assert p.shape==(3*len(r),2) and p.flags.c_contiguous and r.flags.c_contiguous
    assert p.dtype==r.dtype==np.float64
    shift=np.empty_like(p)
    peak=disk_kernel()(len(r),p.ctypes.data,r.ctypes.data,shift.ctypes.data)
    return shift,peak

def rotate(p,angles):
    c=np.cos(angles)[:,None];s=np.sin(angles)[:,None]
    q=p.copy()
    q[:,:,1]=c*p[:,:,1]-s*p[:,:,2]
    q[:,:,2]=s*p[:,:,1]+c*p[:,:,2]
    return q

def separate(q,v,lobes,r,m,iterations):
    """Inelastic impulse from relative approach speed, with a separate
    penetration projection. Avoid turning compression into launch speed."""
    dx=np.zeros_like(q);dv=np.zeros_like(q)
    if len(q)>1:
        buffers=(q,v,lobes,r,m,dx,dv)
        assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in buffers)
        contact_kernel()(len(q),iterations,*(x.ctypes.data for x in buffers))
    return dx,dv

class Discharge:
 def init_discharge(self):
    self.airroll={}
    self.roll=np.zeros(self.N);self.spin=np.zeros(self.N)
    self.vertical=np.zeros(self.N)
    self.centre=np.zeros((self.N,3))
    self.pads=np.zeros((self.N,5,3));self.size=np.zeros((self.N,5))
    self.clearance=np.zeros((self.N,88))
    self.floor=np.zeros(self.N);self.ceiling=np.zeros(self.N)
    self.bearing={}
    self.moving={}
    self.rest_check={}
    self.exit_count=0
    self.active_ids=()
    self.contacts_tick=[]
    self.lip_J=np.zeros(3)
 def shape(self,j):
    P=self.shells[j][0]
    # Axis from the persistent strip frame, centres sampled along the
    # actual bent shell. All solidity proxies are hidden.
    u=A([math.cos(self.rot[j]),math.sin(self.rot[j]),0.])
    s=P@u
    centre=(P.min(0)+P.max(0))*.5
    self.centre[j]=centre
    self.floor[j]=P[:,2].min();self.ceiling[j]=P[:,2].max()
    self.clearance[j]=INNER-(P[:,:2]@N.T).max(0)
    self.bearing[j]=P-centre
    half=.5*(s.max()-s.min())
    # Compliant muscle, bean, aubergine, and thin folded leaves.
    pad=min(.48*np.ptp(P[:,2]),(.012 if j<20 else .0045 if j<40 else .010 if j<56 else .0038))
    centres=np.linspace(s.min()+pad,s.max()-pad,5)
    for i,loc in enumerate(centres):
        near=P[abs(s-loc)<half*.32]
        if not len(near):near=P
        c=.5*(near.min(0)+near.max(0))
        self.pads[j,i]=c+u*(loc-u@c)-centre
        self.size[j,i]=pad*min(1.,max(.74,.51*np.ptp(near[:,2])/pad))
 def reset_contact_tick(self):
    self.contacts_tick=[]
    self.lip_J=np.zeros(3)
 def contact_data(self,ids,dx,dv,kind,stage):
    J=(self.origin[ids]-self.juice[ids])[:,None]*.001*dv
    for i in np.flatnonzero((abs(dx).sum(1)>1e-7)|(abs(dv).sum(1)>1e-5)):
        self.contacts_tick.append(dict(id=int(ids[i]),pair=kind,sub=stage,
            delta_m=dx[i].copy(),delta_v=dv[i].copy(),impulse_Ns=J[i].copy()))
    return J
 def discharge(self,h):
    if tuple(self.ids['cup'])!=self.active_ids and not self.destination:
        self.active_ids=tuple(self.ids['cup'])
        for j in self.active_ids:self.shape(j)
    start,v0,a0=self.previous_grip
    da=self.angle-a0
    w=da/.05
    dt=h/5
    for l in range(5):
        sub=round(self.stroke_fraction*10)-4+l
        f=sub/10
        p=start+f*(self.p-start)
        vel=v0+f*(self.v-v0)
        angle=a0+f*da
        R=tilt(angle)
        self.advance_air(dt,sub)
        if not self.ids['cup']:continue
        ids=A(self.ids['cup'])
        m=.001*(self.origin[ids]-self.juice[ids])
        q=np.column_stack((self.X[ids],self.Y[ids]))
        v=np.column_stack((self.V[ids],self.vertical[ids]))
        g=(G-(self.v-v0)/.05)@R
        # Slip plus bath drag in a rotating, translating ladle. Wetting
        # determines sliding resistance after the free sauce has drained.
        v+=g*dt
        v[:,1:]+=dt*(w*w*(q+self.centre[ids])[:,1:]+2*w*v[:,[2,1]]*[1,-1])
        speed=np.linalg.norm(v[:,:2],axis=1)
        v[:,:2]*=np.maximum(0,1-.19*max(0,-g[2])*dt/(speed+.000001))[:,None]
        v*=np.exp(-dt*(9.5+3.6*self.glaze[ids,None]+np.where(ids[:,None]>=56,3.,0.)))
        q+=v*dt
        centre=q+self.centre[ids]
        dp,du=separate(centre,v,self.pads[ids],self.size[ids],m,3)
        q=centre-self.centre[ids]
        if self.destination:self.contact_data(ids,dp,du,'neighbour',sub)
        before=q.copy();u=v.copy()
        q[:,2]=np.maximum(q[:,2],.00045-self.floor[ids])
        v[:,2]=np.where(q[:,2]+self.floor[ids]<=.0004501,np.maximum(0,v[:,2]),v[:,2])
        # Measured shell support in each bore plane, including the rolled
        # top. A cut remains guided until its trailing point clears the lip.
        for _ in range(5):
            gap=q[:,:2]@N.T-self.clearance[ids]
            side=gap.argmax(1);d=gap[np.arange(len(ids)),side]
            hit=d>1.e-10
            if not hit.any():break
            n=N[side[hit]]
            q[hit,:2]-=d[hit,None]*n
            v[hit,:2]-=np.maximum(0,(v[hit,:2]*n).sum(1))[:,None]*n
        reaction=(v-u)*m[:,None]
        if self.destination:
            self.contact_data(ids,q-before,v-u,'metal',sub)
            self.lip_J+=R@reaction.sum(0)
            self.slide_work+=float((np.linalg.norm(reaction,axis=1)*np.linalg.norm(v,axis=1)).sum())*.11
        self.X[ids]=q[:,:2];self.Y[ids]=q[:,2]
        self.V[ids]=v[:,:2];self.vertical[ids]=v[:,2]
        if not self.destination:continue
        # A heaped piece above the rim can still be resting on the food
        # underneath. It must separate outward under the resolved load.
        if g[2]<=0:continue
        for i in np.flatnonzero((q[:,2]+self.floor[ids]>=self.scoopH+.00043)&(v[:,2]>0)):

            j=int(ids[i])
            c=q[i]+self.centre[j]
            pos=p+R@c
            velocity=vel+R@(v[i]+w*A([0.,-c[2],c[1]]))
            self.roll[j]=angle;self.spin[j]=w
            self.airroll[j]=self.destination
            wt=self.origin[j]-self.juice[j];lot=self.idkeys[j][0]
            self.ids['cup'].remove(j);self.box['cup'][lot]-=wt
            self.load-=wt*.001;self.flow+=wt/h
            self.flying.append((pos,velocity,{lot:wt},[j],self.T['cup'],self.destination))
            self.exit_count+=1
            self.record('lip_release',ids=[j],id=j,seconds=self.t+f*.05,sub=sub,
                dst=self.destination,mass_g=wt,point=pos.copy(),velocity=velocity.copy(),
                angle=angle,omega=w,xyz=p,grip_velocity=vel,local=q[i].copy(),
                centre_offset=self.centre[j].copy(),local_velocity=v[i].copy(),
                rear_m=q[i,2]+self.floor[j],lip_m=self.scoopH+.00038,
                bore_gap_m=(self.clearance[j]-N@q[i,:2]).min())
 def advance_air(self,dt,sub):
    if not self.airroll:return
    chunks=[e for e in self.flying if e[3] and e[3][0] in self.airroll]
    ids=A([e[3][0] for e in chunks])
    q=A([e[0] for e in chunks]);v=A([e[1] for e in chunks])
    q+=dt*v+.5*dt**2*G;v+=dt*G
    self.roll[ids]+=dt*self.spin[ids]
    if len(ids)>1:
        dp,du=separate(q,v,rotate(self.pads[ids],self.roll[ids]),self.size[ids],
            .001*(self.origin[ids]-self.juice[ids]),3)
        self.contact_data(ids,dp,du,'flight',sub)
    for i,(point,velocity,d,piece,T,k) in enumerate(chunks):
        point[:]=q[i];velocity[:]=v[i]
        j=piece[0]
        local=point-A(sites[k][:3])
        R=tilt(self.roll[j])
        shell=self.bearing[j]@R.T
        height=self.level(k)
        bed=self.rice_top(local[:2])
        z=local[2]+shell[:,2].min()
        # Continuous support at the first overlapping food lobe.
        touching=None
        if self.ids[k] and z<.075:
            b=A(self.ids[k]);cloud=self.centres_in_bowl(b)
            delta=local+(self.pads[j]@R.T)-cloud[:,:,None,:]
            gap=np.linalg.norm(delta,axis=-1)-self.size[b,:,None]-self.size[j]
            if gap.min()<0:touching=int(b[gap.argmin()//25])
        if z>max(height,bed) and touching is None:continue
        clear=sites[k][3]-np.linalg.norm(local[:2])
        if clear<=0:raise ValueError(('ladle spill',j,k,local))
        self.minClear=min(self.minClear,clear)
        self.deposit(k,d,piece,T,local[:2],velocity[2])
        anchor=local-R@self.centre[j]
        self.X[j]=anchor[:2];self.Y[j]=anchor[2]
        self.V[j]=.57*velocity[:2]
        self.vertical[j]=.12*min(0.,velocity[2])
        self.spin[j]*=.35
        self.moving[k]=1.6
        del self.airroll[j]
        self.record('touchdown',id=j,dst=k,seconds=self.t+.005*sub,centre=point.copy(),
            velocity=velocity.copy(),roll=self.roll[j],z_min=z,bed=bed,bath=height,
            support=touching if touching is not None else ('bath' if height>bed else 'rice'),
            transmitted_Ns=(velocity-A([*self.V[j],self.vertical[j]]))*.001*sum(d.values()))
    self.flying=[e for e in self.flying if not(e[3] and e[3][0] in ids and e[3][0] not in self.airroll)]
 @staticmethod
 def rice_top(x):
    r=np.linalg.norm(x,axis=-1)/.061
    return .015*np.maximum(0.,1.-.38*r**4)*np.clip(9*(1.09-r),0,1)
 def centres_in_bowl(self,b):
    return np.column_stack((self.X[b],self.Y[b]))[:,None]+rotate(self.pads[b]+self.centre[b,None],self.roll[b])
 def settle_bowls(self,h):
    for k in list(self.moving):
        if not self.ids[k]:continue
        ids=A(self.ids[k])
        m=(self.origin[ids]-self.juice[ids])*.001
        c=self.centre[ids,None]
        q=np.column_stack((self.X[ids],self.Y[ids]))+rotate(c,self.roll[ids])[:,0]
        v=np.column_stack((self.V[ids],self.vertical[ids]))
        height=self.level(k)
        for it in range(3):
            dt=h/3.
            # Broad faces settle on the bed. Relax roll under contact
            # torque, preserving centre position as the contact patch moves.
            self.spin[ids]-=dt*(306*self.roll[ids]+32*self.spin[ids])
            self.roll[ids]+=dt*self.spin[ids]
            ang=self.roll[ids]
            pads=rotate(self.pads[ids],ang)
            v[:,2]-=dt*np.where(ids<20,4.8,3.2)
            v*=math.exp(-dt*11)
            old=q.copy()
            q+=dt*v
            dp,du=separate(q,v,pads,self.size[ids],m,3)
            if self.airroll:self.contact_data(ids,dp,du,k,it)
            # Rice underneath or buoyancy, whichever is reached first.
            depth=np.min(pads[:,:,2]-self.size[ids],axis=1)
            z=np.maximum(self.rice_top(q[:,:2])-depth,
                height+np.where(ids<20,-.006,np.where(ids<40,.0003,np.where(ids<56,.003,.002))))
            hit=q[:,2]<=z
            q[:,2]=np.maximum(z,q[:,2])
            v[hit,2]=np.maximum(0,v[hit,2])
            v[hit,:2]*=.91
            # Same faceted wall as the liquid. For each tilted shell
            # account for the local height of every convex-hull vertex.
            for i,j in enumerate(ids):
                if math.hypot(*q[i,:2])<.035:continue
                P=self.bearing[j]@tilt(ang[i]).T+q[i]
                rad=np.linalg.norm(P[:,:2],axis=1)
                gap=rad-radius(P[:,2])
                a=gap.argmax()
                if gap[a]>0:
                    n=P[a,:2]/rad[a]
                    q[i,:2]-=gap[a]*n
                    v[i,:2]-=max(0.,v[i,:2]@n)*n
            # Reconcile the persistent velocity with the projected motion,
            # so gravity on a supported upper piece cannot accumulate.
            motion=(q-old)/dt
            v=np.sign(motion)*np.minimum(np.abs(motion),np.abs(v))
            v[np.abs(v)<.0015]=0.
        anchor=q-rotate(c,ang)[:,0]
        self.X[ids]=anchor[:,:2];self.Y[ids]=anchor[:,2]
        self.V[ids]=v[:,:2];self.vertical[ids]=v[:,2]
        self.moving[k]-=h
        # Static friction can hold compressed cuts. Test resolved centre
        # displacement over a quarter second rather than a single impulse
        # during alternation between neighbouring contacts.
        if self.moving[k]>0:
            self.rest_check.pop(k,None)
        elif k not in self.rest_check:
            self.rest_check[k]=(self.t,q.copy())
        elif self.t-self.rest_check[k][0]>=.25:
            t0,old=self.rest_check.pop(k)
            drift=np.linalg.norm(q-old,axis=1).max()
            if drift<.00048 and np.max(abs(self.spin[ids]))<.002:
                self.record('bed_rest',bowl=k,dt=self.t-t0,max_motion=drift,
                            residual_Ns=-m[:,None]*v)
                self.V[ids]=0.;self.vertical[ids]=0.;self.spin[ids]=0.
                del self.moving[k]
