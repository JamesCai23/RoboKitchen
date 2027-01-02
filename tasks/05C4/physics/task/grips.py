"""Externally supported spring finger fixtures for 05C4. No body pose writes.

Each head seats two contact tips on distinct measured surface patches. A
closed pair can resist up to 2 mu N in shear. The bowl insert closes from
below, and its reaction enters the bowl's linear and angular momentum solve.
"""
import numpy as np
from lens import names, rotation, MODEL, ROOT
from math import sin,cos
BOWL=names.index('bowl')
ROOT_ID=names.index('root')
MU=.54
PRELOAD=.39
LIMIT=2*PRELOAD*MU
MOMENT=.018

class Grips:
    def __init__(self):
        self.seats={}
        self.attached=set()
        self.gap=.06
        self.carrier=None
        self.log={}
        self.last={}
        self.shadow={}
        self.release={}
        self.disable=False
        with np.load(ROOT/'surface.npz') as f:
            self.root=np.vstack([f[str(j)][:,:3] for j,(name,kind,gate) in enumerate(MODEL['info']) if name=='root'])

    def patches(self,w,i,under=False):
        if i==ROOT_ID:
            p=self.root@rotation(*w.q[i,3:]).T
            p[:,:2]+=w.q[i,:2]
        else:p=w.surfaces.get(i,w).vertex
        axis=int(np.ptp(p[:,0])<np.ptp(p[:,1]))
        x=p[:,axis];span=np.ptp(x)
        points=[]
        for offset in (.33,.67):
            focus=x.min()+span*offset
            objective=(1 if under else -1)*p[:,2]+3.*abs(x-focus)
            at=p[objective.argmin()].copy()
            at[2]+=w.q[i,2]
            points.append(at)
        return np.array(points)

    def close(self,w,ids,under=False):
        if self.seats:raise RuntimeError('fixture already occupied')
        self.under=under
        self.gap=0. if under else .055
        for i in ids:
            seat=self.patches(w,i,under)
            self.seats[i]=(seat-w.q[i,:3])@rotation(*w.q[i,3:])
            self.shadow[i]=seat
        self.release={}

    def engage(self,w):
        # The two ends of the soft tips must seat, allowing 1.5 mm compliance.
        for i,at in self.shadow.items():
            surface=self.patches(w,i,self.under)
            # Tips are separately sprung along their approach. Slide each
            # carriage over the material patch before the final closing stroke.
            # Check both tips against actual deformed vertices. A remote
            # command cannot engage the fixture across an air gap.
            if i!=ROOT_ID:
                p=w.surfaces.get(i,w).vertex+[0.,0.,w.q[i,2]]
                surface=np.stack([p[np.argmin(np.sum((p-point)**2,axis=1))] for point in at])
            distance=np.linalg.norm(at-surface,axis=1)
            if np.max(distance)>.0015:
                raise RuntimeError(('no spring contact',names[i],distance))
            self.seats[i]=(surface-w.q[i,:3])@rotation(*w.q[i,3:])
            if self.gap>.0015 or np.linalg.norm(surface[0]-surface[1])<.002:
                raise RuntimeError(('open grip',names[i],self.gap))
        self.attached=set() if self.disable else set(self.seats)

    def points(self,w,i):
        if i in getattr(self,'attached',()):
            q=w.q[i]
            return self.seats[i]@rotation(*q[3:]).T+q[:3]
        return self.release.get(i,self.shadow[i])

    def release_all(self,w):
        self.release={i:self.points(w,i).copy() for i in self.seats}
        self.attached=set()
        self.carrier=None

    def clear(self):
        self.seats.clear();self.shadow.clear();self.release.clear()
        self.attached=set()

    def lock_bowl(self,w,ids):
        # The insert captures a supported load, it cannot acquire free pieces.
        if not all(w.contacts.get(i)=='bowl' for i in ids):raise RuntimeError('unseated insert')
        self.close(w,ids,True)
        self.engage(w)
        if self.attached:
            self.carrier=np.asarray(ids)
            self.offset=w.q[self.carrier,:3]-w.q[BOWL,:3]
            self.theta=w.q[BOWL,5]
            self.initial=w.q[self.carrier,5]-self.theta

    def begin(self,w):
        self.total=np.zeros_like(w.q)
        self.peak=np.zeros(len(names))
        self.work=np.zeros(len(names))
        self.log={}

    def supported(self,i):
        return i in getattr(self,'attached',())

    def collect(self,ids,forces,v,h):
        self.total[ids]+=forces*h
        self.peak[ids]=np.maximum(self.peak[ids],np.linalg.norm(forces[:,:3],axis=1))
        self.work[ids]+=np.sum(forces*v,axis=1)*h

    def drive(self,w,indices,accel,h,inertia):
        rows=np.array([k for k,i in enumerate(indices) if names[i][0] in 'EK' or i==ROOT_ID],dtype=int)
        if not len(rows):return
        ids=indices[rows]
        a=accel[rows]
        a[[not self.supported(i) for i in ids]]=0.
        force=a[:,:3]*w.inertia_mass[ids,None]
        torque=a[:,3:]*inertia[ids,None]
        f=np.minimum(1.,LIMIT/np.maximum(1e-12,np.linalg.norm(force,axis=1)))
        g=np.minimum(1.,MOMENT/np.maximum(1e-12,np.linalg.norm(torque,axis=1)))
        a[:,:3]*=f[:,None];a[:,3:]*=g[:,None]
        self.collect(ids,np.column_stack((force*f[:,None],torque*g[:,None])),w.v[ids]+.5*h*a,h)
        accel[rows]=a

    def constrain(self,w,h,inertia):
        """Dense bowl insert, 4 generalized coordinates. Gravity is already
        integrated. Project velocities and return equal reaction to the carrier."""
        ids=self.carrier
        if ids is None:return
        b=BOWL
        mass=w.inertia_mass
        m=mass[ids]
        q=w.q;v=w.v
        theta=q[b,5]-self.theta
        r=self.offset@rotation(0,0,theta).T
        tangent=np.column_stack([r[:,2],np.zeros(len(ids)),-r[:,0]])
        # Center the system to remove the translation/rotation cross term.
        M=mass[b]+m.sum()
        axis=(m@tangent)/M
        momentum=mass[b]*v[b,:3]+m@v[ids,:3]
        L=inertia[b]*v[b,5]+inertia[ids]@v[ids,5]+np.sum(m[:,None]*tangent*v[ids,:3])
        effective=inertia[b]+inertia[ids].sum()+m@np.sum(tangent**2,axis=1)-M*(axis@axis)
        spin=(L-momentum@axis)/effective
        # Secant velocity integrates a rotating grip without radial drift.
        velocity=(self.offset@rotation(0,0,theta+h*spin).T-r)/h
        origin=(momentum-m@velocity)/M
        delta=np.column_stack([origin+velocity-v[ids,:3],-v[ids,3:5],spin-v[ids,5]])
        forces=np.column_stack([m[:,None]*delta[:,:3],inertia[ids,None]*delta[:,3:]])/h
        if np.max(np.linalg.norm(forces[:,:3],axis=1))>LIMIT or np.max(abs(forces[:,5]))>MOMENT:
            w.event('insert_slip',float(np.max(np.linalg.norm(forces[:,:3],axis=1))))
            self.release_all(w)
            return
        self.collect(ids,forces,v[ids]+.5*delta,h)
        v[ids]+=delta
        v[b,:3]=origin
        v[b,5]=spin

    def report(self,w,dt):
        for i in np.flatnonzero(self.peak):
            f=self.total[i]/dt
            at=self.points(w,i)
            arm=at.mean(0)-w.q[i,:3]
            moment=f[3:]-np.cross(arm,f[:3])
            self.log[names[i]]=dict(source='bowl_insert' if self.under else 'pinch',
                patches_m=at.tolist(),normal_each_N=PRELOAD,force_N=f[:3].tolist(),
                moment_at_patches_Nm=moment.tolist(),reaction_N=(-f[:3]).tolist(),
                peak_N=float(self.peak[i]),work_J=float(self.work[i]),limit_N=LIMIT,dt_s=dt)
            if self.under:
                w.J[i,:3]+=self.total[i,:3]
                w.J[BOWL,:3]-=self.total[i,:3]
                w.transmitted[names[i]]=('bowl_insert',float(f[2]),at[:,2].mean())
                w.contacts[i]='bowl_insert'

    def heads(self,w):
        for i in self.seats:
            points=self.points(w,i)
            if self.under:
                # Recessed insert fingers go from the bowl floor up to the
                # contacted underside. Retraction is along the local normal.
                if self.carrier is None:continue
                b=w.q[BOWL]
                normal=rotation(*b[3:])[:,2]
                ends=points-(((points-b[:3])@normal-.004)[:,None])*normal
            else:
                points=points+[0,0,self.gap]
                ends=points+[0,0,.4]
            yield points,ends

class Heads:
    """Two tapered stainless needle tips per closed grip. One static topology."""
    def __init__(self,stage,path):
        from pxr import UsdGeom,Vt,UsdShade
        m=UsdGeom.Mesh.Define(stage,path+'/SpringTips')
        self.prim=m
        self.points=m.CreatePointsAttr()
        self.hide=m.CreateVisibilityAttr('invisible')
        self.active=False
        n=10
        theta=(np.arange(n)*2*np.pi/n)[None,:]
        profile=np.array([.00013,.00087,.00125,.00125,.0010,.0010,.00001])[:,None]
        self.xy=np.stack([profile*np.cos(theta),profile*np.sin(theta)],axis=2)
        self.fractions=np.array([0,.002,.004,.009,.011,.396,.4])
        strips=np.arange(n*7*56).reshape(56,7,n)
        a=strips[:,:-1].ravel();b=np.roll(strips[:,:-1],-1,axis=2).ravel()
        faces=np.vstack((np.stack((a,b,b+n),1),np.stack((a,b+n,a+n),1))).astype('i')
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,'i')))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        m.CreateSubdivisionSchemeAttr('none')
        m.CreateDoubleSidedAttr(True)
        self.points.Set(Vt.Vec3fArray.FromNumpy(np.zeros((56*70,3),'f')))
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(UsdShade.Material.Get(stage,path+'/Looks/steel'))
    def update(self,w):
        from pxr import Vt
        heads=list(w.grip.heads(w))
        if not heads:
            if self.active:self.hide.Set('invisible')
            self.active=False
            return
        start,end=map(np.vstack,zip(*heads))
        n=len(start);p=np.empty((56,7,10,3),'f')
        turn=rotation(*w.q[BOWL,3:]) if w.grip.under else np.eye(3)
        span=np.linalg.norm(end-start,axis=1)
        u=np.minimum(self.fractions[None,:],span[:,None])
        axis=(end-start)/np.maximum(span[:,None],1.e-8)
        p[:n]=start[:,None,None,:]+axis[:,None,None,:]*u[:,:,None,None]+(self.xy@turn[:,:2].T)[None]
        p[n:]=start[0]
        self.points.Set(Vt.Vec3fArray.FromNumpy(p.reshape(-1,3)))
        if not self.active:self.hide.Set('inherited')
        self.active=True
