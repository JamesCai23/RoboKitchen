"""Immersed volume and unilateral contact in the pot frame. All lengths in m."""
from math import pi
import numpy as np

# The same rolled base and flare as the visible inner enamel.
WALL=[(.131,.008),(.145,.009),(.151,.014),(.16,.078),(.16,.081),(.161,.082)]
RHO=1060.
def cavity(z):
    vol=0.
    for (r,a),(s,b) in zip(WALL,WALL[1:]):
        dz=min(z,b)-a
        if dz<=0:return vol,r
        u=r+(s-r)*dz/(b-a)
        vol+=pi*dz*(r*r+r*u+u*u)/3
        if z<=b:return vol,u
    return vol+pi*s*s*(z-b),s

def section(vertices,faces):
    # Signed projected area of each horizontal column of the closed muscle.
    tri=vertices[faces]
    da=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2]*.5
    return da,tri[:,:,2].mean(1)

class Bed:
    def __init__(self):
        self.meat={}
        self.contacts={}
        self.heights={}
        self.peaks={}
        self.level=.008
        self.displaced=np.zeros(8)
        self.lift=np.zeros(8)
        self.elastic=np.zeros(8)
        self.drag=np.zeros(8)
        self.touch_z=np.zeros(8)
        self.clearance=np.zeros(8)
        self.ids=['']*8
        self.meat_ml=np.zeros(16)
        self.film_ml=np.zeros(16)
        self.slurry_ml=self.residual=0.
        self.zgrid=np.arange(1001)*.00008
        self.signature=None
        self.columns=None

    def bind(self,w):
        from surfaces import muscle
        for j in np.flatnonzero(w.inpan):
            k='m'+str(j)
            off=w.anchors[k]
            pose=(*off,w.bodies[k].yaw)
            if j in self.meat and pose==self.meat[j][0]:continue
            v,f=muscle(None,w,j,rest=True)
            # Integrate the signed area below the waterline in 0.08 mm bins.
            da,z=section(v,f)
            index=np.rint(z/.00008).astype(int)
            def cumul(a):return np.cumsum(np.bincount(index,weights=a,minlength=len(self.zgrid)))
            area=-cumul(da)
            vol=self.zgrid*area+cumul(da*z)
            self.meat[j]=(pose,v+off,vol,area)
            self.peaks[j]=(self.meat[j][1][:,2].max()-pose[2],area.max())
            self.contacts.clear();self.heights.clear()
            self.columns=None
        self.signature=tuple(np.flatnonzero(w.inpan))

    def obstacle(self,w,i,xy,r):
        # Parting opens the upper crust about the equator. The wetted
        # lower hemisphere stays cradled by the same muscle samples.
        sig=(*xy,self.signature)
        cached=self.contacts.get(i)
        if cached is None or cached[0]!=sig:
            nearby=[]
            for j in self.signature:
                pose,v,_,_=self.meat[j]
                dx,dy=(v[:,:2]-xy).T
                dist=dx*dx+dy*dy
                use=dist<.029**2
                if use.any():
                    nearby.append((j,dist[use],v[use,2]-pose[2],pose[2]))
            cached=self.contacts[i]=(sig,nearby)
        # Fixed abscissae and tissue state across the twelve mechanical solves.
        key=(sig,r,w.heat.mass.tobytes(),w.heat.raw.tobytes())
        if i in self.heights and key==self.heights[i][0]:return self.heights[i][1]
        top=.008+r;name='enamel'
        for j,dist,height,z0 in cached[1]:
            rr=r*r-dist
            # Invalid columns cannot touch even at the equator.
            z=z0+np.max(height*w.heat.mass[j]/w.heat.raw[j]+np.where(rr>=0,np.sqrt(np.maximum(0,rr)),-1.))
            if z>top:top=z;name='m'+str(j)
        self.heights[i]=key,(top,name)
        return top,name

    def immersed(self,w,dt):
        # In a loaded pot the 16 muscle supports are fixed in pot space.
        # The 12 substeps still recompute depth, buoyancy and reaction at
        # current z and velocity. The contact ceiling changes at thermal sync.
        from kernel import api,addresses
        H=w.heat
        if self.columns is None:
            self.columns=np.ascontiguousarray([self.meat[j][2:] for j in range(16)],float)
            self.geometry=np.ascontiguousarray([(self.meat[j][0][2],*self.peaks[j]) for j in range(16)])
            self.wall=np.array(WALL)
            assert self.columns.shape==(16,2,1001) and self.geometry.shape==(16,3)
            self.state=np.zeros(35);self.loads=np.zeros((8,12))
            self.targets=[]
        q=self.loads
        if not dt:
            self.targets=[]
            for i in np.flatnonzero(w.placed):
                k='d'+str(i);d=w.bodies[k];off=w.anchors[k]
                contact,who=self.obstacle(w,i,off[:2],H.radius[i])
                self.targets.append((i,d,off,who))
                q[i,0]=H.radius[i];q[i,3]=contact
        for i,d,off,who in self.targets:
            q[i,1]=off[2];q[i,2]=d.v[2]
            q[i,4]=d.m+.001*(w.topping[i]-H.dry[i])
        self.state[0]=self.level
        correction=api().support(len(self.targets),dt,self.slurry_ml,*addresses(
            self.wall,self.columns,self.geometry,H.raw,H.mass,H.film,self.state,q))
        self.level,self.residual,self.slurry_ml=self.state[:3]
        self.film_ml[:]=self.state[3:19];self.meat_ml[:]=self.state[19:]
        H.bound[:]=q[:,5];self.displaced[:]=q[:,6];self.lift[:]=q[:,7]
        self.touch_z[:]=q[:,3];self.clearance[:]=q[:,8];self.elastic[:]=q[:,9];self.drag[:]=q[:,10]
        for i,d,off,who in self.targets:
            self.ids[i]=who if q[i,8]<=0 else ''
            d.support=('slurry' if q[i,5]>0 else '')+('+'+who if q[i,8]<=0 else '') or 'flight'
            d.normal=q[i,11]
            if dt:off[2]=q[i,1];d.v[2]=q[i,2]
        return correction

    def solve(self,w,dt=0.):
        from model import g,ON,OIL,THY,GRAM
        H=w.heat
        # Placement attaches one additional body at a time followed by
        # sync(dt=0). No anchor xy or material changes within a control.
        if dt and self.columns is not None:
            self.slurry_ml=max(0.,w.soup)*1000/RHO+w.used[OIL]/.91+w.used[ON]/1.025
            return self.immersed(w,dt)
        indices=tuple(np.flatnonzero(w.inpan))
        if indices!=self.signature or any(tuple(w.anchors['m'+str(j)])!=self.meat[j][0][:3] or
              self.meat[j][0][3]!=w.bodies['m'+str(j)].yaw for j in indices):
            self.bind(w)
        balls=np.flatnonzero(w.placed)
        # Tomato chunks, softened sliced onion and seasoning are dispersed
        # phases of the slurry. Account for their volumes exactly once.
        self.slurry_ml=max(0.,w.soup)*1000/RHO+w.used[OIL]/.91+w.used[ON]/1.025
        if len(indices)==16 and len(balls) and np.array_equal(balls,np.arange(len(balls))) and not w.herbs:
            return self.immersed(w,dt)
        # Exposed coating is retained slurry. Estimate its area from the
        # closed mesh's horizontal footprint and exposed cap height.
        if H.film.any():
            for j in indices:
                pose,v,_,area=self.meat[j]
                peak,footprint=self.peaks[j]
                exposed=pose[2]+peak*H.mass[j]/H.raw[j]-self.level
                self.film_ml[j]=H.film[j]*1e6*max(0.,min(1.,exposed/.012))*footprint
            self.slurry_ml-=self.film_ml.sum()
        if w.herbs:self.slurry_ml+=GRAM[THY]*.48
        self.meat_ml[~w.inpan]=0.
        for a in (self.displaced,self.lift,self.elastic,self.drag,self.touch_z,self.clearance,H.bound):
            a[~w.placed]=0.
        mass=H.mass/H.raw
        bottom=np.array([w.anchors['d'+str(i)][2]-H.radius[i] for i in balls])
        r=H.radius[balls]
        z=self.level
        for iteration in range(12):
            capacity,R=cavity(z)
            solid=0.;area=pi*R*R
            for j in indices:
                pose,_,vol,sec=self.meat[j]
                u=max(0.,min(999.,(z-pose[2])/(mass[j]*.00008)))
                n=int(u)
                dv=mass[j]*(vol[n]+(u-n)*(vol[n+1]-vol[n]))
                self.meat_ml[j]=dv*1e6
                area-=sec[n];solid+=dv
            depth=np.clip(z-bottom,0.,2*r)
            cap=pi*depth**2*(r-depth/3)
            residual=capacity-solid-cap.sum()-self.slurry_ml*1e-6
            if abs(residual)<1e-12 or iteration==11:break
            z=max(.008,z-residual/max(.01,area-np.sum(pi*depth*(2*r-depth))))
        self.level=z
        self.residual=residual*1e6
        H.bound[balls]=depth
        self.displaced[balls]=cap*1e6
        self.lift[balls]=cap*RHO*g
        correction=0.
        for i in balls:
            k='d'+str(i);d=w.bodies[k];off=w.anchors[k]
            contact,who=self.obstacle(w,i,off[:2],H.radius[i])
            gap=off[2]-contact
            self.clearance[i]=gap;self.touch_z[i]=contact
            # Kelvin-Voigt contact, with viscous drag only in the wet cap.
            self.ids[i]=who if gap<=0 else ''
            self.elastic[i]=max(0.,-510*gap-4.1*d.v[2]) if gap<=0 else 0.
            self.drag[i]=-min(1.,H.bound[i]/.008)*3.7*d.v[2]
            d.normal=self.elastic[i]+self.lift[i]+self.drag[i]
            d.support=('slurry' if H.bound[i]>0 else '')+('+'+who if gap<=0 else '') or 'flight'
            m=d.m+.001*(w.topping[i]-H.dry[i])
            correction+=d.normal-m*g
            if dt:
                d.v[2]+=dt*(d.normal/m-g)
                off[2]+=dt*d.v[2]
        return correction

    def report(self):
        return dict(coating_ml=self.film_ml.copy(),dispersed_ml=self.slurry_ml,meat_ml=self.meat_ml.copy(),cap_ml=self.displaced.copy(),
                    buoyancy_N=self.lift.copy(),solid_N=self.elastic.copy(),viscous_N=self.drag.copy(),
                    gap_m=self.clearance.copy(),support_id=self.ids.copy(),contact_center_m=self.touch_z.copy(),
                    volume_error_ml=self.residual)
