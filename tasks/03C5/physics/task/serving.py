"""Local shear, support and deposition of the actual baked parcels, SI units.
The spoon is an oval shallow server. Its leading lip, shell and load use the
same equation. Syrup follows its wedge, embedded oats follow their clusters.
"""
from model import G, V, pi, sin, cos, rot, xyz, pose, ease, motion, plates
import numpy as np

RX,RY=.053,.061
dt=1/240
def shell(x,y):
    return .003*(x/RX)**2+.008*(y/RY)**2

def bottom(pitch):
    # Depth of the lowest point relative to the bottom at the centre.
    x=np.clip(RX**2*np.tan(pitch)/.006,-RX,RX)
    return x*sin(pitch)-shell(x,0)*cos(pitch)

class Deposit:
    """Finite volume bed. Inelastic landing, rolling friction and repose.
    A parcel contributes its retained volume only after stopping. Remaining
    mobile parcels feel the plate and the accumulated pile under them.
    """
    def __init__(self):
        self.cell=.004
        a=np.arange(-24,25)*self.cell
        self.x,self.y=np.meshgrid(a,a)
        radius=np.hypot(self.x,self.y)
        self.z=np.interp(radius,[0,.066,.078,.09,.096],[.005,.007,.015,.030,.048])
        self.base=self.z.copy()
        self.gx,self.gy=self.gradient()
    def relax(self):
        # Interstitial filling spreads down supercritical slopes.
        h=self.z-self.base
        for _ in range(4):
            for axis in (0,1):
                dh=np.diff(h,axis=axis)
                flux=.39*np.sign(dh)*np.maximum(0,abs(dh)-.00265)
                h+=np.diff(flux,axis=axis,prepend=0.,append=0.)
        self.z=self.base+h
        self.gx,self.gy=self.gradient()
    def gradient(self):
        gy,gx=np.gradient(self.z,self.cell)
        return gx,gy
    def value(self,p,extra=None):
        n=len(self.z)//2
        u=np.clip(p[:,:2]/self.cell+n,0.,2*n-.0001)
        x,y=u.astype(int).T
        a,c=(u-np.floor(u)).T
        def sample(f):
            return (1-c)*((1-a)*f[y,x]+a*f[y,x+1])+c*((1-a)*f[y+1,x]+a*f[y+1,x+1])
        return sample(self.z if extra is None else self.z+extra),np.stack([sample(self.gx),sample(self.gy)],1)
    def add(self,p,kg,apple,ang):
        # The softened wedge spreads farther along its fibres than across.
        x,y=self.x-p[0],self.y-p[1]
        if apple:
            a=cos(ang)*x+sin(ang)*y;c=cos(ang)*y-sin(ang)*x
            r2=(a/.039)**2+(c/.021)**2
        else:
            r2=(x/.015)**2+(y/.015)**2
        w=np.maximum(0,1-r2)**.6
        self.z+=w*kg/((904 if apple else 527)*.004**2*max(.1,w.sum()))

class Service:
    def __init__(self,b):
        self.keys=['apple',*b.offsets]
        self.p=np.vstack([b.L[k].p for k in self.keys])
        self.v=np.vstack([b.L[k].v for k in self.keys])
        self.owner=np.concatenate([b.L[k].owner for k in self.keys])
        self.source=self.p.copy()
        self.hub=b.b['dish'].x[:3].copy()
        self.floor=self.hub[2]+.0064
        self.n=len(self.p)
        self.fruit=np.arange(self.n)<48
        self.r=np.r_[np.full(48,.0053),.0059*b.crag**.56]
        self.damage=np.zeros(self.n)
        self.threshold=np.r_[.00045+.003*(1-b.h.soft),.00015+.00032*b.h.gold*b.crag]
        self.travel=np.zeros((self.n,2))
        self.landed=np.zeros(self.n,bool)
        self.rolling=np.zeros(self.n)
        self.spun=np.zeros(self.n)
        self.axis=np.zeros(self.n)
        self.oat=b.L['oats'].p-self.p[48+b.oid]

        self.bed=[Deposit() for _ in plates]
        self.peak=np.zeros(4);self.peakN=np.zeros(4)
        self.peakEdge=np.zeros(4);self.roll=np.zeros(self.n)
        self.collapsed=np.zeros(self.n)
        self.actuated=0.;self.tool_shift=0.;self.tools=None;self.still=0;self.drift=0.;self.previous=None;self.moving=0;self.energy=0.;self.impact=0.
        self.contact=np.zeros(self.n,bool)
        self.embed=False
        self.slip=np.random.default_rng(104).uniform(.37,.63,self.n)
        self.angles=np.r_[b.spin,np.zeros(480)]
        self.remass(b)
    def remass(self,b):
        self.kg=.001*np.concatenate([b.mass(k) for k in self.keys])
        self.kg[:48]+=.001*b.h.sucrose
        np.add.at(self.kg,48+b.oid,.001*b.mass('oats'))
    def portion(self,i):
        m=self.owner=='plate'+str(i)
        return np.any(m[:48]) and np.any(m[48:]) and self.peak[i]>0 and self.peakEdge[i]>0
    def stable(self):
        return (self.still>=20 and not np.isin(self.owner,['spoon','drop','return','spill']).any()
                and not self.v.any() and self.moving==0)
    def record(self,b):
        ids=np.flatnonzero(self.owner=='spoon')
        return dict(spoon_g=self.kg[ids].sum()*1000,weight_N=G*self.kg[ids].sum(),
            peak_g=self.peak*1000,peak_load_N=self.peakN,peak_edge_N=self.peakEdge,
            cut_J=self.energy,plate_impulse_Ns=self.impact,carried_ids=ids,
            falling=np.flatnonzero(self.owner=='drop'),released_plate_g=[
            self.kg[self.owner=='plate'+str(i)].sum()*1000 for i in range(4)],
            residue_g=self.kg[self.owner=='dish'].sum()*1000,
            rolled_mm=self.roll.max()*1000,settled_rim_mm=self.collapsed.max()*1000,
            moving=self.moving,quiet_ticks=self.still,displacement_m=self.drift,
            food_vmax_m_s=max(motion(l.v).max() for l in b.L.values()),
            max_external_load=self.actuated,max_tool_step=self.tool_shift,
            viscous_loss_J=[f.dissipation for f in b.films or ()],
            cream_face_transfer_ml=[1e6*x.transfer for x in b.films or ()],
            cream_level_change_m=[x.change for x in b.films or ()],
            cream_vmax_m_s=[x.speed for x in b.films or ()],
            cream_flight=np.flatnonzero(b.L['cream'].free),
            cream_ml=[] if b.films is None else [f.vol.sum()*1.e6 for f in b.films],
            cream_flux_active=[] if b.films is None else [f.active for f in b.films])
    def path(self,b,t,i):
        ang=pi/4+i*pi/2
        if ang>pi:ang-=2*pi
        r=rot(ang)[:,0];up=xyz(z=.185);home=b.b['spoon'].home
        def cut(f,clear=0):
            angle=1.04*(1-f)
            c=self.hub+(-.031+.082*f)*r
            c[2]=self.floor+.0003+bottom(angle)+clear
            return pose(c,ang,angle)
        def tip(f):
            # Translate back as the heap leaves the lip, like drawing a
            # server back across the receiving bowl.
            a=1.06*f
            c=plates[i]-(.003+.058*f)*r
            c[2]=.124+.009*f
            return pose(c,ang,a)
        above=cut(1);above[2]=.186
        if 1.38<=t<=2.32:return cut(ease((t-1.38)/.94))
        if 4.03<=t<=4.76:return tip(ease((t-4.03)/.73))
        knots=[(0,home),(.31,home+pose(up)),(.96,cut(0,.116)),(1.38,cut(0)),(2.32,cut(1)),
            (2.45,cut(1)),(2.94,above),(3.86,pose(plates[i]+up-.003*r,ang)),
            (4.03,tip(0)),(4.76,tip(1)),(5.02,tip(1)),(5.35,tip(1)+pose(xyz(z=.102))),
            (5.92,home+pose(up)),(6.2,home)]
        for (l,a),(h,c) in zip(knots,knots[1:]):
            if t<=h+1e-8:return a+ease((t-l)/(h-l))*(c-a)
        return home
    def edge(self,b,i,x,v):
        # Work on independent parcels within one process-zone width of the
        # moving front. No recipe sector or portion number selects food.
        dish=np.flatnonzero(self.owner=='dish')
        if not len(dish):return 0.
        R=rot(x[3]);q=(self.p[dish]-x[:3])@R
        y=q[:,1];nose=RX*np.sqrt(np.maximum(0,1-(y/RY)**2))
        z=shell(nose,y)
        s,c=sin(x[4]),cos(x[4])
        front=nose*c+z*s
        height=x[2]+z*c-nose*s
        gap=front-q[:,0]
        reach=self.p[dish,2]+self.r[dish]-height
        near=(np.abs(y)<RY)&(gap>-.006)&(gap<.010)&(reach>0)
        axial=(v[:3]@R[:,0])+(z*c-nose*s)*v[4]
        down=front*v[4]-v[2]
        ds=dt*np.hypot(np.maximum(0,axial),np.maximum(0,down))
        local=np.minimum(.42,38*np.maximum(0,reach))*near
        local*=np.where(self.damage[dish]<self.threshold[dish],1.,.28)
        local*=min(1,6.2/(local.sum()+1e-12))
        work=ds*local
        self.damage[dish]+=work
        self.energy+=work.sum()
        b.frac[i]+=work.sum()
        b.crack+=work[~self.fruit[dish]].sum()
        if local.sum():
            b.touch('spoon shear',local.sum(),work.sum())
            self.peakEdge[i]=max(self.peakEdge[i],local.sum())
        # Only sheared columns above an inserted blade may take normal load.
        # Selection occurs progressively as the lip passes underneath.
        under=(np.abs(y)<RY)&(gap>=0)&(q[:,0]>-nose*c+z*s)&(height<self.p[dish,2]+.0015)
        under&=(height<self.floor+.013)&(v[2]<.003)&(axial>0)
        take=dish[under&(self.damage[dish]>=self.threshold[dish])]
        if len(take):
            self.embed=True
            self.owner[take]='spoon'
            self.contact[take]=True
            b.under[i]+=self.kg[take].sum()
        return min(5.,float(local.sum()))
    def support(self,b,i,x,old,acc):
        idx=np.flatnonzero(self.owner=='spoon')
        if not len(idx):return
        p=self.p[idx]
        R=rot(x[3]);A=rot(*x[3:])
        # While embedded, bed friction holds back horizontal motion as the
        # steel slides beneath a local column. After separation from the bed,
        # resolve Coulomb slip in the moving spoon frame.
        if x[2]-bottom(x[4])>self.floor+.005 and x[2]>old[2] and x[4]<.05:
            self.embed=False
        if self.embed:
            q=(p-x[:3])@R
            u=q[:,0]/max(.4,cos(x[4]))
            y=q[:,1]
            rho=(u/RX)**2+(y/RY)**2
            off=idx[(rho>1.002)&(q[:,0]<0)]
            if len(off):
                self.owner[off]='return';self.contact[off]=False
                self.damage[off]=0.
                self.v[off]=0.
            z=x[2]-u*sin(x[4])+shell(u,y)*cos(x[4])+.001
            depth=self.source[idx,2]-self.floor
            support=np.where((rho<=1.002),z+depth,self.source[idx,2])
            self.v[idx,2]-=dt*G
            self.p[idx,2]=np.maximum(self.source[idx,2],p[:,2]+dt*self.v[idx,2])
            self.p[idx,2]+=np.clip(support-self.p[idx,2],0,.23*dt)
            self.v[idx,2]=np.clip((self.p[idx,2]-p[:,2])/dt,0,.23)
            self.v[off]=0.
            return
        q=(p-old[:3])@rot(*old[3:])
        normal=np.maximum(0,(xyz(z=G)+acc)@A[:,2])
        grav=(-xyz(z=G)-acc)@A
        vel=self.travel[idx]
        slope=q[:,:2]*V([.006/RX**2,.016/RY**2])
        vel+=(grav[:2]-slope*normal)*dt
        vel*=np.maximum(0,1-self.slip[idx,None]*normal*dt/(motion(vel)[:,None]+1.e-12))
        vel/=1+dt*np.where(self.fruit[idx,None],19.,15.)
        self.travel[idx]=vel
        q[:,:2]+=vel*dt
        q[:,2]=shell(q[:,0],q[:,1])+.001+np.maximum(self.r[idx],self.source[idx,2]-self.floor)
        self.p[idx]=x[:3]+q@A.T
        self.v[idx]=(self.p[idx]-p)/dt
        self.spun[idx]=x[4];self.axis[idx]=x[3]
        # The shell ends at its physical rim. Retain tangential and angular
        # velocity in the ballistic state. No plate-dependent release.
        leaves=np.sum((q[:,:2]/[RX,RY])**2,1)>1.
        out=idx[leaves]
        if len(out):
            self.owner[out]='drop'
            # Back-spill through the open dish lands on the apple bed.
            inside=motion(self.p[out,:2]-self.hub[:2])<.108
            self.owner[out[inside]]='return'
            self.contact[out]=False
            b.released[i]=True
        self.peakN[i]=max(self.peakN[i],normal*self.kg[idx].sum())
        b.touch('spoon load',normal*self.kg[idx].sum())
        b.high[i]=max(b.high[i],x[2]-self.hub[2])
    def collapse(self,b):
        # Unsupported fragments near the fresh cavity fall to the highest
        # remaining slice under gravity. A cavity supplies no lateral force.
        rem=np.flatnonzero(self.owner[48:]=='dish')+48
        if not len(rem):return
        gone=self.owner[:48]!='dish'
        if not gone.any():return
        src=self.source[rem]
        dp=src[:,None,:2]-self.source[None,:48,:2]
        d2=np.sum(dp**2,2)
        exposed=np.min(d2[:,gone],axis=1)<.026**2
        if not exposed.any():return
        idx=rem[exposed]
        height=self.source[:48,2]+.005
        cover=(d2[exposed,:]<.023**2)&(~gone[None,:])
        top=np.max(np.where(cover,height,self.floor),1)+self.r[idx]
        floor=np.minimum(self.source[idx,2],top)
        self.v[idx,2]=np.maximum(-.62,self.v[idx,2]-G*.05)
        dz=np.clip(-self.v[idx,2]*.05,0,np.maximum(0,self.p[idx,2]-floor))
        self.p[idx,2]-=dz
        self.collapsed[idx]+=dz
        self.v[idx[self.p[idx,2]<=floor+1e-6]]=0.
    def flight(self,b,j):
        back=np.flatnonzero(self.owner=='return')
        if len(back):
            self.v[back,2]-=dt*G;self.p[back]+=dt*self.v[back]
            hit=back[self.p[back,2]<=self.source[back,2]]
            self.p[hit,2]=self.source[hit,2];self.v[hit]=0.;self.owner[hit]='dish'
            self.damage[hit]=0.
        idx=np.flatnonzero(self.owner=='drop')
        if not len(idx):return
        self.v[idx,2]-=G*dt
        self.p[idx]+=self.v[idx]*dt
        self.spun[idx]*=.974
        delta=self.p[idx,None,:2]-plates[None,:,:2]
        dist=motion(delta);nearest=dist.argmin(1)
        for i in np.unique(nearest):
            ids=idx[nearest==i]
            rel=self.p[ids]-plates[i];rad=motion(rel[:,:2])
            # Outside any plate, do not count a landing. Preserve the loss.
            miss=rad>.094
            if miss.any():
                lost=ids[miss&(rel[:,2]<self.r[ids])]
                self.owner[lost]='spill';self.p[lost,2]=self.r[lost];self.v[lost]=0.
                ids=ids[~miss];rel=rel[~miss]
            if not len(ids):continue
            bed=self.bed[i]
            z,slope=bed.value(rel)
            touch=(rel[:,2]-self.r[ids]<=z)
            if not touch.any():continue
            m=ids[touch];z=z[touch];sl=slope[touch]
            hit=m[~self.landed[m]]
            if len(hit):
                speed=np.maximum(0,-self.v[hit,2])
                impulse=self.kg[hit]@speed
                work=.5*self.kg[hit]@(speed**2)
                if impulse>0:
                    self.impact+=impulse
                    b.impacts.append([dt*j,impulse,work,self.p[hit,0].mean(),'plate'])
                    b.touch('plate',impulse/dt,work)
                self.landed[hit]=True
                self.v[hit,:2]*=.56
            # Dynamic friction dissipates the impact. The rim also reacts
            # against material that is still rolling downhill.
            self.p[m,2]=z+self.r[m];self.v[m,2]=0.
            vel=self.v[m,:2];self.rolling[m]+=dt
            g=G*sl/(1+(sl*sl).sum(1,keepdims=True))
            vel-=dt*g
            vel/=1+dt*np.where(self.fruit[m,None],15.,9.)
            mu=np.where(self.fruit[m],.31,.18)+self.rolling[m]*1.25
            vel*=np.maximum(0,1-dt*G*mu[:,None]/(motion(vel)[:,None]+1e-10))
            self.roll[m]+=motion(vel)*dt
            self.v[m,:2]=vel
            self.spun[m]*=.86
            stopped=m[motion(vel)<.004]
            for k in stopped:
                bed.add(self.p[k]-plates[i],self.kg[k],self.fruit[k],self.angles[k])
            if len(stopped):
                bed.relax()
                self.owner[stopped]='plate'+str(i);self.v[stopped]=0.
                self.spun[stopped]=0.
    def sync(self,b):
        k=0
        for key in self.keys:
            lot=b.L[key];end=k+len(lot.m)
            lot.p[:]=self.p[k:end];lot.v[:]=self.v[k:end]
            lot.owner[:]=self.owner[k:end];lot.free[:]=lot.owner=='drop'
            k=end
        b.syrup.sync(b)
        for name,parent,off in [('oats',48+b.oid,self.oat)]:
            lot=b.L[name]
            lot.p[:]=self.p[parent]+off
            lot.v[:]=self.v[parent];lot.owner[:]=self.owner[parent]
            lot.free[:]=lot.owner=='drop'
        b.pitch[:]=self.spun[:48]
        b.served[:]=np.char.startswith(self.owner[:48],'plate')
    def measure_rest(self,b):
        # Check the full material coordinates independently of velocity.
        # Quiet dwell requires unpowered tools, zero slip and no film flux.
        p=np.vstack([l.p for l in b.L.values()])
        self.drift=0. if self.previous is None else motion(p-self.previous).max()
        self.previous=p
        self.moving=sum(int(np.any(l.v!=0,axis=1).sum()) for l in b.L.values())
        tools=np.stack([x.x for x in b.b.values()])
        self.tool_shift=0. if self.tools is None else abs(tools-self.tools).max()
        self.tools=tools
        self.actuated=max(abs(x.f).max() for x in b.b.values())
        quiet=(b.a=='release' and self.tool_shift==0 and self.moving==0 and not b.driven and self.drift==0 and
               not any(x.v.any() or x.f.any() for x in b.b.values()) and
               not any(l.free.any() for l in b.L.values()) and
               not np.isin(self.owner,['spoon','drop','return','spill']).any() and
               not any(f.active or f.transfer or f.change for f in b.films or ()) and
               not any(b.latch.get(key,0) for key in ('door_drive_limit_Nm','lift_limit_N','dial_limit_Nm')))
        self.still=self.still+1 if quiet else 0
    def advance(self,b,u,i):
        s=b.b['spoon'];b.driven.add('spoon')
        self.remass(b)
        for j in range(12):
            cmd=self.path(b,u*6.2-(11-j)*dt,i)
            old=s.x.copy();v=s.v[:3].copy()
            near=motion(old[:2]-self.hub[:2])<.101
            f=0.;floor=0.
            if near:
                floor=self.floor+bottom(old[4])
                if old[2]-floor<.075:f=self.edge(b,i,old,s.v)
            load=self.kg[self.owner=='spoon'].sum()
            self.peak[i]=max(self.peak[i],load)
            # The same measured mass enters gravity compensation, inertia
            # and the actuator's force ceiling. Shear resists the blade.
            s.m=.20+load;s.I=.20*.067**2+load*.041**2
            s.step(cmd,floor,load=f*max(0.,sin(old[4])))
            if f and motion(s.v[:2])>1e-7:
                s.v[:2]*=max(0.,1-dt*f*.25/(s.m*motion(s.v[:2])))
            self.support(b,i,s.x,old,(s.v[:3]-v)/dt)
            self.flight(b,j)
        self.collapse(b)
        self.sync(b)
    def rest(self,b):
        self.remass(b)
        for j in range(12):self.flight(b,j)
        self.collapse(b)
        self.sync(b)
