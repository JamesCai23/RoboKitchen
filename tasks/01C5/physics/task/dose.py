"""Flared measures and draining sieve. Positions in dining-local metres.
The hand controls travel of the pouring lip and pitch about the lip. Relative
granular motion is solved in the bore, then in the fixed receiver frame.
"""
import math
import numpy as np
from scipy.spatial import cKDTree

# centres, bore radii at floor and lip, depth, gauge, tare kg, sliding drag
specs=[
    ((-.415,.364,.037), .096,.108,.044,.006,.173,3.6),
    ((-.493,-.078,.005),.029,.034,.028,.002,.057,6.),
    ((-.430,-.084,.004),.014,.019,.017,.002,.026,7.),
    ((-.379,-.078,.004),.014,.019,.017,.002,.026,7.),
    ((-.331,-.082,.004),.013,.017,.016,.002,.022,10.),
    ((-.271,-.078,.005),.024,.031,.026,.002,.053,6.),
    ((-.221,-.084,.004),.008,.012,.012,.002,.014,6.)]

def seed_pos(k,n,rng):
    # Material quadrature of the bulk fill. Layer populations and equivalent
    # parcel volumes differ for the loose leaves, powders and wet paste.
    origin,bore,*_=specs[k+1]
    rings=[(13,11,8),(8,4),(8,4),(8,4),(14,11,7),(8,4)][k]
    r=[.00475,.00396,.00396,.00313,.00515,.00175][k]
    pts=[]
    for j,count in enumerate(rings):
        a=np.arange(count)*2.39996+j*1.04
        d=(bore-r)*np.sqrt((np.arange(count)+.33)/count)
        pts.extend(np.c_[d*np.cos(a),d*np.sin(a),r+j*1.76*r+np.zeros(count)])
    return np.array(pts)+origin+rng.uniform(-.00021,.00021,(n,3)),r

def axes(sign,angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[1.,0.,0.],[0.,c,-sign*s],[0.,sign*s,c]])

def relieve(p,r,wt,steps):
    # Mass-weighted unilateral grain contacts. Internal corrections sum to zero.
    if len(p)<2:return
    for _ in range(steps):
        pairs=cKDTree(p).query_pairs(2*r,output_type='ndarray')
        if not len(pairs):return
        i,j=pairs.T
        d=p[i]-p[j]
        n=np.maximum(1.e-8,np.linalg.norm(d,axis=1))
        impulse=d*((2*r-n)*.66/(n*(wt[i]+wt[j])))[:,None]
        p+=np.stack([np.bincount(i,t*wt[j],len(p))-np.bincount(j,t*wt[i],len(p))
                     for t in impulse.T],axis=1)

class Measure:
    def __init__(self,j,m,ii,start):
        self.j=j
        home,self.b,self.R,self.H,self.gauge,self.tare,self.drag=specs[j]
        self.home=np.array(home)
        self.sign=1 if j else -1
        self.r=.00534 if not j else m.dose_r[j-1]
        self.offset=np.array([0.,self.sign*self.R,self.H])
        self.rest=self.home+self.offset
        self.p=self.rest.copy()
        self.v=np.zeros(3)
        self.a=self.w=0.
        self.ii=ii
        self.mass=m.m[ii].copy()
        self.start=start
        self.name=str(m.lot[ii[0]])
        self.loc=m.P[ii]-self.home
        self.vel=np.zeros_like(self.loc)
        self.inside=np.ones(len(ii),bool)
        self.air=np.zeros_like(self.inside)
        self.landed=np.zeros_like(self.inside)
        self.first=self.last=None
        self.support=self.tare*9.81+self.mass.sum()*.00981
        self.reaction=self.rate=self.moment=self.rub=0.
        self.impact=np.zeros(3)
        self.exits=[]
        self.seated=True
        self.flight_min=1.
        self.exit_gap=0.
        self.done=False
        self.totals=None

    @property
    def Q(self):
        return axes(self.sign,self.a)

    def xyz(self,local):
        return (local-self.offset)@self.Q+self.p

    def lift(self,m,t,h):
        from .mill import path,grip,mill
        u=t-self.start
        if self.j:
            high=.218
            a,b,c,d,e,f=.27,.53,.82,1.08,1.32,1.59
            side=[0.,-.025,.023,-.017,.019,-.022,.023][self.j]
        else:
            high=.223
            a,b,c,d,e,f=.38,.66,1.25,1.47,1.83,2.16
            side=0.
        end=f+.29
        # Only the fixture waypoints are fixed. Servo pose, inertia,
        # torque and the actual crossing are solved on every substep.
        if not hasattr(self,'waypoints'):
            top=np.array([*self.rest[:2],high])
            outlet=np.array([*(mill[:2]+[side,-self.sign*(.037 if self.j else .025)]),high])
            rise=np.array([0,0,.105 if self.j else 0.])
            self.waypoints=((0,self.rest),(a,top),(b,outlet),(d+.035,outlet),
                            (e,outlet+rise),(f,top+rise),(end,self.rest))
        goal=path(u,*self.waypoints)
        pitch=float(path(u,(b,0.),(c,1.51),(d,2.10 if self.j else 1.93),(e,0.)))
        if u>end+.10:pitch=0.
        # Generalised inertia about the lip, with hand backing the static
        # gravity moment. The carried weight drops with each rim crossing.
        held=self.mass[self.inside].sum()*.001
        mass=self.tare+held
        inertia=mass*(1.32*self.R**2+.6*self.H**2)
        torque=float(np.clip(inertia*(65**2*(pitch-self.a)-116*self.w),-.96,.96))
        self.w+=h*torque/inertia
        self.a+=h*self.w
        self.moment=torque
        force=grip(self.p,self.v,goal,mass,h,48.,57.)
        self.support=0.
        self.seated=False
        # Rest constraint on the foot, including a free, unpowered final settle.
        if u>end+.095:
            self.v-=force*h/mass
            self.p-=force*h*h/mass
            force[:]=0.
        gap=self.p[2]-self.rest[2]
        if gap<=0. and abs(self.a)<1.e-4:
            self.p[2]=self.rest[2]
            impulse=mass*max(0.,-self.v[2])
            self.support=impulse/h
            if impulse>mass*(9.81*h+.01):m.impact+=impulse
            self.v[:]=0.
            self.seated=True
            if u>end+.095 and not self.inside.any() and not self.air.any():
                self.done=True
                self.support=mass*9.81
        self.reaction=held*9.81
        m.force('cup_'+self.name,self.p,force,self.v,h)
        m.force('pitch_Nm_'+self.name,self.p,np.array([-self.sign*torque,0,0]),np.array([-self.sign*self.w,0,0]),h)

    def slide(self,m,t,h):
        if not self.inside.any():return
        k=np.flatnonzero(self.inside)
        i=self.ii[k]
        q=self.loc[k].copy()
        old=q.copy()
        sign=self.sign
        cs,sn=math.cos(self.a),math.sin(self.a)
        r=self.r
        # Deflect down the flared bore. Static friction holds the bed
        # during the upright carry, with velocity-dependent granular drag.
        if self.a>.12 or np.any(self.vel[k]):
            v=self.vel[k]+h*9.81*np.array([0.,sign*sn,-cs])
            q+=h*v/(1+h*self.drag)
            relieve(q,r,self.mass[k],2)
            slope=(self.R-self.b)/self.H
            q[:,2]=np.maximum(r,q[:,2])
            rad=np.maximum(1.e-9,np.linalg.norm(q[:,:2],axis=1))
            delta=np.maximum(0.,rad-self.b-slope*q[:,2]+r*math.hypot(1,slope))/(1+slope**2)
            q[:,:2]*=(1-delta/rad)[:,None]
            q[:,2]+=slope*delta
            v=(q-old)/h
            speed=np.linalg.norm(v,axis=1)
            friction=h*9.81*.27*np.where(delta>0.,sn,max(0.,cs))
            v*=np.maximum(0.,1-friction/np.maximum(1.e-8,speed))[:,None]
            self.rub+=float(np.dot(self.mass[k],speed*friction))*.001
            self.vel[k]=v
            self.loc[k]=q
        m.P[i]=self.xyz(q)
        # Angular velocity is strictly along the lip's X axis.
        v=self.v+self.vel[k]@self.Q
        v[:,1]+=sign*self.w*(m.P[i,2]-self.p[2])
        v[:,2]-=sign*self.w*(m.P[i,1]-self.p[1])
        m.V[i]=v
        ix=(q[:,2]>=self.H)&(self.a>.12)
        if not ix.any():return
        # Interpolate actual material/rim plane crossing within the substep.
        l=k[ix]
        cross=old[ix]+(q[ix]-old[ix])*((self.H-old[ix,2])/(q[ix,2]-old[ix,2]))[:,None]
        gap=self.R-np.linalg.norm(cross[:,:2],axis=1)
        self.exit_gap=max(self.exit_gap,float(gap.max()))
        self.exits.append(dict(t=t,angle=self.a,n=len(l),g=self.mass[l].sum(),plane_m=self.xyz(cross).mean(0),
                               radial_gap_m=[gap.min(),gap.max()],momentum_Ns=(m.V[i[ix]]*self.mass[l,None]*.001).sum(0)))
        if self.first is None:self.first=t
        self.last=t
        self.inside[l]=False
        self.air[l]=True
        self.rate+=float(self.mass[l].sum()/.05)

    def fall(self,m,h):
        from .mill import mill
        if not self.air.any():return
        k=np.flatnonzero(self.air)
        i=self.ii[k]
        v=m.V[i]
        v[:,2]-=9.81*h
        p=m.P[i]+h*v
        d=p-mill
        r=np.maximum(1.e-9,np.linalg.norm(d[:,:2],axis=1))
        lo=.016+self.r
        hi=.100-self.r
        near=d[:,2]<=.108+self.r
        new=near&((d[:,2]-h*v[:,2])>.108+self.r)
        if new.any():self.flight_min=min(self.flight_min,float((hi-r[new]).min()))
        normal=d[:,:2]/r[:,None]
        # Physical spindle and straight inner wall of the processor.
        hit=near&(r<lo)
        wall=near&(r>hi)&(r<.106)
        for mask,radius in ((hit,lo),(wall,hi)):
            if mask.any():
                p[mask,:2]=mill[:2]+radius*normal[mask]
                v[mask,:2]-=1.14*normal[mask]*(normal[mask]*v[mask,:2]).sum(1,keepdims=True)
        bed=(d[:,2]<=m.height[i])&(r<.106)
        if bed.any():
            p[bed,2]=mill[2]+m.height[i[bed]]
            impulse=(v[bed]*self.mass[k[bed],None]*.001).sum(0)
            self.impact+=impulse
            m.impact+=float(np.linalg.norm(impulse))
            self.landed[k[bed]]=True
            self.air[k[bed]]=False
            v[bed]=0.
        m.V[i]=v
        m.P[i]=p

    def advance(self,m,t,h):
        if t<self.start or self.done:return
        self.totals=None
        if not self.j and self.first is None:self.mass[:]=m.m[self.ii]*(1+m.liquid/394.)
        self.lift(m,t,h)
        self.fall(m,h)
        self.slide(m,t,h)

    def state(self):
        # Material membership and mass only change inside advance().
        # Keep all instantaneous force, rate and pose fields live.
        if self.totals is None:
            self.totals=tuple(self.mass[x].sum() for x in (self.inside,self.air,self.landed))
        held,air,landed=self.totals
        return dict(name=self.name,lip_m=self.p,angle_rad=self.a,rate_rad_s=self.w,
            held_g=held,air_g=air,in_mill_g=landed,
            out_gps=self.rate,rub_J=self.rub,seat_N=self.support,load_N=self.reaction,torque_Nm=self.moment,
            impulse_on_bed_Ns=self.impact,first_s=self.first,last_s=self.last,received_margin_m=self.flight_min,
            exit_inset_max_m=self.exit_gap,seated=self.seated)
