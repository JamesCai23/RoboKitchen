"""Food coordinates shared by the substep material solver and native surfaces."""
from math import sin, cos, pi, sqrt, exp
import numpy as np
from .citrus import transform

def rotate(q, xyz):
    c,s=cos(q[3]),sin(q[3])
    return np.array([c*xyz[0]+s*xyz[2],xyz[1],c*xyz[2]-s*xyz[0]])

def surface_speed(q,u,x):
    r=x-q[:3]
    return u[:3]+u[3]*np.array([r[2],0.,-r[0]])

class Shell:
    """One fracture contour per egg, two complementary pieces. Units m and g."""
    def __init__(self,i,r,grams):
        self.i=i
        self.food=grams
        self.t=np.arange(168)*(2*pi/168)
        a=self.t
        rng=np.random.default_rng(3320+i)
        edge=.00057*np.cos(7*a+i)+.00044*np.sin(19*a)+rng.uniform(-.00056,.00056,len(a))
        w=r*(1+.014*np.sin(3*a+i)+.009*np.sin(7*a)+.012)
        self.edge=np.stack([edge,w*np.cos(a),w*np.sin(a)],-1)
        self.inner=self.edge*[1.,.972,.972]
        self.used=np.zeros(2)
        # An intact yolk drains from a single half toward its own landing side.
        # A third of that half's payload is albumen. The opposite half drains clear.
        self.side=i-2
        self.yolk=.334*grams
    def lip(self,q):
        z=self.inner[:,2]*cos(q[3])-self.inner[:,0]*sin(q[3])
        j=int(np.argmin(z))
        return j,transform(q,self.inner[j])
    def yolk_left(self):
        return min(self.yolk,max(0.,self.food*.5-self.used[self.side]-self.food*.075))
    def drain(self,f,p,v,h,halves,lot):
        (a,_),(b,_)=halves
        if f.damage[self.i]<=.93:return
        gap=p[b][0]-p[a][0]
        for j,(k,d) in enumerate(halves):
            q=p[k];left=self.food/2-self.used[j]
            opening=min(1.,max(0.,(gap-.009)/.017))
            downhill=max(0.,-d*sin(q[3]))
            if left<1.e-9 or not opening or downhill<.13:continue
            idx,x=self.lip(q)
            # Flux through the opening under the remaining head. A viscous
            # wetting strand follows the low point of the actual inner rim.
            head=(2*left/self.food)**(1/3)
            speed=sqrt(2*9.81*.015*head*downhill)
            rate=(95 if j==self.side else 100)*speed*opening
            dm=min(left,h*rate)
            if dm<1.e-10:continue
            before=self.yolk_left()
            self.used[j]+=dm;f.extracted[self.i]+=dm
            dy=before-self.yolk_left()
            n=6+2*(self.i-2)
            payload=lot(n,dm-dy)+lot(n+1,dy)
            rel=np.array([-.29*d*speed,0.,-.955*speed])
            vel=surface_speed(q,v[k],x)+rel
            row=f.send('shell'+k,x,payload,21.,-vel[2])
            row.extend([vel[:2],idx])
            f.red[k]-=.001*dm/h*rel
            f.discharge.append(dict(half=k,edge=idx,origin_m=x,velocity_m_s=vel,
                emitted_g=dm,yolk_g=dy,remaining_g=left-dm,recoil_N=-.001*dm/h*rel))

class Pat:
    """A persistent knife-cut portion sliding on the cup base and flared wall."""
    def __init__(self,j,g):
        self.j=j; self.g=g; self.phase='Butter'; self.temp=12.
        # Calibrated closed superellipsoid. Small truncation for curved corners.
        dx=(.023,.024,.022,.0245)[j];dy=(.022,.0225,.023,.023)[j]
        self.rad=np.array([dx,dy,g*1.e-6/(.92*.94*dx*dy)])*.5
        self.local=np.array([-.013 if j<2 else .013,(-1 if j%2==0 else 1)*(.0136+.00035*j),self.rad[2]])
        self.vel=np.zeros(3);self.pitch=0.;self.row=None
        self.solid=g;self.sent=0.;self.release=None;self.impact=None
    def pose(self,p):
        if self.phase=='Butter':
            return transform(p['Butter'],self.local),p['Butter'][3]
        if self.phase=='air':return self.row[1],self.pitch
        return transform(p[self.phase],self.local),p[self.phase][3]+self.pitch
    def advance(self,f,p,v,h,lot):
        if self.phase!='Butter':return
        q=p['Butter'];a=-q[3]
        if a<.04 and not np.any(self.vel):return
        x,y,z=self.local;rx,ry,rz=self.rad
        # Bound the lowest two corners by the actual conical inner wall.
        slope=.009/.044
        def edge(z):
            return rx-sqrt((.043+slope*min(.044,max(0.,z-rz)))**2-(abs(y)+ry)**2)
        low=edge(z); limit=low
        if self.j>=2:
            lead=f.pats[self.j-2]
            if lead.phase=='Butter' and lead.local[2]-lead.rad[2]<z+rz:
                limit=max(low,lead.local[0]+lead.rad[0]+rx+.00025)
        self.vel[0]=max(-.22,min(0.,self.vel[0]-9.81*h*(sin(a)-.48*cos(a))))
        x=max(limit,x+self.vel[0]*h)
        if x>low+.00001:
            self.local[0]=x
            return
        # Gravity resolved along the wall, sliding friction and viscous drag.
        mu=(.035,.065,.103,.127)[self.j]
        drive=9.81*((slope-mu)*sin(a)-cos(a))
        self.vel[2]=max(0.,(self.vel[2]+drive*h)/(1+h*(8.+self.j)))
        z+=self.vel[2]*h
        self.local[:]=[edge(z),y,z]
        self.vel[0]=(self.local[0]-low)/h
        if z-rz<.044:return
        xw=transform(q,self.local);rel=rotate(q,self.vel)
        vel=surface_speed(q,v['Butter'],xw)+rel
        # A 15 mg contact film per pat stays on the dish as in the original dose.
        self.sent=self.solid=self.g-.015
        dose=f.take('Butter',self.sent)
        self.pitch=q[3]
        self.row=f.send('Butter',xw,dose,self.temp,-vel[2])
        self.row.extend([vel[:2],self.j])
        self.phase='air'
        f.red['Butter']-=.001*self.sent/h*rel
        self.release=dict(time_s=f.t,center_m=xw,velocity_m_s=vel,
            clearance_m=z-rz-.044,local_m=self.local.copy(),grams=self.sent)
    def half_extent(self):
        return np.abs(rotate([0,0,0,self.pitch],[self.rad[0],0.,0.]))+np.abs(
            rotate([0,0,0,self.pitch],[0.,self.rad[1],self.rad[2]]))
    def land(self,f,p,into,vel):
        self.impact=dict(time_s=f.t,center_m=self.row[1].copy(),velocity_m_s=vel,receiver=into)
        self.phase=into
        self.local=self.row[1]-p.get(into,np.zeros(4))[:3]
        self.vel=vel*.38;self.vel[2]=0.
        self.row=None
    def observation(self,p):
        x,a=self.pose(p)
        return dict(id='pat'+str(self.j),phase=self.phase,center_m=x,pitch=a,
            portion_g=self.g,solid_g=self.solid,temp_C=self.temp,release=self.release,impact=self.impact)

def settle(f,p,h):
    pats=[b for b in f.pats if b.phase=='Bowl' and b.solid>0.]
    if not pats:return
    # Allocate the existing heat solver's remaining solid by exposed area.
    lost=max(0.,sum(b.solid for b in pats)-f.solid)
    area=sum(b.solid**(2/3) for b in pats)
    for b in pats:
        b.solid=max(0.,b.solid-lost*b.solid**(2/3)/area)
        b.temp+=(min(32.,f.T['Bowl'])-b.temp)*(1-exp(-h*.29))
        b.vel[:2]*=exp(-h*10)
        b.local[:2]+=h*b.vel[:2]
    # No two portions can occupy the same volume in the shallow pan.
    for _ in range(3):
        for i,b in enumerate(pats):
            extent=b.half_extent()*(b.solid/b.g)**(1/3)
            for other in pats[:i]:
                d=b.local[:2]-other.local[:2]
                overlap=extent[:2]+other.half_extent()[:2]*(other.solid/other.g)**(1/3)-abs(d)
                if min(overlap)>0:
                    j=int(np.argmin(overlap));shift=(1 if d[j]>=0 else -1)*overlap[j]*.5
                    b.local[j]+=shift;other.local[j]-=shift
                    b.vel[j]=other.vel[j]=.5*(b.vel[j]+other.vel[j])
            # The bottom of a pat is supported by wet crystals until buoyant.
            bed=.0065*min(1.,f.crystals/90.)
            b.local[2]=max(extent[2]+bed,f.top('Bowl')-.64*extent[2])
            corner=abs(b.local[:2])+extent[:2]
            r=np.linalg.norm(corner)
            clearance=.046+.7375*(b.local[2]-extent[2])-r
            if clearance<0:
                b.local[:2]+=clearance*corner*np.sign(b.local[:2])/r
