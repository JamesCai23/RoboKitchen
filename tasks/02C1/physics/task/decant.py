"""Gravity overflow at a measured rim. SI units except for the food ledger (grams)."""
from cook import *
HEIGHT={RI:.062,ST:.079,TO:.079,OI:.018,CJ:.018}
DENSITY={RI:.81,ST:1.,TO:1.02,OI:.91,CJ:.54} # bulk g / mL
TARE={RI:.24,ST:.18,TO:.066,OI:.042,CJ:.041}
COL={TO:[.62,.038,.008],ST:[.36,.119,.022],OI:[.45,.324,.028]}
DT=1/240

class Cup:
    def __init__(self,b,l):
        self.l=l; self.I=b.index[l]
        x,y,z,self.r=CUPS[l];self.h=HEIGHT[l]
        self.rest=A([x,y,z]);self.edge=A([1.066*self.r,0.,self.h])
        self.home=self.rest+self.edge
        self.lip=self.home.copy(); self.v=np.zeros(3)
        self.a=0.;self.omega=0.;self.R=np.eye(3)
        self.base=self.rest.copy()
        self.count=0; self.bank=0.;self.stream={}
        self.outflow=[]
        self.radius=self.r*.979
        self.x=np.linspace(-self.radius,self.radius,81)
        self.chord=np.sqrt(np.maximum(0,self.radius**2-self.x**2))
        self.dx=self.x[1]-self.x[0]
        self.cell=b.m0[self.I[0]]*1.e-6/DENSITY[l]
        rng=np.random.default_rng(91+l)
        self.u=rng.uniform(.03,.97,(len(self.I),3))
        self.u[:,0]=((np.arange(len(self.I))*.618+.35)%1)*.94+.03
        self.distribution(b)
        b.v[self.I]=0.
    def distribution(self,b):
        # Hydrostatic columns clipped by the circular wall. The remaining
        # inventory sets the fill level, including during finite discharge.
        I=self.I[self.count:]
        if not len(I):return
        sn,cs=sin(self.a),max(.014,cos(self.a))
        elevation=-self.x*sn
        lo=elevation.min();hi=elevation.max()+self.h*cs
        area=2*self.dx*self.chord
        for _ in range(15):
            plane=(lo+hi)/2
            depth=np.clip((plane-elevation)/cs,0,self.h)
            if depth@area<len(I)*self.cell:lo=plane
            else:hi=plane
        self.depth=depth
        self.head=max(0,plane-(self.h*cs-self.radius*sn))
        weights=np.cumsum(depth*area)
        u=self.u[self.count:]
        X=np.interp(u[:,0]*weights[-1],weights,self.x)+.5*self.dx
        X=np.clip(X,-self.radius,self.radius)
        Y=np.sqrt(np.maximum(0,self.radius**2-X**2))*(2*u[:,1]-1)
        Z=np.interp(X,self.x,depth)*u[:,2]
        local=np.column_stack([X,Y,Z])
        # Flow along the narrowing lip channel is still carried by the cup.
        # Densification at the outlet follows the integrated flux.
        if self.head>0 or self.a>pi/2:
            throat=np.clip(1-(np.arange(len(I))+1-self.bank)/max(1,self.rate*.064),0,1)
            local+=(self.edge-local)*throat[:,None]
        pos=local@self.R.T+self.base
        b.v[I]=(pos-b.p[I])/DT;b.p[I]=pos
    def step(self,b,u):
        l=self.l;r=self.r
        away=PAN+A([-.046,0.,.156 if r>.03 else .133])
        goal=self.home.copy()
        goal[2]+=(away[2]-self.home[2])*(ease(u/.108)-ease((u-.874)/.083))
        goal[:2]+=(away[:2]-self.home[:2])*(ease((u-.108)/.187)-ease((u-.712)/.162))
        goal[1]+=.042*sin(2*pi*clamp((u-.32)/.345))
        target=1.87*(ease((u-.293)/.317)-ease((u-.65)/.103))
        mass=TARE[l]+b.m[self.I[self.count:]].sum()*.001
        F=bounded(mass*((goal-self.lip)*4300-124*self.v+[0,0,9.81]),31.)
        self.v+=(F/mass-[0.,0.,9.81])*DT
        self.lip+=self.v*DT
        inertia=mass*(r*r*1.3+.61*self.h**2)
        offset=(self.R@[-self.edge[0],0.,-.6*self.h])[0]
        torque=mass*9.81*offset
        M=np.clip(inertia*(4120*(target-self.a)-118*self.omega)-torque,-1.45,1.45)
        self.omega+=DT*(M+torque)/inertia
        self.a+=self.omega*DT
        self.R=rot(self.a,1);self.base=self.lip-self.R@self.edge
        b.addload('cup_'+str(l),self.lip,F,float(F@self.v)*DT,31.)
        b.addload('tilt_Nm_'+str(l),self.lip,A([0.,M,0.]),M*self.omega*DT,1.45)
        if u>.94 and np.linalg.norm(self.lip[:2]-self.home[:2])<.001:
            # Free the tare onto the physical counter after return.
            if self.lip[2]<self.home[2] or (self.lip[2]-self.home[2]<.0003 and self.v[2]<0):
                self.v[:]=0.
                self.lip[2]=self.home[2]
                self.base=self.lip-self.R@self.edge
        if self.count<len(self.I):
            self.rate=getattr(self,'rate',0.)
            self.distribution(b)
            # Torricelli spill velocity and effective cross section at crest.
            repose={RI:.28,CJ:.24,TO:.12}.get(l,0.)
            head=max(0.,self.head-repose*self.r*.23)
            if self.a>1.49:head=max(head,.32*self.r)
            speed=math.sqrt(2*9.81*head)
            self.rate=min(len(self.I)/.28,3.15*self.r*head*speed/self.cell)
            self.bank+=self.rate*DT
            while self.bank>=1 and self.count<len(self.I):
                i=self.I[self.count];self.bank-=1;self.count+=1
                # Finite-width sheet. Every emitted parcel crosses the low rim.
                y=(2*self.u[self.count-1,1]-1)*self.r*(.36 if l in (RI,TO) else .16)
                if l in (ST,OI):y=0.
                off=self.R@A([math.sqrt(self.edge[0]**2-y*y)-self.edge[0],y,0.])
                pos=self.lip+off
                vel=self.v+A([.16+.36*speed,.19*y/self.r,-.04-.29*speed])
                b.p[i]=pos;b.v[i]=vel;b.loc[i]=AIR
                self.stream[i]=[pos.copy(),vel.copy(),0.]
                self.outflow.append([int(i),b.tick,self.a,pos.copy(),vel.copy(),self.lip.copy(),b.m[i],head])
        for i in list(self.stream):
            pos,vel,age=self.stream[i];self.stream[i][2]+=DT
            b.v[i,2]-=9.81*DT;b.p[i]+=b.v[i]*DT
            b.normal[i]=0.
            if b.p[i,2]<=PAN[2]+b.bed[i]:
                if np.linalg.norm(b.p[i,:2]-PAN[:2])>.13:raise RuntimeError(('missed rim',l,i,b.p[i]))
                mass=b.m[i]/1000.
                energy=.5*mass*float(b.v[i]@b.v[i])
                b.sound('flow',b.p[i,0],energy)
                b.normal[i]=-mass*b.v[i,2]/DT
                b.tangent[i]=np.linalg.norm(b.v[i,:2])*mass/DT
                b.p[i,2]=PAN[2]+b.bed[i];b.loc[i]=HOT
                # Radial runout from the dissipated normal impulse.
                d=b.p[i,:2]-PAN[:2]
                b.v[i,:2]+=.27*(-b.v[i,2])*d/max(.024,np.linalg.norm(d))
                b.v[i,2]=0.
                del self.stream[i]
        J=self.I[b.loc[self.I]==HOT]
        if len(J):
            b.p[J,:2]+=b.v[J,:2]*DT
            b.v[J,:2]*=.948
            b.v[J[np.linalg.norm(b.p[J,:2]-PAN[:2],axis=1)>.119],:2]*=-.14
    def finish(self,b):
        I=self.I
        if not (b.loc[I]==HOT).all():raise RuntimeError(('retained',self.l,self.count,len(self.stream)))
        # Dissipate the remaining microscopic slip on the wet pan.
        b.v[I,:2]*=np.maximum(0,1-.17*9.81*DT/np.maximum(np.linalg.norm(b.v[I,:2],axis=1),1e-10))[:,None]
        b.contacts.append([b.tick,'rim',NAMES[self.l],self.outflow])
        # Empty cup seats on its original counter.
        if np.linalg.norm(self.lip-self.home)>.003:raise RuntimeError(('cup not seated',self.l,self.base))
    def fill(self):
        # Tilted, wall-clipped free surface. Rolled wet contact line.
        j=np.where(self.depth>1e-6)[0]
        x=self.x[j,None];u=np.linspace(-1,1,33)[None,:]
        y=self.chord[j,None]*u
        z=self.depth[j,None]+.00045*np.abs(u)**10
        v,f=loft(np.stack(np.broadcast_arrays(x,y,z),2),False)
        return v@self.R.T+self.base,f
    def trace(self):
        return dict(lot=self.l,lip=self.lip.copy(),origin=self.base.copy(),angle=self.a,
                    remaining=len(self.I)-self.count,air=len(self.stream),omega=self.omega)
