"""A pair of telescoping slotted forks. World axes, metres, tine top as datum.
A comb is inserted at the pan floor. Static friction propagates over the
support graph. The only upward force during travel is unilateral support.
"""
import numpy as np

HALF_X=.090
HALF_Y=.047
PITCH=.004
WIRE=.00059
BOTTOM=-100

def paper_path(start,end,t):
    def segment(t0,d):
        u=min(1.,max(0.,(t-t0)/d))
        return u*u*(3.-2.*u),6.*u*(1.-u)/d
    x,dx=segment(1.61,1.26)
    a,da=segment(1.23,.68)
    b,db=segment(2.57,.68)
    w=end[0]-start[0]
    near=-.075
    y1,y2=near-start[1],end[1]-near
    return (start[0]+w*x,start[1]+y1*a+y2*b),np.array([w*dx,y1*da+y2*db])

class Fork:
    def __init__(self, s, mask, origin, dest, side):
        self.ids=np.flatnonzero(mask)
        self.start=np.array(origin,dtype=float)
        self.end=np.array(dest,dtype=float)
        self.side=side
        self.start[1]+=side*HALF_Y
        self.nest=origin[1]<-1
        self.half_x=.074 if self.nest else HALF_X
        self.half_y=.075 if self.nest else (HALF_Y if side else 2*HALF_Y)
        self.direction=side or -1
        self.serve=side!=0
        self.cross_pier=not side and not self.nest
        self.duration=4.45 if side or self.cross_pier else (3.6 if self.nest else 3.25)
        self.top=1.229 if side else 1.139
        self.start[2]+=.00245 if origin[0]<-.45 else .0012
        self.end[2]+=.063 if side else (.061 if dest[0]>-.45 else .036)
        self.pos=self.start+[0,0,.117]
        self.open=0.
        self.prev=self.pos.copy()
        self.speed=np.zeros(2)
        self.prev_speed=self.speed.copy()
        self.closed=0.
        self.xyz0=s.A[self.ids,:2].copy()
        self.worst_offset=0.
        self.worst_overhang=-1.
        self.min_supported=len(self.ids)
        self.lift_samples=0
        self.load=0.
        self.peak=0.
        self.work=0.
        self.trail=[]
        self.vz=self.prev_vz=0.
        self.force=np.zeros(6)
        self.log=[]
        self.max_balance=0.
        self.prev_v=s.nodes[:,:,3].mean(1)
    def drive(self,t):
        def f(t):
            v=min(1.,max(0.,t))
            return v*v*(3.-2.*v)
        self.prev=self.pos.copy()
        self.prev_speed=self.speed.copy()
        u=np.clip((t-1.23)/(self.duration-2.43),0.,1.)
        self.speed=6*u*(1-u)*(self.end-self.start)[:2]/(self.duration-2.43)
        self.closed=self.open
        # The tine bank advances from its ferrule then retracts beneath
        # the food. Keep all lateral travel at full clearance.
        self.open=f((t-.35)/.35)-f((t-self.duration+.75)/.35)
        self.pos=self.start+(self.end-self.start)*f((t-1.23)/(self.duration-2.43))
        if self.cross_pier:
            # At full lift, turn in front of Pier0 with the whole tine bank.
            # Leave enough time to meet the original 6.2 m/s² traction limit.
            # contact.cpp consumes both derivatives at each Hermite interval.
            self.pos[:2],self.speed=paper_path(self.start,self.end,t)
        self.pos[2]=(self.start[2]+.117*(1-f(t/.35))
            +(self.top-self.start[2])*f((t-.75)/.45)
            +(self.end[2]-self.top)*f((t-self.duration+1.2)/.4)
            +.126*f((t-self.duration+.35)/.35))
        self.prev_vz=self.vz
        def df(t):
            return 6*t*(1.-t) if 0<t<1 else 0.
        self.vz=(-.117*df(t/.35)/.35+
             (self.top-self.start[2])*df((t-.75)/.45)/.45+
             (self.end[2]-self.top)*df((t-self.duration+1.2)/.4)/.4+
             .126*df((t-self.duration+.35)/.35)/.35)
    def geometry(self):
        return np.array([*self.prev,*self.pos,self.closed,self.open,self.direction,
                         self.half_x,self.half_y,PITCH,WIRE,*self.prev_speed,*self.speed,self.prev_vz,self.vz],float)
    def observe(self,s,samples):
        # Trace each actual vertical path from contact nodes to the metal.
        a,b=s.A,s.nodes
        direct=b[:,:,6]==BOTTOM
        touched=(np.abs(b[:,:,2]-a[:,8,None]-b[:,:,4])<.000001)&(b[:,:,5]>0)
        active=direct&touched
        seen=active.any(1)
        if seen.any():
            for i in np.argsort(a[:,10]):
                if not seen[i]:
                    below=b[i,:,6].astype(int)
                    valid=below[(below>=0)&touched[i]]
                    if valid.size:seen[i]=seen[valid].any()
        carrying=(s.tt>=1.21 and s.tt<=self.duration-1.21)
        self.force=samples[:6].copy()
        self.load=float(self.force.mean())
        self.peak=max(self.peak,self.force.max())
        self.work+=samples[6:].sum()
        ids=np.flatnonzero(seen)
        carried_g=a[ids,6].sum()
        weight=carried_g*.00981
        v=b[:,:,3].mean(1)
        inertia=.001*np.dot(a[ids,6],v[ids]-self.prev_v[ids])/.05
        self.prev_v=v
        err=self.load-(weight+inertia)
        f=active.any(1)
        fraction=np.zeros(s.n)
        for i in np.argsort(a[:,10]):
            if not seen[i]:continue
            idx=touched[i]
            edges=b[i,idx,6].astype(int)
            share=np.where(edges>=0,fraction[edges.clip(0)],edges==BOTTOM)
            fraction[i]=np.average(share,weights=b[i,idx,5])
        self.log.append(dict(tick=s.tick+1,traverse=carrying,rows=ids,direct=np.flatnonzero(f),
             fractions=fraction[ids],body_g=a[ids,6],tissue_g=s.m0[ids]-s.loss[ids].sum(1),
             oil_g=s.oily[ids],coat_g=s.coat[ids].sum(1),glaze_g=s.glaze[ids].sum(1),
             carried_g=carried_g,dependent_g=a[seen&~f,6].sum(),gravity_N=weight,
             supported_gravity_N=.00981*np.dot(fraction,a[:,6]),tine_N=self.force,mean_N=self.load,
             traction_N=a[ids,19:21].sum(0),delta_N=self.load-weight,inertial_N=inertia,balance_N=err))
        if carrying:self.max_balance=max(self.max_balance,abs(err))
        q=self.ids
        delta=a[q,:2]-self.pos[:2]
        error=np.abs(delta-(self.xyz0-self.start[:2])).max()
        xy=s.world(q)-self.pos[:2]
        over=(abs(xy)+a[q,7,None,None]*a[q,12,None,None]-[self.half_x,self.half_y]).max()
        if carrying:
            self.lift_samples+=1
            self.min_supported=min(self.min_supported,int(seen[q].sum()))
            self.worst_offset=max(self.worst_offset,error)
            self.worst_overhang=max(self.worst_overhang,over)
        self.trail.append([s.tick+1,*self.pos,self.open,self.load,int(seen[q].sum()),
                           int(seen.sum()-seen[q].sum()),float(error),float(over)])
    def report(self):
        return dict(rows=self.ids,trace=self.trail,loads=self.log,peak_direct_N=self.peak,max_traverse_err_N=self.max_balance,vertical_J=self.work,
                    traverse_ticks=self.lift_samples,min_supported=self.min_supported,
                    slip_m=self.worst_offset,overhang_m=self.worst_overhang)
