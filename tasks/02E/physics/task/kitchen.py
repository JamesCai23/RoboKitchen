"""Force-driven root handling, local blade failure and contact-supported serving."""
from mechanics import *
from ribbon import Ribbon

# Explicit rigid island while tissue is joined or supported by the narrow
# board clamp. The island can only be divided across a failed interface.
class Island:
    def __init__(self,k,ids):
        self.k=k; self.ids=A(ids,dtype=int)
        self.mass=float(k.data.mass[self.ids].sum())
        self.q=k.q[self.ids[0]].copy()
        self.center=(k.data.orig[self.ids].T@k.data.mass[self.ids])/self.mass
        self.loc=k.data.orig[self.ids]-self.center
        self.x=k.x[ids[0]]-self.q@self.loc[0];self.v=k.v[ids[0]].copy()
        residual=np.max(abs(k.x[self.ids]-(self.x+self.loc@self.q.T)))
        if residual>.0001:raise ValueError(('island no longer rigid',residual))
        self.omega=np.zeros(3)
        self.r=max(.009,float(np.linalg.norm(self.loc,axis=1).max())+.012)
        self.I=self.mass*.38*self.r**2
        self.cloud=np.concatenate([k.data.cloud[j][::max(1,len(k.data.cloud[j])//120)]+p for j,p in zip(ids,self.loc)])
        self.sole=None
    def base(self,q):
        return min(float(((self.k.data.cloud[j]+p)@q[2]).min()) for j,p in zip(self.ids,self.loc))
    def move(self,target,R,h,feed=None,held=True,floor=None,external=None):
        k=self.k
        x=self.x;v=self.v;m=self.mass;w=66.;vref=np.zeros(3) if feed is None else feed
        extra=np.zeros(3)if external is None else external
        T=np.zeros(3);applied=T
        if held:
            applied=cap(m*(w*w*(target-x)+1.68*w*(vref-v)+G*UP)-extra,min(16.,m*78+1.1))
            rv=Rotation.from_matrix(R@self.q.T).as_rotvec()
            T=cap(self.I*(42**2*rv-76*self.omega),min(.82,.005+m*7.))
            k.hold=self.ids
        self.omega+=T*h/self.I
        self.q=Rotation.from_rotvec(self.omega*h).as_matrix()@self.q
        f=applied+extra-m*G*UP
        v+=f*(h/m);normal=0.
        if floor is not None and x[2]+h*v[2]-floor<self.r+.014:
            bottom=(self.cloud@self.q[2]).min() if self.sole is None else self.sole
            u=(floor-x[2]-bottom)/h
            normal=max(0.,(u-v[2])*m/h)
            if normal>0:
                k.impact+=max(0.,-v[2]-G*h)*m
                v[2]+=normal*h/m
                v[:2]*=max(0.,1.-.48*normal*h/m/max(.000001,norm(v[:2])))
        x+=v*h
        k.x[self.ids]=x+self.loc@self.q.T
        k.q[self.ids]=self.q
        k.v[self.ids]=v
        k.grasp_N=applied;k.grasp_Nm=T
        k.normal_N=normal
        k.work_J+=float(applied@v+T@self.omega)*h
        k.peak_hand=max(k.peak_hand,norm(applied))
        return normal

def prop(a,b,t):
    rv=Rotation.from_matrix(b@a.T).as_rotvec()
    return Rotation.from_rotvec(rv*t).as_matrix()@a

class Kitchen:
    def __init__(self,data,drive,case='both_trays',limit=None):
        self.data=data;self.drive=drive;self.case=case;self.limit=limit
        self.x=data.start[data.root]+data.orig
        self.q=E[None].repeat(len(data.ids),axis=0);self.v=self.x*0
        self.bed=np.zeros((121,121));self.skins=[];self.shed=set();self.fractured=set()
        self.strips=np.zeros((2,12),bool);self.work_J=0.;self.peak_hand=0.
        self.free_on={};self.loads={};self.support={};self.removed=set()
        self.T=np.where(data.kind=='peel',18.8,18.2).astype(float)
        self.core=np.full_like(self.T,17.8);self.metal=np.array([20.2,20.3]);self.moisture=np.full(len(self.T),.89)
        self.stage='initial';self.index=0;self.tick=0;self.sub=0;self.where=None;self.contacted=set()
        self.events=[];self.reactions=[];self.links={};self.cut_work={};self.peeled_g=0.
        self.max_peel_N=0.;self.max_knife_N=0.;self.knife_action=0.
        self.clamp={};self.pressure=0.
        self.reset_window()
    def reset_window(self):
        self.shear=0.;self.impact=0.;self.crack=0.;self.contact_N=0.
        self.grasp_N=np.zeros(3);self.grasp_Nm=np.zeros(3)
        self.normal_N=0.;self.hold=[];self.tools=[];self.support_steps=[]
        self.heat_J=0.;self.moment_J=0.
    def mark(self,stage,idx=0):
        self.stage=stage;self.index=int(idx)
        self.events.append(dict(stage=stage,index=int(idx),begin=self.sub/240))
    def note(self,what,**data):
        self.events.append(dict(event=what,time=self.sub/240,**data))
    def update(self,k=-1,target=None,R=E,feed=None,reaction=None):
        if feed is None:feed=np.zeros(3)
        if reaction is None:reaction=np.zeros(3)
        a=self.drive
        a.actuate(k,target,R,feed,reaction,H)
        if k>=0:
            work=(a.command[k,0]@a.v[k]+a.command[k,1]@a.omega[k])*H
            self.moment_J+=work
            self.work_J+=work
            self.tools.append([k,self.sub%12,*a.x[k],*a.command[k,0],*a.command[k,1],*reaction,work])
        if len(self.hold)or self.normal_N>0.:
            self.support_steps.append([self.sub%12,*self.grasp_N,*self.grasp_Nm,self.normal_N])
        for item in self.skins[-2:]:
            if not item.done:
                self.impact+=item.step(H)
                if item.done:
                    self.peeled_g+=1000*item.mass
                    self.note('peel_seat',mass_g=1000*item.mass,ids=item.ids,peak_z_m=item.pos[:,2].max())
        self.sub+=1
        if self.sub%12==0:
            self.tick+=1
            # Two-node thermal balance; convection at exposed skin, radial
            # conduction into core, additional heat due to contact work.
            give=(self.T-self.core)*DT/124.
            self.core+=give*.48;self.T+=(21.-self.T)*DT/415.-give
            self.metal+=(21.-self.metal)*DT/187.
    def warm(self,ids,energy,k):
        m=self.data.mass[ids].sum();self.T[ids]+=.8*energy/(m*3670.)
        self.metal[k]+=.2*energy/(MASS[k]*490.)
        self.heat_J+=energy
    def material(self,j):
        return np.array([i for i in np.flatnonzero(self.data.root==j) if i not in self.shed])




    def position(self,idx):
        return self.data.cloud[idx]@self.q[idx].T+self.x[idx]
    @staticmethod
    def shelf(pts,tray):
        x,y,_=(pts-TRAY[tray]).T
        dx=abs(x-np.clip(np.rint((x+.132)/(.264/19)),0,19)*(.264/19)+.132)
        dy=abs(y-np.clip(np.rint((y+.13125)/.0375),0,7)*.0375+.13125)
        aperture=(np.maximum(0.,dx-.0018)**2+np.maximum(0.,dy-.01435)**2<.00045**2)
        return (abs(x)<.135)&(abs(y)<.145)&~aperture
    def firm(self,idx,j):
        p=self.position(idx)
        if j>=0:
            mask=self.shelf(p,j);level=DECK
            if not mask.any():raise RuntimeError(('missed support',idx,j))
            if np.max(abs(p[:,:2]-TRAY[j,:2]),0).max()>.133:raise RuntimeError('food beyond insert')
        else:
            level=WOOD;mask=np.ones(len(p),bool)
            if np.any(p[:,:2]<A([.503,-.628])) or np.any(p[:,:2]>A([.745,-.284])):raise RuntimeError(('off board',idx,p.min(0),p.max(0)))
        bottom=(p[mask,2]-level).min()
        return float(bottom),int((p[mask,2]<=level+.00032).sum())
    def summary(self):
        D=self.data;groups=[[],[]];trim=[];gap=[]
        for i,g in self.free_on.items():
            p=self.position(i)
            if np.max(abs(g.v))>.001:continue
            if D.kind[i]=='trim':
                if np.all(p[:,:2]>[.503,-.628])and np.all(p[:,:2]<[.745,-.284])and abs(p[:,2].min()-WOOD)<.0002:trim.append(i)
                continue
            for j in range(2):
                if np.max(abs(p[:,:2]-TRAY[j,:2]))>.133:continue
                delta,n=self.firm(i,j)
                if n and abs(delta)<.0002:
                    groups[j].append(i);gap.append(abs(delta))
        coins=[i for i in groups[0]if D.kind[i]=='round']
        sticks=[i for i in groups[1]if D.kind[i]=='baton']
        cover=0.;other=0.
        for s in self.skins:
            pos=s.pos+BOWL
            if s.done and np.linalg.norm(s.pos[:,:2],axis=1).max()<.1146 and s.pos[:,2].max()<.112:cover+=s.mass
            if any(np.any((np.max(abs(pos[:,:2]-t[:2]),axis=1)<.143)&(pos[:,2]>=DECK-.003)) for t in TRAY):other+=s.mass
        inventory=D.mass[self.material(0)].sum()+D.mass[self.material(1)].sum()+sum(s.mass for s in self.skins if s.done)
        dims=np.array([np.ptp(p,axis=0)*1000 for p in D.cloud])
        lo=coins;hi=sticks
        return dict(lower_count=len(coins),upper_count=len(sticks),placed=groups,trim=trim,joined_cuts=len(D.cut)-len(self.fractured),
          min_round_mm=dims[lo,0].min()if lo else None,max_round_mm=dims[lo,0].max()if lo else None,
          min_baton_length_mm=dims[hi,0].min()if hi else None,max_baton_width_mm=dims[hi,1:].max()if hi else None,
          stock_g=D.mass.sum()*1000,offcuts_missing_g=(D.mass[D.kind=='trim'].sum()-D.mass[trim].sum())*1000,
          scrap_capture_pct=cover*1e5/max(self.peeled_g,.01),peel_on_food_g=other*1e3,balance_error_g=abs(inventory-D.mass.sum())*1e3,
          knife_work_J=self.knife_action,max_gap_m=max(gap,default=None),release_s=getattr(self,'release_steps',0)/240,
          release_max_drift_m=getattr(self,'max_drift',None))
