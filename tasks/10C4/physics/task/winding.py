"""Closing serving fork with long sprung prongs and a sliding collar.
Dimensions here feed both the rendering and the rod contact solve.
"""
import math
import numpy as np

COUNT=12
TIP=.00195
LENGTH=.077
CAP=.64  # N per captured strand, bounded static grip
def smooth(t):
    t=min(1.,max(0.,t))
    return t*t*(3.-2.*t)

class Fork:
    def __init__(self,M):
        self.contacts=np.zeros((M,8))
        self.pose=np.zeros(5)
        self.stats=np.zeros(10)
        self.dist=np.zeros(M)
        self.filled=False
        self.drops=np.zeros(M,dtype=bool)
        self.torque=self.work=self.spring=0.
        self.spin=self.closing=0.
    def command(self,s,plate):
        t=s.age
        if not t:
            self.contacts.fill(0.)
            self.drops.fill(False)
            self.spin=self.angle=self.closing=self.work=0.
            self.span=.126
            self.filled=False
            self.heights=[]
        # The fork descends after the assisted spoon starts its sweep.
        travel=smooth((t-25)/17)
        lift=smooth((t-20)/7)*(1-smooth((t-41)/10))
        press=smooth((t-46)/6)
        clear=smooth((t-53)/7)
        dst=(1-travel)*s.pan+travel*plate
        phase=s.which*2.39996
        dst[0]+=.0055*math.cos(phase)*travel
        dst[1]+=.0055*math.sin(phase)*travel
        dst[2]+=(TIP+.00018+.154*(1-smooth((t-2)/6))+.226*lift+.066*smooth((t-24)/6)*(1-smooth((t-36)/6))+
                 travel*(.049-.026*press)+.165*clear)
        # Two turns gather the wet portions. Finish turning against the dish.
        target=(6.6*smooth((t-5)/11)+6.25*smooth((t-13)/9)+1.5*smooth((t-21)/14)
                +(8.93+.74*math.sin(phase))*smooth((t-36)/17))
        width=.126-(.126-.0115)*smooth((t-8)/12)+.006*smooth((t-22)/9)+.009*smooth((t-53)/6)
        # Stop the spring collar before two adjacent prongs pinch
        # through a coated strand (centre pitch >= 9.7 mm).
        width=max(.019,width)
        inertia=.000125+.041*self.span**2
        for _ in range(12):
            self.torque=np.clip(inertia*(2450*(target-self.angle)-84*self.spin),-.46,.46)
            self.spin+=self.torque/inertia/240
            self.angle+=self.spin/240
            self.spring=np.clip(.058*(2550*(width-self.span)-80*self.closing),-6,6)
            self.closing+=self.spring/.058/240
            self.span+=self.closing/240
            self.work+=(abs(self.torque*self.spin)+abs(self.spring*self.closing))/240
        s.theta=self.angle
        return dst
    def tines(self):
        theta=self.pose[3]+np.arange(COUNT)*math.tau/COUNT
        return self.pose[:3]+self.pose[4]*np.column_stack([np.cos(theta),np.sin(theta),np.zeros(COUNT)])
    def step(self,s,plate,bed,radius):
        p=s.p
        pose=np.r_[s.tool,s.theta,self.span]
        if not s.age:self.pose=pose.copy()
        # The controller opens only after reaching the plate. Check the
        # actual supporting geometry before transferring any strand ID.
        self.stats.fill(0)
        self.dist.fill(0)
        n=20 if 5<=s.age<55 else 8
        a=np.flatnonzero(self.contacts[:,0])
        if s.age>=53 and len(a):
            j=self.contacts[a,1].astype(int)
            inside=np.linalg.norm(p.x[a,j,:2]-plate[:2],axis=1)<.111
            p.loc[a[inside]]=s.which+1
            p.env[a[inside]]=[*plate,.113,.029,0.,0.,0.,0.,0.]
            self.drops[a[inside]]=True
            self.contacts[a]=0.
        mass=(.35+.001*(s.uptake+s.coat*(s.poured*250+s.added+s.drop+50*s.melt+1.25*(s.render@s.fat))))*len(p.x)/384
        control=np.array([0.,0.,0.,0.,0.,TIP,LENGTH,COUNT,CAP,mass,0.])
        # Preserve the serial vessel pass while rods are still loose together.
        # The final loaded bundle and separated supports have disjoint regions.
        plated=np.all((p.loc>0)|(self.contacts[:,0]>0)) and s.age>20
        controls=np.tile(control,(n,1))
        controls[:,:5]=self.pose+(pose-self.pose)*(np.arange(1,n+1)[:,None]/n)
        controls[:,10]=(6<=s.age<=20)&(controls[:,2]<s.pan[2]+.016)
        dest=None
        if 25<=s.age<40:dest=np.array([0.,0.,.915,0.,.08,0.,0.,0.,0.,0.])
        elif s.age>=40:dest=np.array([*plate,.113,.029,0.,0.,0.,0.,0.])
        p.integrate(s,n,plated,bed,radius,controls=controls,dest=dest)
        self.pose=pose
        self.stats[0]/=n
        self.stats[3:6]/=n
        self.stats[6]/=n
        p.load[0]=np.linalg.norm(self.stats[3:6])
        p.load[1]=self.stats[1]
        a=np.flatnonzero(self.contacts[:,0])
        if len(a):
            # Independent recomputation at the end of the step, from the
            # actual solved nodes, the tine centre lines and the local film.
            t=self.contacts[a,0].astype(int)-1
            j=self.contacts[a,1].astype(int)
            d=p.x[a,j]-self.tines()[t]
            d[:,2]-=np.clip(d[:,2],0,LENGTH)
            self.dist[a]=np.linalg.norm(d,axis=1)-TIP-p.radius[a,j]
        if s.age==20:self.filled=len(a)==96
    def report(self,s):
        hit=np.flatnonzero(self.contacts[:,0])
        ids=np.flatnonzero(s.p.loc==s.which+1)
        top=float(s.p.x[hit,:,2].max()) if len(hit) else None
        return dict(tines=self.tines(),prong_radius=TIP,prong_length=LENGTH,
            tip_z=self.pose[2]-TIP,loaded_top=top,strands=hit,touch_count=len(hit),
            max_gap_m=np.max(abs(self.dist[hit]),initial=0.),peak_N=self.stats[2],
            reaction_N=-self.stats[3:6],reaction_Nm=-self.stats[6],slipped=int(self.stats[7]),
            span_normal_Ns=self.stats[9],captured=int(self.stats[8]),load_N=s.p.load[0],sum_contact_N=self.stats[0],work_J=self.stats[1],
            torque_Nm=self.torque,collar_N=self.spring,drive_work_J=self.work,
            total_released=int(self.drops.sum()),on_dish=len(ids))
