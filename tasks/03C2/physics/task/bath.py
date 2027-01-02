"""Ambient egg bath. Yolk and dispersed masses are partitions of the egg lot."""
from spec import *


class Bath:
    def __init__(self):
        self.land=np.zeros((2,2))
        self.delivered=np.zeros(2)
        self.intact=np.zeros(2)
        self.broken=np.zeros(2)
        self.whites=np.zeros(2)
        self.touch=np.zeros(2)
        self.whisk_J=0.
        self.last=None
        self.shear_m=0.
        self.wake=np.zeros(2)
        self.tine_xyz=None
        self.immersed=0.
        self.drag=np.zeros(3)
        self.travel=0.

    def feed(self,j,out,at):
        if out<=0:return
        self.land[j]=(self.land[j]*self.delivered[j]+at*out)/(self.delivered[j]+out)
        self.delivered[j]+=out
        # Estimated yolk fraction, with a little white preceding and following
        # the intact membrane through the shell gap.
        yolk=EGG[j]*(.315,.326)[j]
        increment=np.clip(self.delivered[j]-.20*EGG[j],0,yolk)-self.intact[j]-self.broken[j]
        self.intact[j]+=increment
        self.whites[j]+=out-increment

    def radius(self):
        return np.array([.0217,.0224])*np.cbrt(self.intact/np.array([16.191,17.6366]))

    def level(self,m):
        # Volume in the domes is excluded from the bulk fluid below them.
        return max(0.,sum(m.bath.values())-self.intact.sum())*1e-6/(1.04*np.pi*BATH_RADIUS**2)

    def advance(self,m,h,p,r,vel,reaction):
        k=K['fork']
        tips=(TINES@r[k].T+p[k]).reshape(4,-1,3)
        local=tips-BOWL
        self.tine_xyz=tips[:,0].copy()
        self.immersed=0.;self.drag[:]=0.;self.travel=0.
        old=local if self.last is None else self.last
        self.last=local
        m.bath_h=self.level(m)
        if m.bath_h<1e-6:return
        d=local[:,0]-old[:,0]
        speed=np.linalg.norm(d[:,:2],axis=1)/h
        wet=(np.linalg.norm(local[:,:,:2],axis=2)<.086)&(local[:,:,2]>=0.)&(local[:,:,2]<m.bath_h)
        if not wet.any():return
        self.immersed=float(wet.mean())
        direction=d[:,:2].mean(0)/h
        self.travel=float((speed*wet[:,0]).mean()*h)
        self.shear_m+=self.travel
        self.wake=local[:,0,:2].mean(0)
        # Segment-to-membrane distance for each of the four outer tine tips.
        # A fork in the whites can stir them but cannot rupture a missed yolk.
        for j,rad in enumerate(self.radius()):
            if rad<=0:continue
            delta=self.land[j]-old[:,0,:2]
            a=np.clip((delta*d[:,:2]).sum(1)/np.maximum(1.e-12,(d[:,:2]**2).sum(1)),0.,1.)
            closest=old[:,0]+a[:,None]*d
            dist=np.linalg.norm(closest[:,:2]-self.land[j],axis=1)
            hits=(dist<rad+.0007)&(closest[:,2]<m.bath_h+.70*rad)&(closest[:,2]>=0.)
            stroke=(speed*h*hits).sum()/4
            self.touch[j]+=stroke
            if self.touch[j]>.001:
                # Once punctured, the residual lobe is stripped by bath shear.
                dm=min(self.intact[j],(stroke*290.+self.travel*52.)*(.5+self.immersed))
                self.intact[j]-=dm;self.broken[j]+=dm
        fraction=self.broken.sum()/max(1.e-10,(self.intact+self.broken).sum())
        self.drag[:2]=cap(-direction*(.064+.11*self.immersed+.036*(1-fraction)),.11)
        reaction[k]+=self.drag
        work=max(0.,-self.drag[:2]@direction*h)
        self.whisk_J+=work
        m.mixing+=max(0.,fraction-m.mixing)*(1.-np.exp(-3.85*self.travel))
        m.bath_h=self.level(m)
        m.emit('whisk',work/h)

    def observe(self):
        return dict(delivered_g=self.delivered,white_g=self.whites,yolk_dome_g=self.intact,
                    dispersed_yolk_g=self.broken,impact_xy_m=self.land,tine_xyz_m=self.tine_xyz,
                    immersed_fraction=self.immersed,membrane_stroke_m=self.touch,
                    wet_travel_m=self.shear_m,drag_N=self.drag,work_J=self.whisk_J)

    def surface(self,xy,m,feedpos):
        # One continuous free surface. The ellipsoid integral 2*pi*r^2*h/3
        # gives each yolk cap its height from the mass still inside its membrane.
        x,y=xy.T
        r=np.hypot(x,y)
        angle=np.arctan2(y,x)
        z=m.bath_h+.00048*np.exp((r-BATH_RADIUS)/.0015)
        churn=1.-m.mixing
        ripple=np.sin(365*x+4*np.sin(94*y)+angle)+np.sin(315*y-2*np.sin(177*x))
        z+=.000065*churn*ripple
        if self.travel:
            d=np.linalg.norm(xy-self.wake,axis=1)
            z+=min(.00088,self.travel*.081)*np.cos(d*585)*np.exp(-d/.026)
        theta=angle-7*self.shear_m*np.exp(-r/.05)-.16*np.sin(155*r)
        # Pale albumen over white porcelain. Disrupted yolk, the incoming milk
        # and cinnamon wind around the tine path before homogenisation.
        white=np.array([.83,.722,.36])
        gold=np.array([.91,.414,.039])
        orange=np.array([.96,.157,.003])
        base=(white*(1-m.mixing)+gold*m.mixing)
        c=np.repeat(base[None,:],len(r),0)
        c*=1.+.024*ripple[:,None]*churn
        for j in range(2):
            rot=np.arctan2(self.land[j,1],self.land[j,0])
            d=np.hypot(r*np.cos(theta-rot)-np.linalg.norm(self.land[j]),r*np.sin(theta-rot))
            streak=np.exp(-np.maximum(0.,d+.002*ripple)**2/.00064)*churn*min(1.,self.broken[j]/10.)
            c+=(orange-c)*streak[:,None]
        for name,col,width in [('whole_milk',[.98,.92,.73],.025),('vanilla_extract',[.29,.083,.009],.009),
                               ('cinnamon',[.245,.057,.012],.007),('sugar',[.98,.90,.69],.013)]:
            centre=feedpos[name][:2]-BOWL[:2]
            rot=np.arctan2(centre[1],centre[0])
            d=np.hypot(r*np.cos(theta-rot)-.072,1.25*r*np.sin(theta-rot))
            swirl=np.clip((width+.0032*ripple-d)/(.008 if name!='cinnamon' else .003),0,1)
            c+=(col-c)*(churn*swirl*m.bath[name]/LOT[name])[:,None]
        for j,rad in enumerate(self.radius()):
            if rad<1.e-6:continue
            dx,dy=(xy-self.land[j]).T
            d=np.hypot(dx*(1.04-.09*j),dy/(1.04-.09*j))
            d*=1.+.024*np.sin(3*np.arctan2(dy,dx)+j)+.011*np.sin(490*dx)
            dome=np.sqrt(np.maximum(0.,1.-(d/rad)**2))
            z+=1.5*self.intact[j]*1.e-6*dome/(1.04*np.pi*rad**2)
            film=np.clip((rad+.0011-d)/.0022,0,1)
            pigment=orange*np.array([1.,1.+.21*j,1.])*(.83+.17*dome[:,None])
            c+=(pigment-c)*film[:,None]
        return np.column_stack((xy,z))+BOWL,c
