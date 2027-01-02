"""Toast material coordinates, spoon profile and conservative surface transport. SI except g."""
import numpy as np

RIM=.0178
ELONG=1.24
DEPTH=.0114
K=DEPTH/RIM**2
BREAD_H=.017
STEP=.0008
AX=np.arange(-56,57)*STEP
XX,YY=np.meshgrid(AX,AX)
BOUND=(abs(XX)<.042)&(abs(YY)<.043)
AREA=STEP*STEP
# Model the same parabolic underside in contact and rendering. Return height in bread coordinates.
def underside(x,y,q):
    dx=x-q[0]
    dy=(y-q[1])/ELONG
    c,s=np.cos(q[3]),np.sin(q[3])
    det=c*c+4*K*s*(dx-K*s*dy**2)
    u=2*(dx-K*s*dy**2)/(c+np.sqrt(np.maximum(0,det)))
    r2=u*u+dy*dy
    return np.where((det>=0)&(r2<=RIM**2),q[2]-s*u+c*K*r2,np.inf)

def low(a):
    x=min(RIM,np.tan(a)/(2*K))
    return np.cos(a)*K*x*x-np.sin(a)*x

def interp(field,X,Y,x,y):
    u=np.clip((x-X[0])/(X[1]-X[0]),0,len(X)-1.00001)
    v=np.clip((y-Y[0])/(Y[1]-Y[0]),0,len(Y)-1.00001)
    i=u.astype(int); j=v.astype(int);u-=i;v-=j
    return (1-v)*((1-u)*field[j,i]+u*field[j,i+1])+v*((1-u)*field[j+1,i]+u*field[j+1,i+1])

class Slice:
    """Cartesian cut crumb with a rounded crown, alveoli, toasted edges and crust."""
    def __init__(self):
        rng=np.random.default_rng(2250802)
        n=289
        self.x=np.linspace(-.0485,.0485,n)
        self.y=np.linspace(-.052,.052,n)
        x,y=np.meshgrid(self.x,self.y)
        u=x/.0485;v=y/.052
        edge=np.maximum(abs(u),abs(v))
        # Warp only the crust region. The spoon's working area stays Cartesian.
        c=np.clip((edge-.87)/.13,0,1)
        corner=np.clip((np.hypot(np.maximum(0,abs(u)-.71),np.maximum(0,abs(v)-.73))-.26)*.54,0,.11)
        xx=x+c*(-x*corner+.0011*np.sin(112*y+.4)+.00028*np.cos(681*y+2*x)+
                .0014*u*np.exp(-((v-.65)/.19)**2))
        yy=y+c*(-y*corner+.00069*np.cos(134*x-1)+.00028*np.sin(465*x)+.003*max0(v)*(1-u*u))
        grain=rng.standard_normal(x.shape)
        def noise(n):
            return interp(rng.standard_normal((n,n)),np.linspace(-1,1,n),np.linspace(-1,1,n),u,v)
        rise=noise(7)
        body=noise(37)
        grit=noise(129)
        z=BREAD_H+.00035*rise+.00017*body+.00010*grit+.000076*grain-.00085*c*c
        dark=np.zeros_like(z)
        # Ruptured cell walls including slanted, merged holes with individually baked rims.
        for _ in range(1960):
            cx,cy=rng.uniform(-.046,.046),rng.uniform(-.049,.049)
            rx=np.clip(rng.lognormal(-7.46,.61),.00028,.0036)
            ry=rx*rng.uniform(.46,1.24);shear=rng.uniform(-.76,.76)
            i,j=np.searchsorted(self.x,[cx-3*rx,cx+3*rx]);l,h=np.searchsorted(self.y,[cy-2*ry,cy+2*ry])
            sl=np.s_[l:h,i:j]
            d=(y[sl]-cy)/ry
            rr=((x[sl]-cx)/rx+shear*d)**2+d*d
            pit=np.exp(-1.85*rr)
            lip=np.exp(-5*(rr-1.04)**2)
            z[sl]+=np.minimum(.0028,rx*1.43)*(-pit+.082*lip)
            dark[sl]+=.73*pit-.09*lip
        toast=np.clip(.43+.12*rise+.11*noise(12)+.085*body+.066*grain+.07*grit+
                      .28*v+.46*c,.015,.97)
        base=(1-toast[...,None])*np.array([.92,.535,.224])+toast[...,None]*np.array([.105,.022,.005])
        self.color=np.clip(base*(1-.76*dark+.15*grain+.1*grit)[...,None]*(1-.61*c**2)[...,None],.004,1.)
        self.xyz=np.stack((xx,yy,z),axis=-1)
        self.z=interp(z,self.x,self.y,XX,YY)
        self.mass=np.zeros_like(XX)
        self.rho=1.12
        self.work=0.
        self.travel=0.
        self.normal=0.
        self.last=None
        self.gap=None
        self.temp=21.
        self.peak=0.
        self.displaced=0.
        self.dry_contact_s=0.
        self.transfer=0.
        self.samples=[]
    def thickness(self):
        return self.mass*(1.e-6/(self.rho*AREA))
    def touch(self,q,v,h,f,contact):
        """Normal response from sampled metal vs crumb. Only actual dry contact opens the transfer."""
        dz=underside(XX,YY,q)-self.z
        j,i=np.unravel_index(dz.argmin(),dz.shape)
        self.gap=float(dz[j,i])
        self.normal=0.
        self.last=q.copy()
        self.peak=max(self.peak,-self.gap)
        if self.gap>.025:return
        layer=self.thickness()
        slip=v[:2]
        speed=float(np.linalg.norm(slip))
        path=speed*h
        wet=np.maximum(0,np.minimum(layer,layer-dz))
        squeeze=float(wet.sum()*AREA)
        # Small deflections below the peaks deflect the crumb. Wet load is due to
        # the displaced volume of the coating, even with a fully emptied spoon.
        dry=max(0.,-self.gap)
        normal=min(.82,163*dry+min(.13,4.6e4*squeeze))
        if normal<=0:return
        self.normal=normal
        drag=slip*(.21*normal/(speed+.014))
        contact('Spoon','Bread',np.r_[-drag,normal])
        self.work+=float(drag@slip)*h
        self.travel+=path
        f.adhesion=self.work
        dm=0.
        if dry>0:self.dry_contact_s+=h
        if dry>0 and f.scoop and q[3]>.42:
            # Capillary bridge at the loaded lip. Surface motion shears off the attached bolus.
            dm=min(max(0.,f.g('Spoon')-.63),normal*(139*h+1230*path)*min(1.,1.9*q[3]))
            if dm>0:
                f.add('Bread',f.take('Spoon',dm),f.T['Spoon'])
                self.rho=f.g('Bread')/f.ml('Bread')
                # Wetting nucleates at the real lowest touching strip, biased out of the bowl.
                w=np.exp(-.5*(((XX-XX[j,i]-.003*np.sin(q[3]))/.0052)**2+
                              ((YY-YY[j,i])/.0074)**2))*BOUND
                self.mass+=w*(dm/w.sum())
                self.transfer+=dm
        # Local squeeze flow to the nearest unconstrained cells and the leading
        # meniscus. This also redistributes curd after the spoon stops dispensing.
        if self.mass.max()>0:
            excess=np.maximum(0,self.mass-np.maximum(dz,0)*(AREA*self.rho*1.e6))
            moved=float(excess.sum())
            if moved>1.e-10:
                self.mass-=excess
                cx=(excess*XX).sum()/moved
                cy=(excess*YY).sum()/moved
                dx,dy=slip/(speed+.022)*.005
                w=np.exp(-((XX-cx-dx)**2+(YY-cy-dy)**2)/.000127)*BOUND
                w*=np.clip((dz-self.thickness())/.004,0,1)/(.0017+self.thickness())
                self.mass+=w*(moved/w.sum())
                self.displaced+=moved
        self.samples.append(dict(gap_m=self.gap,deflection_m=dry,local_xy_m=[XX[j,i],YY[j,i]],
            normal_N=normal,friction_N=-drag,travel_m=path,transfer_g=dm,h=h))
    def relax(self,h):
        # Thin film with a yield threshold. Conservative face fluxes keep the footprint local.
        if not self.transfer:return
        for a in (0,1):
            nxt=np.roll(self.mass,-1,a)
            d=self.mass-nxt
            flux=np.sign(d)*np.maximum(abs(d)-.000065,0)*min(.23,16*h)
            flux*=BOUND & np.roll(BOUND,-1,a)
            self.mass+=np.roll(flux,1,a)-flux

def max0(v):
    return np.maximum(v,0)
