"""Opposed jaws on a tied stem bundle and the offset cutlery bolster."""
import numpy as np
from math import pi, sqrt
TIE=.0056
Z_TIE=.0045
PAD=.0021
# Lower bound of grip and bolster is above the domed crust. The tang
# lies on the steel cutting plane and runs out beyond the rim of d1.
GRIP=np.array([[0,.042,.055],[0,.044,.063],[0,.055,.083],
               [0,.065,.112],[0,.07,.133],[0,.071,.137]])
RADIUS=np.array([.003,.0078,.0084,.0091,.008,.0003])

class Forceps:
    def __init__(s):
        s.aperture=.018 # half-gap to inside of pads, m
        s.target=.018;s.speed=s.work=0.
        s.normal=np.zeros(2);s.friction=np.zeros(3)
        s.temperature=21.;s.soak=0.
        s.lifted=False;s.travelling=False;s.landed=False
        s.min_grip=1.;s.motor=0.;s.offset=np.zeros(3)
    def exchange(s,H,herbs,dt):
        if herbs:
            s.temperature+=(H.sauce-s.temperature)*(1.-np.exp(-dt*.28))
            s.soak+=(1-s.soak)*(1.-np.exp(-dt*.051))
        else:s.temperature+=(21.-s.temperature)*(1.-np.exp(-dt*.027))
    def pinch(s,w,dt):
        herb=w.bodies['thyme_sprig'];tool=w.bodies['tongs']
        dx,dy,dz=s.offset=herb.p-tool.p
        # Spring drive at both jaws. Pad and string compliances in series.
        # Each jaw effective mass 18 g, kN/m contact, viscous hinge.
        span=TIE+np.array([-dx,dx])
        hit=abs(dy)<.007 and abs(dz)<.0034 and abs(dx)<.021
        s.motor=np.clip(290*(s.target-s.aperture)-4.7*s.speed,-2.,2.)
        s.normal=np.clip(900*(span-s.aperture),0.,1.9) if hit else np.zeros(2)
        s.speed+=(s.motor+s.normal.mean())*dt/.018
        s.speed=np.clip(s.speed,-.081,.081)
        s.aperture+=s.speed*dt
        s.work+=abs(s.motor*s.speed)*2*dt
        s.normal=np.clip(900*(span-s.aperture),0.,1.9) if hit else np.zeros(2)
        if min(s.normal)>0:
            w.touch('tongs/thyme_tie',float(s.normal.sum()),.000042,dt*abs(s.speed))
        s.friction[:]=0.
    def transport(s,w,floor,dt):
        # Project onto the no-slip velocity only within the Coulomb cone.
        # Equal and opposite impulse goes back into the driven tool.
        from model import g,Z,bounded
        herb=w.bodies['thyme_sprig'];tool=w.bodies['tongs']
        limit=.48*2*min(s.normal)
        free_v=herb.v-dt*g*Z
        gap=tool.p-herb.p
        target=gap/dt
        f=(target-free_v)/(dt*(1/herb.m+1/tool.m))
        s.friction=bounded(f,limit)
        dv=-s.friction*dt/tool.m
        tool.v+=dv;tool.p+=dt*dv
        herb.v=free_v+s.friction*dt/herb.m
        herb.normal=0.
        if herb.p[2]+dt*herb.v[2]<floor:
            dv=(floor-herb.p[2])/dt-herb.v[2]
            herb.normal=dv*herb.m/dt
            herb.v[2]+=dv
            w.impact+=herb.m*max(0.,dv-dt*g)
        herb.p+=dt*herb.v
        herb.support='waste bowl' if herb.normal>0 else 'tongs'
        s.offset=herb.p-tool.p
        s.min_grip=min(s.min_grip,limit-np.linalg.norm(f))
        if limit<=0 or np.linalg.norm(s.offset)>.001:
            raise RuntimeError(('thyme slipped',s.report()))
    def report(s):
        return dict(half_gap_m=s.aperture,offset_m=s.offset.copy(),normal_N=s.normal.copy(),
                    friction_N=s.friction.copy(),motor_N=s.motor,motor_J=s.work,margin_N=s.min_grip,
                    lifted=s.lifted,held=s.travelling,landed=s.landed,temperature_C=s.temperature)
    def draw(s,m,p,steel):
        a=s.aperture
        for side in (-1,1):
            pad=p+np.array([side*(a+PAD),0,Z_TIE])
            m.cloud(66,pad,[PAD,.0058,.0045],steel,21,'steel',20,True)
            pts=np.array([[side*(a+PAD),0,.005],[side*(a+.004),0,.016],
                          [side*(a+.01),0,.056],[side*(a*.65+.009),0,.105],
                          [side*.005,0,.171],[side*.003,0,.177]])
            m.tube(66,p+pts,[.0018,.0027,.0039,.0044,.0038,.0034],steel,21,'steel',14)
        m.cloud(66,p+[0,0,.176],[.006,.004,.005],steel,21,'steel',14)
    def stems(s,m,p):
        T=s.temperature
        # Five independently fanned stems pass through the same compressed tie.
        r=np.clip(s.aperture,.004,TIE) if min(s.normal)>0 else TIE
        for j in range(5):
            t=np.linspace(-.044-j*.001,.045+.001*j,27)
            fan=np.clip((abs(t)-.005)/.04,0,1)
            x=(j-2)*.39*r+fan*((j-2)*.005+.003*np.sin(125*t+j))
            z=Z_TIE+.00078*np.cos(2.7*j)+fan*(.0012*np.sin(85*t+j)+.0016*(j%2))
            stem=np.column_stack([x,t,z])
            coat=s.soak
            m.tube(45,p+stem,.00068,np.array([.31,.173,.029])+coat*np.array([-.056,-.118,-.022]),T,'wet',9)
            for side in (-1,1):
                vi=np.flatnonzero((abs(t)>.009)&(np.arange(len(t))%2==j%2))
                az=1.25*side+.72*np.sin(122*t[vi]+j)
                leaves=stem[vi]+np.column_stack([.0016*np.cos(az),.0016*np.sin(az),.0007*np.cos(t[vi]*293)])
                tint=np.clip(.76+.24*np.sin(239*t[vi]+j),.45,1.)
                color=np.array([.069,.225,.017])+coat*np.array([.125,-.164,-.006])
                m.cloud(46,p+leaves,tint[:,None]*[.0036,.00163,.00074],tint[:,None]*color,T,'wet',10,a=az)
        a=np.linspace(0,2*pi,29)
        for j in (-1,1):
            cord=np.column_stack([(r-.00042)*np.cos(a),.00125*j+.00032*np.cos(a),Z_TIE+.00322*np.sin(a)])
            m.tube(47,p+cord,.00055,[.58,.34,.155],T,'satin',8)
