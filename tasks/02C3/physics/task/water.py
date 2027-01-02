"""Tilted cylindrical measure and ballistic lip flux. SI, grams and ml."""
from .model import np, m, Z, A, POT, clip
from .support import smooth

R=.055
H=.092
WALL=.003
BASE=.004
CAPACITY=m.pi*R*R*H*1.e6
y=R*((np.arange(512)+.5)/256-1)
area=2*np.sqrt(R**2-y**2)*(R/256)
area*=m.pi*R**2/area.sum()

def retained(theta):
    if theta>=.5*m.pi:return 0.
    return float(area@np.maximum(0.,H-(y+R)*m.tan(theta)))*1.e6

def level(theta,g):
    # Height of the horizontal surface on the downhill wall in local coordinates.
    slope=m.tan(min(theta,1.57079))
    lo,hi=0.,H
    for _ in range(26):
        h=.5*(lo+hi)
        if (area@np.maximum(0,h-(y+R)*slope))*1.e6<g:lo=h
        else:hi=h
    return hi

def profile():
    return [(0,-H-BASE),(R-.001,-H-BASE),(R+WALL,-H-.001),
            (R+WALL,-.001),(R+.0018,0),(R,0),(R,-H),(0,-H)]

def fluid(lathe,theta,g):
    v,f=lathe([(0,-H),(R-.00002,-H)]+[(r,-H) for r in np.linspace(R-.00002,0.,72)],128)
    top=v[256:]
    top[:,2]+=np.maximum(0.,level(theta,g)-(top[:,1]+R)*m.tan(min(theta,1.57079)))
    return v,f

def pour(c):
    c.mark('cover_chunks')
    c.tool='jug'
    key='potato_water'
    c.cup_g=c.qty(key)
    if not 0<c.cup_g<=CAPACITY:raise ValueError('measure capacity')
    lip=POT+Z*.198
    c.approach(lip)
    c.move(key,'jug')
    c.jets=[]
    c.poured=0.
    omega=0.
    # Pivot about the inner lip. Torque-limited angular servo, holding
    # gravity against a counterbalanced guide. Overflow is the excess
    # over the actual tilted cavity. A finite fall separates flux and impact.
    def tilt(u,dt):
        nonlocal omega
        command=1.596*smooth(u/.83)
        I=.00044+.001*c.cup_g*(.5*R**2+H**2/3.)
        torque=float(np.clip(I*(158*(command-c.pour_angle)-25*omega),-.065,.065))
        omega+=dt*torque/I
        c.pour_angle+=dt*omega
        capacity=retained(c.pour_angle)
        spill=c.move(key,'jet',max(0.,c.cup_g-capacity),'jug')
        c.cup_g=c.qty(key,'jug')
        c.flow=spill/dt
        if spill:
            c.jets.append([spill,c.d.p.copy(),c.d.v+A(0,-.078,-.037)])
        contact=0.
        left=[]
        for g,pos,v in c.jets:
            v[2]-=9.81*dt
            pos+=v*dt
            if pos[2]>POT[2]+BOTTOM+c.water_depth():
                left.append([g,pos,v])
                continue
            if np.linalg.norm(pos[:2]-POT[:2])>.060:raise RuntimeError('missed pan')
            n=c.move(key,'pot',g,'jet')
            c.potwater+=n
            c.poured+=n
            contact+=n*.001*abs(v[2])
            c.temp['pot']+=(100.-c.temp['pot'])*4.18*n/(390+4.18*c.potwater)
        c.jets=left
        c.impact+=contact
        c.support_reaction={'pot':contact/dt}
        c.tool_contact=dict(lip_m=c.d.p.copy(),angle_rad=c.pour_angle,omega=omega,torque_Nm=torque,
              radius_m=R,height_m=H,capacity_ml=CAPACITY,tilted_capacity_ml=capacity,
              in_measure_g=c.cup_g,falling_g=c.qty(key,'jet'),delivered_g=c.poured,
              impact_Ns=contact,source_C=100.,pot_depth_m=c.water_depth())
        return -Z*(.00981*c.cup_g-c.flow*.001*.037)
    c.run(3.8,lambda u:lip,tilt,shot=(28,6,'water_charge','pot'))
    if c.cup_g>.00001 or c.jets or abs(c.poured-c.total(key))>1.e-6:
        raise RuntimeError('incomplete water charge')
    c.water_obs=c.tool_contact.copy()
    c.tool_contact={}
    c.support_reaction={}
    c.tool='park'
    c.pour_angle=0.

# Shallow rolled-edge boiling insert. Its two opposite flanges can be
# lifted after draining to leave the full width of the pot for folding.
REST=A(.482,-1.096,.890)
BOTTOM=.0012
ANGLE=np.linspace(0,2*m.pi,160,endpoint=False)
RIM=np.minimum(.077,np.minimum(.060/np.maximum(.001,abs(np.cos(ANGLE))),.069/np.maximum(.001,abs(np.sin(ANGLE)))))
AREA=.5*m.sin(2*m.pi/len(RIM))*np.sum(RIM*np.roll(RIM,-1))
def well(lathe,depth=None):
    if depth is None:
        levels=[(0.,0),(.99,0),(1.018,.001),(1.018,.088),(1.035,.09),
                (1.035,.091),(1.,.091),(1.,BOTTOM),(0.,BOTTOM)]
    else:
        levels=[(0.,BOTTOM),(.999,BOTTOM),(.999,BOTTOM+depth),(0.,BOTTOM+depth)]
    v,f=lathe(levels,len(RIM))
    v[:,:2]*=np.tile(RIM,len(levels))[:,None]
    return v,f
