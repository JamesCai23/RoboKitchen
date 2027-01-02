"""08M water plant. SI except for mL and deg C. Body state belongs to PhysX."""
from math import pi, sqrt, sin, cos, atan2, exp, hypot
import numpy as np

DT=1/40
G=9.81
TOP=.914
TIP=np.array([.859,-1.506,1.1355])
# Kitchen 08 /World/{Rinse,Scullery}/Round_032 bottom face centres.
# Keep 'tap' as the original island parcel tag used in archival readback.
INLETS={'tap':(0,TIP),'tap_b':(1,np.array([-1.440,-.772,1.1355]))}
JETS=tuple(INLETS)
# Outer limits of the worktops and the openings in their horizontal slabs.
# Crossing the sink mouth means leaving the tracked surface, not a wet bead.
TOPS=((-.12,1.318,-1.905,-1.206,.648,1.063,-1.718,-1.316),
      (-1.824,-1.230,-2.777,0.,-1.669,-1.279,-1.110,-.323))

def landing(x,y):
    for i,(xl,xh,yl,yh,sx,ex,sy,ey) in enumerate(TOPS):
        if xl<x<xh and yl<y<yh:
            if sx<=x<=ex and sy<=y<=ey:
                return ('island_sink','window_sink')[i]
            return 'stone'
    return 'outside'
TOOLS={'jug':'/Top/Jug/GlassJug','cup':'/Top/Cup/Graduate','pad':'/Top/Cloth/DryPad'}
POTS={'a':'/Top/PotA','b':'/Top/PotB'}
VALVES={'tap_a':'/World/IslandValve','tap_b':'/World/WindowValve'}
PATHS={**TOOLS,**POTS,**VALVES}
R={'jug':.042,'cup':.037,'a':.054,'b':.060}
H={'jug':.092,'cup':.097,'a':.081,'b':.090}
M={'jug':.117,'cup':.094,'a':.38,'b':.44,'pad':.138}
C={'jug':.042,'cup':.044,'a':.032,'b':.037,'pad':0.}
HOME={'jug':(.557,-1.614,TOP),'cup':(.557,-1.437,TOP),'pad':(-.038,-1.338,TOP+.007),
      'a':(.106,-1.538,TOP),'b':(.346,-1.538,TOP)}
FLOOR=.006
TARGET={'a':300.,'b':425.}
INITIAL={'a':145.,'b':220.,'jug':0.,'cup':0.}
ASSIGN={'jug':'a','cup':'b'}
SUPPLY=16.
ROOM=22.
ZERO=np.zeros(3)

def unitcap(v,maxnorm):
    return v*min(1.,maxnorm/max(1.e-10,sqrt(v@v)))

def roty(q):
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])

def err(q,angle):
    # Rotation vector of requested quaternion times conjugate of observed.
    x,y,z,w=q
    c=cos(.5*angle);s=sin(.5*angle)
    v=np.array([-c*x-s*z,s*w-c*y,-c*z+s*x])
    return 2*v*(1 if c*w+s*y>0 else -1)

def diff(q,prev):
    x,y,z,w=q
    a,b,c,d=prev
    return np.array([x*d-w*a-y*c+z*b,y*d-w*b-z*a+x*c,z*d-w*c-x*b+y*a])*(2/DT if q@prev>0 else -2/DT)

def level(r,v):
    return FLOOR+1e-6*v/(pi*r*r)

class Basin:
    """Integrate the cross-sectional area of a tilted, circular cylinder.
    Hydrostatic plane height is tabulated against volume for 1/4 degree bins.
    In the rapid discharge regime, excess head drives a broad crested outflow.
    """
    def __init__(self,key):
        self.r=R[key]
        self.h=H[key]-FLOOR
        self.capacity=self.h*pi*self.r**2*1e6
        self.x=np.linspace(-self.r,self.r,162)[1:-1]
        w=np.sqrt(self.r**2-self.x**2)
        self.area=w/w.sum()*pi*self.r*self.r*1e6
        self.curves={}
    def solve(self,theta,ml):
        if abs(theta)<.001: return ml*1e-6/(pi*self.r**2)
        # integrate projected liquid chord at fixed abscissas
        st=sin(theta);ct=cos(theta)
        if abs(ct)<.001:ct=.001
        l=-abs(st)*self.r+min(ct*self.h,0.)
        u= abs(st)*self.r+max(ct*self.h,0.)
        for i in range(13):
            z=(l+u)/2
            column=((z+self.x*st)/ct).clip(0,self.h)
            v=column@self.area
            if ct<0:v=self.capacity-v
            if v<ml:l=z
            else:u=z
        return (u+l)/2
    def outflow(self,theta,ml):
        if ml<=.35 or theta<.15:return 0.,0.
        st=sin(theta);ct=cos(theta)
        if theta<1.56:
            hold=(self.h-(self.r-self.x)*st/ct).clip(0,self.h)@self.area
            if hold>=ml:return 0.,0.
        head=max(0.,self.solve(theta,ml)-(self.h*ct-self.r*st))
        # Short rolled spout. Include the freely draining sheet beyond vertical.
        flux=.65*(2/3)*.047*sqrt(2*G)*head**1.5*1e6
        if theta>1.56:flux=max(flux,(ml-.35)*max(0.,-ct)*80)
        return min(ml-.35,flux*DT),head

class Fluid:
    def __init__(self):
        self.v=INITIAL.copy()
        self.wall={'a':21.7,'b':22.3,'jug':22.,'cup':22.,'pad':22.,'tap_a':21.,'tap_b':21.}
        self.temp={'a':20.5,'b':23.,'jug':22.,'cup':22.}
        self.basin={k:Basin(k) for k in ASSIGN}
        self.ledger={k:0. for k in POTS}
        self.supply=0.
        self.lost=0.
        self.loss_ml=dict(island_sink=0.,window_sink=0.,outside=0.)
        self.outlet_ml=dict.fromkeys(JETS,0.)
        self.collected_ml={j:{k:0. for k in ASSIGN} for j in JETS}
        self.pad=0.
        self.wicking=np.zeros((13,11))
        # Effective in-plane hydraulic diffusivity of warp and weft.
        # One coefficient per shared face gives equal and opposite flux.
        x,y=np.indices(self.wicking.shape)
        dx=1.08e-4*(1.+.57*np.sin(.43*x+1.74*y)+.34*np.cos(2.42*y-.24*x))
        dy=1.35e-5*(1.+.35*np.sin(.49*x+1.19*y)+.28*np.cos(.88*y-1.05*x))
        self.mobility=(dx[:-1]*DT/(.083/12)**2,dy.T[:-1]*DT/(.076/10)**2)
        self.pressure_xy=np.zeros(2)
        self.slip=0.
        self.audio={}
        self.drops=[]
        self.route=[]
        self.lip={k:0. for k in ASSIGN}
        self.agitation={k:0. for k in R}
        self.bead={k:0. for k in ASSIGN}
        self.pin={k:0 for k in ASSIGN}
        self.texture=np.random.default_rng(807).uniform(-1.,1.,(96,3))
        self.faucet=np.zeros(2)
        self.travel={k:0. for k in ASSIGN}
        self.laden={}
        self.kick={k:0. for k in R}
        self.wet=0.
        self.age=0.
        # Keep measured mass and normal impulse together so an equal
        # impulse from a lighter, faster parcel excites a narrower splash.
        self.impacts={k:[] for k in R}
        self.impact_ml={k:[] for k in R}
        self.since_flow={k:0. for k in ASSIGN}
        self.operations=[]
    def ledger_error(self):
        return sum(INITIAL.values())+self.supply-sum(self.v.values())-sum(self.lip.values())-sum(x[2] for x in self.drops)-sum(x[2] for x in self.route)-self.lost-self.pad
    def update(self,pose,load,contact_sum):
        self.age+=DT
        tap=(.859,-1.506,1.136)
        self.audio=dict(caught=[],drops=[],lip=tap,cloth=pose['pad'][0].copy(),touch=[],
                        arrivals=[],stone_arrivals=[],weir=[],rubbing=None,
                        water_landings=[])
        for k,events in self.impacts.items():
            if events:
                keep=[e for e in events if self.age-e[0]<=.42]
                self.impact_ml[k]=self.impact_ml[k][len(events)-len(keep):]
                self.impacts[k]=keep
        hit=0.; splash=0.; tip=0.
        for i,key in enumerate(VALVES):
            q=pose[key][1]
            angle=-2*atan2(q[2],q[3])
            self.faucet[i]=101*max(0.,min(1.,(angle-.055)/.91))
            m=self.faucet[i]*DT
            if m>0:
                self.supply+=m
                src=JETS[i]
                self.outlet_ml[src]+=m
                speed=.6+1.1*self.faucet[i]/101
                self.drops.append([INLETS[src][1].copy(),np.array([.0,.0,-speed]),m,SUPPLY,src])
            self.wall[key]+=((ROOM-self.wall[key])*.02+(SUPPLY-self.wall[key])*self.faucet[i]*.0015)*DT
        # The original event tuple carries the island gauge. Keep the window
        # gauge independent, including its closing motion and flight tail.
        self.audio['window_valve']=(float(self.faucet[1]),float(pose['tap_b'][4][2]))
        if self.faucet[1]>0 and self.faucet[0]==0:
            self.audio['lip']=tuple(INLETS['tap_b'][1])
        for k in ASSIGN:
            p,q,A,vel,w=pose[k]
            # Ignore empty approaches. Measure maximum loaded displacement from
            # the place where this vessel actually intercepted the inlet water.
            if self.v[k]>20.:
                start=self.laden.setdefault(k,p.copy())
                self.travel[k]=max(self.travel[k],hypot(p[0]-start[0],p[1]-start[1])*1000)
            theta=atan2(-A[2,0],A[2,2])
            m,head=self.basin[k].outflow(theta,self.v[k])
            self.since_flow[k]=0. if m>0. else self.since_flow[k]+DT
            if m>0:
                edge=A@np.array([R[k]+.003,0.,H[k]])
                origin=p+edge
                self.audio['lip']=origin.copy()
                # Tangential adhesion to the outer glass and detachment from the rolled edge.
                film=min(.8-self.lip[k],.006*m)
                self.lip[k]+=film
                self.v[k]-=m
                speed=.19*sqrt(2*G*head)
                arm=edge-A[:,2]*C[k]
                u=vel+np.array([w[1]*arm[2]-w[2]*arm[1],w[2]*arm[0]-w[0]*arm[2],w[0]*arm[1]-w[1]*arm[0]])
                self.drops.append([origin,u+np.array([speed,0.,-.22]),m-film,self.temp[k],k])
                self.audio['weir'].append([k,origin.copy(),m-film,head,speed])
                tip+=m
            # Surface-tension retention followed by gravity drainage once the lip turns upright.
            if self.lip[k]>.025 and theta<.25:
                # The wetting line pins on nonuniform glass asperities. A larger drip
                # separates when the accumulated bead exceeds the local capillary load.
                h,dy,dx=self.texture[(self.pin[k]+(37 if k=='cup' else 0))%96]
                self.bead[k]=min(self.lip[k],self.bead[k]+.71*DT)
                threshold=.051+.028*h
                if self.bead[k]>=threshold or self.lip[k]<=self.bead[k]:
                    dm=self.bead[k]
                    self.bead[k]=0.
                    self.pin[k]+=1
                    self.lip[k]-=dm
                    # Pinned film leaves the wetted arc on either side of
                    # the spout. A tilted rim and measured translation set
                    # the fall while local texture perturbs departure.
                    a=.51*dy
                    origin=p+A@np.array([(R[k]+.004)*cos(a),(R[k]+.004)*sin(a),FLOOR])
                    self.drops.append([origin,vel+np.array([.019*dx,.026*dy,0.]),dm,self.temp[k],k+'_film'])
        for k in R:
            self.kick[k]=0.
        flying=[]
        for drop in self.drops:
            p,u,m,temp,src=drop
            old=p[2]
            u[2]-=G*DT
            p+=u*DT
            caught=False
            for k in (ASSIGN if src in INLETS else POTS):
                center=pose[k][0]
                if (p[0]-center[0])**2+(p[1]-center[1])**2 >= (R[k]-.0005)**2:continue
                z=center[2]+level(R[k],self.v[k])
                if p[2]<=z and old>=z-.001:
                    self.temp[k]=(self.temp[k]*self.v[k]+temp*m)/(self.v[k]+m)
                    self.v[k]+=m
                    if k in POTS:self.ledger[k]+=m
                    else:self.collected_ml[src][k]+=m
                    impulse=m*.001*abs(u[2])
                    self.kick[k]+=impulse/DT
                    self.audio['caught'].append([k,[p[0],p[1],z],self.v[k],abs(u[2]),m])
                    # Solve the contact point on the same semi-implicit
                    # segment used by the hydraulic catch. Keep the
                    # fraction for the 48 kHz pressure excitation.
                    fraction=max(0.,min(1.,(old-z)/max(1.e-12,old-p[2])))
                    self.audio['arrivals'].append([fraction,p-u*(DT*(1.-fraction)),old,p[2]])
                    if k in POTS:
                        x,y,_=pose[k][2].T@(p-center)
                        self.impacts[k].append((self.age,x,y,impulse))
                        self.impact_ml[k].append(m)
                    self.agitation[k]+=m*abs(u[2])*.000055
                    hit+=m*abs(u[2])
                    caught=True
                    break
            if caught:continue
            if p[2]<=TOP:
                self.audio['drops'].append([p[0],p[1],TOP,abs(u[2]),m])
                fraction=max(0.,min(1.,(old-TOP)/max(1.e-12,old-p[2])))
                wet_before=0.
                crossing=p-u*(DT*(1.-fraction))
                target=landing(crossing[0],crossing[1])
                self.audio['water_landings'].append((src,target,float(crossing[0]),float(crossing[1]),float(m)))
                if target=='stone':
                    # Coalesce beads within their wetting radius on the stone.
                    for pool in self.route:
                        if (pool[0]-p[0])**2+(pool[1]-p[1])**2<.00014:
                            wet_before=pool[2]
                            pool[3]=(pool[3]*pool[2]+temp*m)/(pool[2]+m)
                            pool[2]+=m
                            break
                    else:self.route.append([float(p[0]),float(p[1]),m,temp])
                    splash+=m*abs(u[2])
                else:
                    self.lost+=m
                    self.loss_ml[target]+=m
                self.audio['stone_arrivals'].append([fraction,crossing,old,p[2],wet_before])
            else:flying.append(drop)
        self.drops=flying
        p,_,A,vel,_=pose['pad']
        self.wet=0.
        self.pressure_xy=(A[:2,:2].T@(np.asarray(contact_sum)/load-p[:2]) if load>.03 else np.zeros(2))
        self.slip=float(A[:2,0]@vel[:2])
        if load>.03 and p[2]<TOP+.009 and hypot(*vel[:2])>.006:
            self.wet=load
            for pool in self.route:
                xy=A[:2,:2].T@(np.array(pool[:2])-p[:2])
                if abs(xy[0])<.0415 and abs(xy[1])<.038:
                    m=min(pool[2],max(0,38-self.pad),2.5*DT*load)
                    self.wall['pad']+=(pool[3]-self.wall['pad'])*m*4.18/(.138*1700+self.pad*4.18)
                    self.pad+=m;pool[2]-=m
                    i=round((xy[0]+.0415)*(12/.083))
                    j=round((xy[1]+.038)*(10/.076))
                    self.wicking[i,j]+=m
            self.route=[a for a in self.route if a[2]>1e-12]
        if self.pad>0:
            # Conservative in-plane wicking with no flux through fabric edges.
            for axis,coeff in enumerate(self.mobility):
                w=self.wicking if axis==0 else self.wicking.T
                delta=np.diff(w,axis=0)*coeff
                w[:-1]+=delta;w[1:]-=delta
            assert self.wicking.min()>=0. and abs(self.wicking.sum()-self.pad)<1.e-9
        for pool in self.route:pool[3]+=(ROOM-pool[3])*.075*DT
        for k in R:
            # Coupled wet glass, exposed surface convection, substrate relaxation.
            self.agitation[k]*=exp(-6*DT)
            vol=self.v[k]
            wetarea=pi*R[k]**2+2*vol*1e-6/R[k]
            dQ=(self.wall[k]-self.temp[k])*wetarea*145*DT if vol>.001 else 0.
            self.wall[k]+=((ROOM-self.wall[k])*.32*DT-dQ)/(M[k]*840)
            if vol>.001:
                self.temp[k]+=(dQ+(ROOM-self.temp[k])*pi*R[k]**2*9*DT)/(vol*4.18)
        return (self.faucet[0],hit/DT,tip/DT,splash/DT,self.wet*hypot(*vel[:2]))
    def values(self,pose):
        return dict(pot_a_ml=self.v['a'],pot_b_ml=self.v['b'],transfer_a_ml=self.ledger['a'],transfer_b_ml=self.ledger['b'],
                    jug_ml=self.v['jug']+self.lip['jug'],cup_ml=self.v['cup']+self.lip['cup'],
                    tap_a_ml_s=self.faucet[0],tap_b_ml_s=self.faucet[1],
                    jug_travel_mm=self.travel['jug'],cup_travel_mm=self.travel['cup'],wipe_N=self.wet,
                    jug_slot_mm=1000*np.linalg.norm(pose['jug'][0]-HOME['jug']),cup_slot_mm=1000*np.linalg.norm(pose['cup'][0]-HOME['cup']),
                    route_water_ml=sum(x[2] for x in self.route),absorbed_ml=self.pad,balance_error_ml=abs(self.ledger_error()),
                    discarded_ml=self.lost,received_ml=self.supply,flight_ml=sum(x[2] for x in self.drops))
