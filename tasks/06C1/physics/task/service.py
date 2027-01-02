"""Bottom-draw portion ladle, ballistic ejecta and food-supported deposits."""
from .anatomy import *
from .pool import Plate
from .anatomy import stream as jet

# SI. Open bowl with pressure-assisted check valve in the base. A bounded
# pressure differential draws in gravy from a shallow pan. Vent to atmosphere
# for gravity release. Each lot keeps its own share through the valve and flight.
PORT=.017
BASE=.044
SLOPE=.22
MAX_H=.038
AREA=pi*PORT**2
PUMP=690.
def volume(h):
    return pi*h*(BASE**2+BASE*SLOPE*h+(SLOPE*h)**2/3)*1e6
def height(g):
    return ((BASE**3+3*SLOPE*g*1e-6/pi)**(1/3)-BASE)/SLOPE
@lru_cache(3)
def ladle_body(wall,valve):
    metal=[.43,.416,.38]
    shell=lathe([(PORT,0),(.043,0),(.045,.001),(.046,.003),(.0546,.041),
        (.055,.042),(.0547,.043),(.053,.0434),(.0526,.042),(.05236,.040),
        (BASE,.002),(PORT,.002),(PORT,0)],metal,wall)
    # A sliding shutter retracts underneath the heel of the handle.
    gate=turn(lathe([(.00001,.00045),(.0175,.00045),(.0175,.0014),(.00001,.0014)],
                    [.21,.208,.20],wall),[0,.036*valve,0])
    a=np.arange(20)*2*pi/20
    h=np.linspace(0,1,47)[:,None]
    r=.006+.003*np.sin(pi*h)**2+.003*h**4
    stem=surface(r*np.sin(a),.051+h*.154+r*.74*np.cos(a),.035+h*.18-r*.67*np.cos(a),metal,T,True)
    h=np.linspace(.65,1.02,21)[:,None]
    r=.012+.0012*np.sin(26*h)
    grip=surface(r*np.sin(a),.051+h*.154+r*.74*np.cos(a),.035+h*.18-r*.67*np.cos(a),[.068,.026,.012],T,True)
    return concat(shell,stem,gate),grip

def ladle(b):
    s=b.serve
    metal,grip=ladle_body(s.wall,s.valve)
    yield 'GravyLadle',turn(metal,b.p[D]),'metal'
    yield 'LadleGrip',turn(grip,b.p[D]),'wood'
    load=b.carried.sum()
    if load>.001:
        z=height(load)
        r=np.linspace(0,1,28)[:,None]*(BASE+z*SLOPE)
        a=np.arange(72)*2*pi/72
        x=r*np.cos(a);y=r*np.sin(a)
        film=z+.002+min(.0008,.5*z)*np.sin(136*x+b.phys)*np.cos(153*y)
        yield 'GravyInBowl',turn(surface(x,y,film,s.color,b.tp[s.i],True,True),b.p[D]),'wet'

# Positions and rotations in the cup persist in flight and at rest.
OFF=A([[-.008,-.009],[.008,-.008],[-.008,.008],[.009,.008]])
@lru_cache(None)
def leaf_lot(pl,j):
    p,f,c,t=leaves([0,0,0],800+4*pl+j,2,.0115+.001*sin(2*j+pl),T)
    p[:,:2]-=np.mean(p[:,:2],0)
    p[:,2]-=p[:,2].min()
    p[:,:2]*=min(1.,.012/np.linalg.norm(p[:,:2],axis=1).max())
    return p,f,c,t
def stock_herb(i,b):
    count=int(round(b.stock[i]/.175))
    return concat(*(turn(leaf_lot(i-11,j),[*OFF[j],.0045+.00062*j]) for j in range(4-count,4)))

class Service:
    def __init__(self):
        self.active=False
        self.command='idle'
        self.wall=T
        self.plate=[None,None]
        self.events=[]
        self.flying=[]
        self.sprigs=[[],[]]
        self.color=A([.63,.178,.021])
        self.i=0
        self.valve=self.work=self.pressure=self.charge=0.
        self.scooped=np.zeros(2)
        self.landed=np.zeros(2)
        self.first_contact=np.zeros(2)
        self.start_tick()
    def start_tick(self):
        self.inflow=self.outflow=self.hit=self.leaf_hit=self.depth=self.reaction=0.
    def flying_g(self):
        return sum(float(x[2].sum()) for x in self.flying)
    def status(self,b):
        return dict(wet_depth_m=self.depth,pressure_Pa=self.pressure,pressure_limit_Pa=PUMP,
            pump_work_J=self.work,shutter=self.valve,net_draw_g=self.scooped.copy(),ladle_g=b.carried.sum(),
            flight_g=self.flying_g(),liquid_deposited_g=self.landed.copy(),first_contact=self.first_contact.copy(),
            leaf_deposits=[len(x) for x in self.sprigs],mesh_ml=[p.vol if p else 0. for p in self.plate],
            onion_deposited_g=b.onion_landed.copy())
    def prepare(self,b):
        self.plate=[Plate(i,b) for i in range(2)]
        self.active=True
        self.color=curry(b)
    def release_herb(self,b,i,pl,sub,duration):
        if sub or b.stock[i]<.001:return
        j=4-int(round(b.stock[i]/.175))
        if j and b.stepno-self.last_leaf<round(duration*20/4):return
        p=b.p[C+i].copy()
        if np.linalg.norm(p[:2]-PL[pl,:2])>.088 or p[2]<PL[pl,2]+.05:return
        self.last_leaf=b.stepno
        p+=np.r_[OFF[j],.0045+.00062*j]
        g=np.zeros(15);g[i]=min(b.stock[i],.175)
        b.stock[i]-=g[i]
        b.flow+=g[i]
        self.flying.append((p,b.v[C+i].copy()-[0,0,.065],g,pl,j,T))
        self.events.append(dict(step=b.stepno,kind='herb_release',plate=pl,lot=j,xyz=p.copy(),g=g[i]))
    def substep(self,b,h,sub):
        i=self.i
        p=b.p[D]
        # Inlet must intersect liquid in this very pan. Remove the actual
        # per-lot fraction, including unbound water, from the thermal reservoir.
        inside=hypot(*(p[:2]-PAN[:2]))<.116-.055
        depth=PAN[2]+b.level()-p[2] if inside else 0.
        wet=depth>0 and p[2]>=PAN[2]-1e-6
        self.depth=max(self.depth,depth)
        load=float(b.carried[i].sum())
        draw=self.command=='draw' and wet and load<self.charge-1.e-6
        drain=self.command=='drain' and load>0
        self.valve+=float(np.clip(float(draw or drain)-self.valve,-h*24,h*24))
        self.pressure=PUMP if draw else 0.
        if wet:
            self.wall+=(b.sauce-self.wall)*h*2.9
            # Reaction from displacement and normal drag on the underside.
            buoy=min(depth,.04)*pi*BASE**2*9810
            b.v[D,2]+=h*(buoy-1.6*b.v[D,2])/b.m[D]
        if draw:
            dp=max(0.,self.pressure+9810*(depth-height(load)-.002))
            port=min(AREA,2*pi*BASE*depth)
            g=min(.62*port*self.valve*math.sqrt(2*dp/1000)*h*1e6,self.charge-load,
                volume(MAX_H)-load,b.left.sum())
            if g>0:
                if self.scooped[i]==0:self.first_contact[i]=b.stepno
                fraction=g/b.left.sum()
                take=b.left*fraction
                b.left-=take;b.bound*=1-fraction
                b.wet*=1-fraction
                b.almond*=1-fraction
                b.herb*=1-fraction
                b.tp[i]+=(b.sauce-b.tp[i])*g/(load+g+b.onion_landed[i])
                b.carried[i]+=take
                self.work+=self.pressure*g*1e-6
                self.scooped[i]+=g;self.inflow+=g
                self.reaction=self.pressure*port*self.valve
                b.v[D,2]-=h*self.reaction/b.m[D]
                b.flow+=g;b.spat=p[0]
        if drain:
            # The vented port discharges only under positive hydrostatic head.
            speed=math.sqrt(2*9.81*height(load))
            g=min(load,.69*AREA*self.valve*speed*h*1e6)
            if g>0:
                portion=b.carried[i].copy() if g==load else b.carried[i]*(g/load)
                b.carried[i]-=portion
                # Narrow converging jet. Keep instantaneous momentum and lot vector.
                a=12*(b.phys+sub*h)
                origin=p+[.0008*sin(a),.0008*cos(a),0]
                vel=b.v[D]-[.018*sin(a),.018*cos(a),speed]
                self.flying.append((origin,vel,portion,i,-1,b.tp[i]))
                b.v[D,2]+=speed*g*.001/b.m[D]
                self.outflow+=g;b.flow+=g;b.spat=p[0]
        b.m[D]=.161+b.carried.sum()*.001
        remaining=[]
        for packet in self.flying:
            x,v,lots,pl,j,t=packet
            v[2]-=9.81*h
            if j>=0:v*=1-1.8*h
            x+=v*h
            grid=self.plate[pl]
            if x[2]>PL[pl,2]+.067:
                remaining.append(packet);continue
            z,owner=grid.sample(x[0],x[1])
            if x[2]>z:
                remaining.append(packet);continue
            crit(hypot(*(x[:2]-PL[pl,:2]))<.108,'outside plate')
            x[2]=z
            g=lots.sum()
            b.impulse+=g*.001*abs(v[2])
            b.spat=x[0]
            b.support.contact(pl,g,v[2])
            b.plated[pl]+=lots
            if j<0:
                grid.add(x,g)
                self.landed[pl]+=g;self.hit+=g
            else:
                self.leaf_hit+=g
                self.sprigs[pl].append((x.copy(),j,g,b.phys+sub*h))
            self.events.append(dict(step=b.stepno,substep=sub,kind='leaf' if j>=0 else 'gravy',lot=j,
                 plate=pl,xyz=x.copy(),support=int(owner),g=g,T_C=t,impact_Ns=-v[2]*g*.001))
        self.flying=remaining
    def finish_tick(self,b,dt):
        for j,grid in enumerate(self.plate):
            if grid.grams and (self.hit>0 or grid.rad<grid.target):
                grid.spread(b,dt)
    def rendering(self,b,geometry=None):
        yield from ladle(b)
        if not self.active:return
        for i,grid in enumerate(self.plate):
            if grid.grams:yield 'Pool%d'%i,grid.pool(b,self.color),'cream'
            for pos,j,g,ts in self.sprigs[i]:
                p,f,c,t=leaf_lot(i,j)
                # spread() replaces the surface whenever the bed changes.
                # Never reuse leaf coordinates across a flow or landing.
                key=('sprig',i,j)
                item=geometry.get(key) if geometry is not None else None
                if item is None or grid.surface is not item[0] or tuple(pos)!=item[1]:
                    v=p+pos
                    support,_=grid.sample(v[:,0],v[:,1])
                    v[:,2]=support+.00017+p[:,2]*.48
                    if geometry is not None:geometry[key]=(grid.surface,tuple(pos),v)
                else:v=item[2]
                temp=t+(b.tp[i]-T)*(1-exp(-.115*(b.phys-ts)))
                yield 'Sprig%d_%d'%(i,j),(v,f,c,temp),'leaf'
        stream=[]
        for x,v,lots,i,j,t in self.flying:
            if j>=0:
                yield 'Sprig%d_%d'%(i,j),turn(leaf_lot(i,j),x),'leaf'
            else:
                stream.append((x,lots.sum(),t))
        if stream:
            lip=b.p[D] if self.outflow and b.carried.sum()>.0001 else None
            yield 'PouringGravy',jet(stream,self.color,lip),'wet'
