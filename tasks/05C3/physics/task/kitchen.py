"""05C3 SI mechanical loop. All edible inventory in grams. Positive z is up."""
import json, math, time
from pathlib import Path
import numpy as np
from .surface_cpu import waves
from math import sin, cos, pi, exp, sqrt
A=np.array
root=Path(__file__).resolve().parents[2]
P=A([-.258,-1.004,.952])
R=.108
B=A([[x,y,.927] for x in (-.19,-.53) for y in (-1.871,-2.218)])
board=B+[0,.16,-.004]
S=['cumin_seed','chilli_flakes','olive_oil','carrot','split_red_lentils','vegetable_stock','milk','salt','plain_yogurt','naan']
issued=A([4.2,.4,27.3,600.,140.,1000.,128.75,1.,60.,359.])
bmass=A([88.,93.,87.,91.])
cp=A([1.6,1.6,2.,3.7,1.7,4.15,3.9,1.,3.8,2.55])
# bottom plane, inside radius, rim height, dry mass kg, exit radius (metering valves)
spec={
 'cumin':(-.142,-1.471,.91,.031,.028,.062,.0045),
 'chilli':(-.141,-1.375,.91,.029,.024,.056,.003),
 'oil':(-.141,-1.568,.91,.032,.039,.074,.005),
 'carrot':(-.337,-1.395,.91,.096,.086,.34,.044),
 'lentil':(-.529,-1.395,.91,.063,.05,.147,.024),
 'stock':(-.258,-.64,.945,.065,.103,.342,.013),
 'milk':(-.461,-1.556,.91,.04,.057,.114,.009),
 'salt':(-.141,-1.277,.91,.027,.026,.051,.003),
 'cream':(-.265,-1.564,.91,.029,.069,.098,.0032),
 'reserve':(-.233,-.821,.95,.041,.03,.072,.0038),
 'scoop':(-.139,-.325,.91,.028,.011,.056,.017),
 'paddle':(-.141,-.222,.91,.02,.237,.073,0.),
 'blender':(-.144,-.106,.91,.032,.301,.54,0.),
 'server':(-.705,-1.405,.91,.068,.046,.242,.0115)}
for j in range(4):spec['naan%d'%j]=(-.601,-.531-.157*j,.962,.103,.024,bmass[j]*.001,0.)
keys=list(spec)
home=A(list(spec.values()))[:,:3].copy()
tare=A(list(spec.values()))[:,5:6]
dt=1/240
# Angle is about world -Y, with the receiving lip on local -X.
tips=set(keys[:8])|{'scoop','reserve','server'}
radius=A(list(spec.values()))[:,3]
height=A(list(spec.values()))[:,4]
inertia=np.maximum(.00008,tare[:,0]*(radius**2*.44+height**2/3))
pitch_limit=np.minimum(.75,72*inertia)
def rotate(points,a):
    c,t=cos(a),sin(a)
    return np.asarray(points)@A([[c,0,t],[0,1,0],[-t,0,c]])
def lip(k):
    return A([-.025,0,.0078]) if k=='scoop' else A([-spec[k][3],0,spec[k][4]])
# Cross-sectional strip integration at the downhill rim. Volume in ml.
strip=np.linspace(-1,1,97)[1:-1]
weights=np.sqrt(1-strip**2)
weights/=weights.sum()
def capacity(k,angle):
    r,h=spec[k][3:5]
    if k=='scoop':r,h=.023,.0078
    if angle>=pi/2:return 0.
    y=np.maximum(0.,h-(.0018 if k=='scoop' else .0035)-r*(1+strip)*math.tan(max(0.,angle)))
    return pi*r*r*1.e6*(weights@y)
rho=dict(cumin=.42,chilli=.23,salt=1.2,oil=.91,carrot=1/2.98,lentil=1/1.34,stock=1.,milk=1.03,scoop=.4,reserve=.4,server=1.028)
def repose(k):
    return .37 if k in ('cumin','salt','chilli','scoop','reserve','carrot','lentil') else 0.

def clamp(x):return min(1.,max(0.,x))
def disk(r,a):return A([r*cos(a),r*sin(a)])
def dump(file,o):
    Path(file).write_text(json.dumps(o,indent=1,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),allow_nan=False))
def amounts():
    q=json.loads((root.parent/'references/quantities.json').read_text())['lots']
    out={}
    for i,k in enumerate(S):
        out[k]=dict(unit=q[k]['unit'],issued=q[k]['quantity'],asset='task/kitchen.py#'+keys[i] if i<9 else 'task/kitchen.py#naan0..3',
            resolution={0:'5 ml spoons, estimated bulk density 0.42 g/ml',2:'15 ml tablespoons at 0.91 g/ml',5:'1 g/ml',6:'1.03 g/ml',9:'Four prepared torn pieces, model mass in ID order'}.get(i,'Net recipe lot, no tare'),
            body_masses_g=[issued[i]] if i<9 else bmass.tolist(),total_g=issued[i])
    dump(root/'payload/amounts.json',dict(id='05C3',lots=out))

gravity=A([0.,0.,9.81])
def norm1(v):
    # All callers use one contiguous float64 row. Same dot and sqrt as
    # numpy.linalg.norm without the generic matrix/axis dispatch.
    return sqrt(v.dot(v))

class Rig:
    """Bounded fixture wrench. Native carriers pitch only at an open lip."""
    def __init__(self):
        self.x=home.copy()
        self.v=home*0
        self.work=np.zeros(len(keys))
        self.peak=self.work.copy()
        self.load=home*0
        self.contact=home*0
        self.board_impulse=np.zeros(4)
        self.board_onset=None
        self.high=0.
        self.native=None
        self.low=0.
        self.pitch=self.work.copy()
        self.rate=self.work.copy()
        self.twist=self.work.copy()
        self.angle_goal=0.
        self.turn_work=self.work.copy()
        self.max_twist=self.work.copy()
        self.loaded=tare.copy()
        self.floor_impulse=self.work.copy()

        self.limit=tare*23.+A([.1,.1,.6,12,3,19,3,.1,1.3,.1,.1,.1,.1,9,0,0,0,0])[:,None]
    def rim(self,k):
        i=keys.index(k)
        return self.x[i]+rotate(lip(k),self.pitch[i])
    def step(self,k,target,m,resistance,dt=dt):
        i=keys.index(k) if k else -1
        x,v=self.x,self.v
        u=np.zeros(x.shape)
        if i>=0:
            err=target-x[i]
            vel=err*18
            vel*=min(1.,.86/(norm1(vel)+1e-9))
            acc=(vel-v[i])*47
            acc*=min(1.,6.8/(norm1(acc)+1e-9))
            u[i]=m[i]*(acc+gravity)-resistance[i]
            u[i]*=min(1.,float(self.limit[i,0]/(norm1(u[i])+1.e-10)))
            self.high=max(self.high,norm1(v[i]))
        self.twist.fill(0.)
        if k in tips:
            # Rotational guide through the base centre. Angle and rate are read from PhysX.
            err=self.angle_goal-self.pitch[i]
            w=max(-3.4,min(3.4,err*17))
            lim=pitch_limit[i]
            self.twist[i]=max(-lim,min(lim,inertia[i]*42*(w-self.rate[i])))
        # Native reads return new arrays. Only the CPU contact model mutates in place.
        rate0=self.rate if self.native else self.rate.copy()
        ext=u+resistance
        v0=v if self.native else v.copy()
        if self.native:
            self.x,self.v,self.pitch,self.rate=self.native(ext,self.twist,dt)
        else:
            self.rate+=dt*self.twist/inertia
            self.pitch+=dt*self.rate
            v+=dt*(ext/m-gravity)
            x+=v*dt
            z=home[:,2].copy()
            for j in range(4):
                if norm1(x[14+j,:2]-board[j,:2])<.075:z[14+j]=board[j,2]
            for j in [10,11,12,13]:
                if norm1(x[j,:2]-P[:2])<R:z[j]=P[2]
            hit=x[:,2]<=z
            # Kit-free check only. A unilateral support removes normal
            # velocity and applies a limited tangential friction impulse.
            # A sticking contact on every collision would preclude a sweep.
            closing=np.maximum(0.,-v[hit,2])
            speed=np.linalg.norm(v[hit,:2],axis=1)
            v[hit,:2]*=np.maximum(0.,1.-.5*closing/np.maximum(1.e-12,speed))[:,None]
            v[hit,2]=0.
            x[hit,2]=z[hit]
        self.load=u
        self.loaded=m
        self.turn_work+=self.twist*(self.rate+rate0)*(.5*dt)
        self.max_twist=np.maximum(self.max_twist,abs(self.twist))
        self.contact=(self.v-v0)/dt*m-ext+m*gravity
        self.floor_impulse+=np.maximum(0,self.contact[:,2])*dt
        # A released bread can strike its support and settle between control
        # samples. Integrate only the closing impact, excluding static weight.
        if k is None:
            normal=self.contact[14:,2]-m[14:,0]*9.81
            self.board_impulse+=np.where(v0[14:,2]<-.025,np.maximum(normal,0.)*dt,0.)
        # Only the requested fixture has a non-zero applied wrench.
        # The contact and resistance terms above still cover every body.
        if i>=0:
            self.work[i]+=(u[i]*(self.v[i]+v0[i])*(.5*dt)).sum()
            self.peak[i]=max(self.peak[i],sqrt((u[i]*u[i]).sum()))
            h=self.x[i]
            d=norm1(h[:2]-P[:2])
            if d<R*.85 and k in ('scoop','server','paddle','blender'):
                self.low=min(self.low,h[2]-P[2])
            if h[2]<P[2]+.132 and d<.16 and k in ('scoop','paddle','blender','server'):
                if d+spec[k][3]>R+.0001:raise RuntimeError(('rim',k,d,h))
        if not np.isfinite(self.x).all():raise ValueError('force integration')
    def pos(self,k):return self.x[keys.index(k)]

class Surface:
    """Damped shallow layer, reflecting rim. Local latent-heat nucleation, impact
    momentum and Doppler advection of warm plumes. Height in m, temperature in C."""
    def __init__(self,r,n=35):
        self.r=r
        self.dx=2*r/(n-1)
        self.y,self.x=np.mgrid[-r:r:complex(n),-r:r:complex(n)]
        self.rad=np.hypot(self.x,self.y)
        self.ins=self.rad<=r
        self.outside=~self.ins
        self.edge_drop=1.6*(self.rad/self.r)**4
        self.h=self.x*0
        self.v=self.h.copy()
        self.T=self.h+21
        self.bubbles=[]
        self.pops=0
        self.phase=0
        self.w=0
    def value(self,f,x,y):
        n=len(self.x)-1
        if np.isscalar(x) and np.isscalar(y):
            a=min(max((x+self.r)/self.dx,0.),n-1.e-7)
            b=min(max((y+self.r)/self.dx,0.),n-1.e-7)
            i,j=int(a),int(b)
        else:
            a,b=[np.clip((u+self.r)/self.dx,0,n-1.e-7) for u in (x,y)]
            i,j=a.astype(int),b.astype(int)
        a-=i;b-=j
        return (f[j,i]*(1-a)+f[j,i+1]*a)*(1-b)+(f[j+1,i]*(1-a)+f[j+1,i+1]*a)*b
    def splash(self,p,m,t):
        mask=np.exp(-((self.x-p[0])**2+(self.y-p[1])**2)/.00014)
        self.v-=mask*min(.12,.009*m)
        self.T+=(t-self.T)*mask*min(.9,.15*m)
    def step(self,T,depth,spin,center,boil,rt,rng):
        self.pops=0
        self.w+=(spin-self.w)*.16
        self.phase+=self.w*.05
        if depth<.00001:return
        amplitude=min(.015,depth*.45,.00042*self.w**2)
        if amplitude:
            rad=np.hypot(self.x-center[0],self.y-center[1])
            sink=amplitude*np.exp(-(rad/.036)**2)
        q=self.T
        # Lagrangian backtrace on a rotation within the vessel
        c,s=cos(.05*self.w),sin(.05*self.w)
        if abs(s)>.001:q=self.value(q,c*self.x+s*self.y,c*self.y-s*self.x)
        self.T=q+(T-self.edge_drop-q)*(1-exp(-rt*(.68+boil+abs(self.w))))
        if boil>.0001:
            for _ in range(min(20,rng.poisson(96*boil))):
                x,y=disk(.094*sqrt(rng.random()),rng.uniform(0,2*pi))
                self.bubbles.append([x,y,0.,rng.uniform(.002,.0085)])
        alive=[]
        for b in self.bubbles:
            b[2]+=.05
            x,y,t,r=b
            if t<.095+13*r:alive.append(b)
            else:
                self.pops+=1
                area=np.exp(-((self.x-x)**2+(self.y-y)**2)/(r*r))
                self.v-=.062*area
                self.T+=area*(T-self.T)
        self.bubbles=alive
        # CFL bounded for the first capillary-gravity mode
        factor=.005*9.81*min(depth,.017)/self.dx**2
        waves(self.h,self.v,self.ins,sink if amplitude else None,factor)
    def top(self,x,y):return self.value(self.h,x,y)

class BowlSurface(Surface):
    """An advancing soup film. Ceramic and soup have separate thermal nodes."""
    def __init__(self):
        super().__init__(.083,45)
        self.grams=0.
        self.impact=np.zeros(2)
        self.center=np.zeros(2)
        self.radius=0.
        self.scale=0.
        self.mean_depth=0.
        self.cell_g=np.zeros_like(self.T)
        self.T.fill(0.)   # dry nodes have no liquid enthalpy

    def spread(self,h):
        # Impact spreads a ~3 mm layer before the foot fills. Scale the
        # flared footprint and its depth inversely to keep the same volume.
        self.scale=min(1.,sqrt(max(h,0.)/.003))
        self.radius=(.059+.5*h)*self.scale
        self.center=self.impact*(1.-self.scale)
        self.mean_depth=h/max(self.scale**2,1.e-12)

    def level(self,x,y):
        rr=((x-self.center[0])**2+(y-self.center[1])**2)/max(self.radius**2,1.e-12)
        # The quadratic cap integrates to zero deviation over the wet disk.
        cap=self.mean_depth*(1.+.78*(1.-self.scale)*(1.-2.*rr))
        return np.where(rr<=1.000001, np.maximum(.00005,cap+self.top(x,y)),0.)

    def deposit(self,p,m,t,h):
        self.impact=(self.impact*self.grams+p*m)/(self.grams+m)
        self.grams+=m
        self.spread(h)
        # The impulse and the incoming enthalpy have the same footprint.
        footprint=np.exp(-((self.x-p[0])**2+(self.y-p[1])**2)/.00014)
        self.v-=footprint*min(.12,.009*m)
        # Advect old liquid as the wet front expands. Distribute the arriving
        # packet over fresh cells first, with remaining influx near impact.
        thick=self.level(self.x,self.y)
        if not np.any(thick):
            thick.flat[np.argmin((self.x-self.center[0])**2+(self.y-self.center[1])**2)]=self.mean_depth
        new_g=thick*(self.grams/thick.sum())
        fresh=np.maximum(new_g-self.cell_g,0.)
        incoming=fresh*min(1.,m/max(fresh.sum(),1.e-12))
        kernel=(new_g-incoming)*footprint
        incoming+=kernel*(max(0.,m-incoming.sum())/max(kernel.sum(),1.e-12))
        incoming=np.minimum(incoming,new_g)
        old_g=np.minimum(self.cell_g,new_g-incoming)
        moved=self.cell_g-old_g
        shared=(np.sum(moved*self.T)+max(0.,m-incoming.sum())*t)/max(1.e-12,moved.sum()+max(0.,m-incoming.sum()))
        energy=old_g*self.T+incoming*t+np.maximum(0.,new_g-old_g-incoming)*shared
        self.T=energy/np.maximum(new_g,1.e-12)
        self.cell_g=new_g

    def splash(self,p,m,t):
        # Substrate temperature never enters a splash as pre-existing soup.
        self.v-=np.exp(-((self.x-p[0])**2+(self.y-p[1])**2)/.00014)*min(.12,.009*m)

    def advance(self,t,h,rng):
        self.spread(h)
        super().step(t,self.mean_depth,0,(0.,0.),0,.05,rng)
        # Heat lost to the bowl and air has already left the bulk node.
        # Retain gradients while matching its mass-weighted thermal balance.
        self.T+=t-np.sum(self.cell_g*self.T)/max(self.grams,1.e-12)
        self.T[self.cell_g<=0.]=0.

    def temperature(self,x,y):
        # Interpolate enthalpy and material separately at the contact line.
        m=self.value(self.cell_g,x,y)
        e=self.value(self.cell_g*self.T,x,y)
        bulk=np.sum(self.cell_g*self.T)/max(self.grams,1.e-12)
        return np.where(m>1.e-12,e/np.maximum(m,1.e-12),bulk)

class Kitchen:
    def __init__(self,miss='',full=False,steps=3):
        if steps not in (3,4,6,12):raise ValueError('rig substeps')
        self.last_driver=None
        self.steps=steps
        self.h=dt
        self.full=full
        self.service_clip=False
        self.miss=miss
        self.rig=Rig()
        self.rng=np.random.default_rng(503)
        self.tick=0
        self.seconds=0
        self.pan=21.
        self.charge=issued.copy()
        self.charge[-1]=0
        self.raw=A([21.,21.,21.,21.,21.,21.,9.,21.,7.,21.])
        self.pot=np.zeros(10)
        self.scoop=self.pot.copy()
        self.reserve=self.pot.copy()
        self.jug=self.pot.copy()
        self.vapor=self.pot.copy()
        self.waste=self.pot.copy()
        self.plate=np.zeros((4,10))
        self.cream=[[] for _ in B]
        self.seeds=[[] for _ in B]
        self.bt=np.zeros(4)+21
        self.br=np.zeros(4)+21
        self.crust=self.br.copy()
        self.yt=self.br.copy()
        self.cup=self.br.copy()
        self.skins=[BowlSurface() for _ in B]
        self.skin=Surface(R)
        self.cloud=[]
        self.spice=[]
        self.fall=[]
        self.wet=0.
        self.serveT=21.
        self.water=self.soft=self.cooked=self.toast=self.aroma=self.shear=self.omega=self.angle=self.boil=self.vaporW=self.watt=self.simmer=0.
        self.seedT=self.resT=self.bulk=self.grain=self.tissue=21.
        self.eburn=self.estock=self.ewarm=self.stock_power_W=0.
        self.stir=self.motor=self.burn=self.warm=self.stockheat=0
        self.action=None
        self.gate=None
        self.drive=None
        self.torque=self.drag=self.torqueWork=0.
        self.summary=[]
        self.captures=[]
        self.bolus=np.zeros(10)
        self.cut=np.ones(768)
        self.rr=np.sqrt(self.rng.random(768))*.097
        self.phi=self.rng.uniform(0,2*pi,768)
        self.layer=self.rng.random(768)
        self.split=0
        self.lost=0.
        self.maxerr=0
        self.hits=0
        self.impulse=0
        self.outflow=0.
        self.transient=0
        self.rms=0.
        self.emit=None
        self.stats=[]
        self.event=''
        self.time0=time.monotonic()
        self.peakDepth=0.
        self.simmering=False
        self.pressure=0.
        self.reaction=home*0
        self.saltMix=0.
        self.oilRadius=0.
        self.jumps=0
        self.aperture={}
        self.support=[]
        self.transfer=[]
        self.flight_impulse=np.zeros((5,3))
        self.last_momentum=np.zeros((5,3))
        self.jet=home*0
        self.draw_depth=0.
        self.draw_g=0.
        self.service_T=[]
        self.request=None
        self.scratch_J=0.

    def T(self,k):
        if k in keys[:9]:return self.raw[keys.index(k)]
        if k=='server':return self.serveT
        if k=='reserve':return self.resT
        if k=='scoop':return self.seedT
        if k.startswith('naan'):return self.crust[int(k[-1])]
        return 21.
    def load(self):
        a=np.zeros(len(keys))
        a[:9]=self.charge[:9]
        a[9:11]=self.reserve.sum(),self.scoop.sum()
        a[13]=self.jug.sum()
        return a
    def depth(self):
        # Stock in the dry packing voids only displaces the skeleton once flooded.
        m=self.pot
        vol=m[2]/.91+m[3]/1.02+m[4]/1.32+m[5]+m[6]/1.03
        bed=(m[3]*2.98+m[4]*1.34)*(1-.69*self.wet)
        return max(vol,bed)*1.e-6/(pi*R**2)
    def immersion(self):
        # The pot inventory excludes all liquid in the ladle. Solve
        # A_pan*H = V_pot + A_outer*clamp(H-z_base,0,rim_height).
        a=self.rig.pos('server')-P
        radius,rim=spec['server'][3:5]
        fraction=((radius+.002)/R)**2
        h=self.depth()
        d=0.
        if norm1(a[:2])+radius+.002<R:
            d=min(rim,max(0.,(h-a[2])/(1.-fraction)))
        return d,h+fraction*d

    def ladle(self,i,a):
        k='server'
        r,rim,_,port=spec[k][3:]
        d,level=self.immersion()
        self.draw_depth=d
        if d<=0.:return
        # A communicating rim fills down to its sill or to ladle capacity.
        # This is an equilibrium constraint, not a second source of liquid.
        load=self.jug.sum()
        capacity_g=capacity(k,0.)*rho[k]
        inside=.0035+load*1.e-6/(rho[k]*pi*r*r)
        head=max(0.,level-a[2]-rim)
        overflow=head*self.pot.sum()/max(self.depth(),1.e-9)
        n=0.
        route='rim'
        if overflow>1.e-8:
            n=max(0.,min(overflow,capacity_g-load,self.pot.sum()-10.))
        elif self.action=='draw' and d>.00035:
            route='intake'
            head=d+.018
            rate=min(198.,.72*pi*port**2*1.e6*sqrt(2*9.81*head))
            n=max(0.,min(.05*rate,self.goal-load,self.pot.sum()-10.,capacity_g-load))
        elif self.action=='meter' and load>self.goal:
            # During withdrawal open the bottom bypass while still in soup.
            # The outside annulus rises as excess returns. Close at the dose.
            route='return'
            head=max(0.,inside-d)
            rate=.72*pi*port**2*1.e6*rho[k]*sqrt(2*9.81*head)
            n=-min(.05*rate,load-self.goal)
        if abs(n)>1.e-9:
            if n>0.:
                take=self.pot*(n/self.pot.sum())
                self.serveT=(self.serveT*load+n*self.bulk)/(load+n)
                self.water*=1.-n/self.pot.sum()
            else:
                take=self.jug*(n/load)
                self.bulk=(self.bulk*self.pot.sum()-n*self.serveT)/(self.pot.sum()-n)
                self.water*=1.-n/self.pot.sum()
                self.skin.splash(a[:2],-n,self.serveT)
            self.jug+=take
            self.pot-=take
            self.draw_g+=n
            self.outflow+=abs(n)
            self.pressure=1028*9.81*head
            d,level=self.immersion()
            self.draw_depth=d
            self.transfer.append(dict(tick=self.tick,source='pot' if n>0. else k,
                receiver=k if n>0. else 'pot',route=route,g=abs(n),submerged_m=d,
                surface_z_m=P[2]+level,rim_z_m=P[2]+a[2]+rim,
                pressure_Pa=self.pressure,ladle_g=self.jug.sum(),pot_g=self.pot.sum(),T_C=self.serveT))
        # The native ladle carries the full internal load and the pan
        # receives the opposite buoyant and port momentum reaction.
        self.reaction[i,2]=9.81*1028*pi*(r+.002)**2*d
        self.reaction[i,2]-=n*.001/.05*sqrt(2*9.81*head)

    def ladle_state(self):
        d,h=self.immersion()
        base=self.rig.pos('server')[2]
        rim=base+spec['server'][4]
        level=P[2]+h
        flooded=bool(d>0 and level>rim)
        internal=base+.0035+self.jug.sum()*1.e-6/(rho['server']*pi*spec['server'][3]**2)
        return dict(immersed_m=d,pan_z_m=level,rim_z_m=rim,flooded=flooded,
                    inside_z_m=level if flooded else internal,contained_g=self.jug.sum(),
                    capacity_g=capacity('server',0.)*rho['server'],reaction_N=self.reaction[13,2])
    def fill(self,i):
        # Interior has a shallow conical foot followed by a flared wall.
        m=self.plate[i]
        v=(m.sum()-m[8]*.17)/1.028*1e-6
        a=.059
        h=((a**3+1.5*v/pi)**(1/3)-a)*2
        return h
    def thermal(self,dtm):
        m=self.pot
        st=self.raw
        power=min(1710.,max(0.,(90-st[5])*467.)) if self.stockheat else 0
        self.stock_power_W=power  # current stock gas jet after thermostat, observed by the microphone
        self.estock+=power*dtm
        st[5]+=dtm*(power-1.25*(st[5]-21))/max(300,4.15*self.charge[5]+110)
        st[6]+=dtm*(21-st[6])/2550
        st[8]+=dtm*(21-st[8])/3810
        self.resT+=dtm*(21-self.resT)/76
        self.watt=self.burn*.79*2200.
        self.eburn+=self.watt*dtm
        p=self.pan
        dry=m[2:7].sum()<.002
        fraction=clamp((m[5]+m[6])/510.)
        spice=m[0]+m[1]
        if spice>0 and dry:
            h=(p-self.seedT)*1.54*spice/4.6
            self.seedT+=dtm*(h/(spice*1.6)-.044*(self.seedT-21))
            speed=max(0,self.seedT-101)
            self.toast+=(1-self.toast)*(1-exp(-speed*.0012*dtm))
            self.aroma+=self.toast*speed*dtm*.0002
        else:h=0
        # Three food nodes + pan heat capacity, capped exchange for small doses
        C=max(0.,m@cp-3.7*m[3]-1.7*m[4])
        potato=3.7*m[3]
        lent=1.7*m[4]
        q=min(C*2,4+135*fraction)*(p-self.bulk) if not dry else 0
        self.pan+=dtm*(self.watt-q-h-2.16*(p-21))/523.
        if not dry and C>0:
            rootQ=min(potato*1.6,C*.75,7+178*fraction)*(self.bulk-self.tissue)
            grainQ=min(lent*1.4,C*.58,3+36*fraction)*(self.bulk-self.grain)
            if potato>0:self.tissue+=dtm*rootQ/potato
            if lent>0:self.grain+=dtm*grainQ/lent
            steam=min(.020*fraction*clamp((self.bulk-65)/35),m[5]/dtm)
            extra=dtm*(q-rootQ-grainQ-1.75*(self.bulk-21)-steam*2257+self.drag+self.torque*self.omega*.65)
            self.bulk+=extra/C
            self.vaporW=max(0.,(self.bulk-100)*C/dtm) if m[5]>0 else 0.
            remove=min(max(0.,m[5]-self.water),dtm*(steam+self.vaporW/2257))
            if self.vaporW:self.bulk-=max(0.,remove-dtm*steam)*2257/C
            m[5]-=remove
            self.vapor[5]+=remove
            self.boil=self.vaporW/2257.
            self.wet+=dtm*fraction*(1-self.wet)*(.95+.38*self.drag)
            x=clamp((self.grain-54)/43)
            self.water+=(min(1.75*m[4],m[5])-self.water)*(1-exp(-.0047*x*x*dtm))
            self.soft+=(1-self.soft)*(1-exp(-.0055*x*self.water/max(1,1.5*m[4])*dtm))
            self.cooked+=(1-self.cooked)*(1-exp(-.0047*clamp((self.tissue-66)/29)*dtm*fraction))
            if self.simmering and self.bulk>=96:self.simmer+=dtm
            self.oilRadius+=(R-self.oilRadius)*dtm*clamp(m[2]/6)*2.55
        if self.warm:
            # Low power flat griddle. Contact solely while on the rear hot plate.
            for j,z in enumerate(self.rig.x[14:]):
                if (norm1(z[:2]-home[14+j,:2])<.024 and
                    abs(z[2]-home[14+j,2])<.0004 and self.rig.floor_impulse[14+j]>.001):
                    h=max(0.,min(112.,(98-self.crust[j])*4))
                    self.crust[j]+=h*dtm/(.27*bmass[j]*2.55)
                    self.ewarm+=h*dtm
        if self.warm or self.br[0]!=21:
            qq=3.8*(self.crust-self.br)
            self.crust-=dtm*(qq+.38*(self.crust-21))/(.27*bmass*2.55)
            self.br+=dtm*qq/(.73*bmass*2.55)
        if self.plate.sum()>0:
            for j,l in enumerate(self.plate):
                grams=l.sum()
                if grams<1:continue
                heat=3.7*(self.bt[j]-self.cup[j])
                self.cup[j]+=dtm*heat/235.
                dairy=min(1.,l[8]*.24)*(self.bt[j]-self.yt[j])
                if l[8]>0:self.yt[j]+=dtm*dairy/(l[8]*3.8)
                self.bt[j]-=dtm*(heat+dairy+1.3*(self.bt[j]-21))/(grams*3.8)
    def fire(self,k,src,dose,at=None):
        i=keys.index(k)
        if k!=self.drive or k!=self.gate:return 0.
        pos=self.rig.x[i].copy()
        if k in tips:
            pitch=self.rig.pitch[i]
            # Leave only the material which is physically above the inclined rim.
            angle=pitch-repose(k)
            if angle<=0:return 0.
            dose=min(dose,max(0.,src.sum()-capacity(k,angle)*rho[k]))
            pos=self.rig.rim(k)
        elif k=='cream':
            pos[2]-=.0001
        else:raise ValueError(k)
        # Restrict discharge by available charge, hydrostatic head, opening and back pressure.
        r=spec[k][6]
        if k=='server':rate=220.
        elif k=='cream':rate=6.4
        elif k=='reserve':rate=1.05
        elif k=='scoop':rate=5.4
        elif k in ['cumin','chilli','salt','carrot','lentil']:rate=[6.,.83,0,331.,117.,0,0,2.5][i]
        else:
            head=src.sum()*1.e-6/(pi*spec[k][3]**2)
            rate=.69*pi*r*r*1.e6*sqrt(2*9.81*(.016+head))
        n=min(dose,rate*.05,src.sum())
        if n<1.e-9:return 0.
        self.aperture[k]=n
        mix=n*src/src.sum()
        src-=mix
        self.outflow+=n
        # Released packets follow gravity. Integration stagger resolves time within the tick.
        dry=k in ('cumin','chilli','salt','carrot','lentil','reserve','scoop')
        vel=self.rig.v[i].copy()
        if k in tips:
            arm=pos-self.rig.x[i]
            vel+=self.rig.rate[i]*A([-arm[2],0.,arm[0]])
            vel[0]-=.033
        vel[2]-=min(.94,rate*1.e-6/(pi*r*r))
        self.jet[i]-=n*.001/.05*(vel-self.rig.v[i])
        self.transfer.append(dict(tick=self.tick,source=k,lip_m=pos,angle_rad=self.rig.pitch[i],
            velocity=vel.copy(),g=n,T_C=self.T(k),remaining_g=src.sum(),recoil_N=self.jet[i].copy()))
        self.pressure=(rate*.001)*abs(vel[2])
        if dry:
            mult=12 if k!='salt' else 3
        else:mult=6
        for j in range(mult):
            p=pos.copy()
            v=vel.copy()
            if dry:
                p[1]+=self.rng.uniform(-1,1)*min(.018,r)
                p[0]-=self.rng.uniform(.0005,.002)
                v[:2]+=self.rng.normal(0,dict(scoop=.022,reserve=.042,carrot=.073,lentil=.079).get(k,.069),2)
            self.fall.append([k,p,v,mix/mult,self.T(k),.05*j/mult])
        return n
    def land(self,k,p,v,m,t):
        n=m.sum()
        self.impulse+=n*.001*abs(v[2])
        self.hits+=1
        d=norm1(p[:2]-P[:2])
        if d<R:
            self.flight_impulse[0]+=n*.001*v
            C=self.pot@cp-3.7*self.pot[3]-1.7*self.pot[4]
            if k in ('cumin','chilli'):
                self.seedT=(self.seedT*self.pot[:2].sum()+t*n)/(self.pot[:2].sum()+n)
                self.spice.append([p[:2]-P[:2],m.copy(),0.,0.])
            elif k in ('oil','stock','milk','salt'):
                self.bulk=(C*self.bulk+(m@cp)*t)/(C+m@cp)
                self.skin.splash(p[:2]-P[:2],n,t)
            self.pot+=m
            if k in ('carrot','lentil'):self.cloud.append((k,p[:2]-P[:2],n))
        elif norm1(p[:2]-self.rig.pos('reserve')[:2])<.041 and k=='scoop':
            self.resT=(self.resT*self.reserve.sum()+t*n)/(n+self.reserve.sum())
            self.reserve+=m
            self.jet[9]+=n*.001*v/.05
        else:
            i=np.argmin(np.linalg.norm(B[:,:2]-p[:2],axis=1))
            if norm1(p[:2]-B[i,:2])>.059+self.fill(i)*.5:
                self.waste+=m
                return
            self.flight_impulse[1+i]+=n*.001*v
            l=self.plate[i]
            s=p[:2]-B[i,:2]
            if k=='cream':
                self.yt[i]=(self.yt[i]*l[8]+n*t)/(l[8]+n)
                self.cream[i].append([*s,n,t])
            elif k=='reserve':self.seeds[i].append([*s,n,t])
            else:self.bt[i]=(self.bt[i]*l.sum()+n*t)/(l.sum()+n)
            l+=m
            if k=='server':
                self.skins[i].deposit(s,n,t,self.fill(i))
            else:self.skins[i].splash(s,n,t)
    def flight(self):
        keep=[]
        for a in self.fall:
            k,p,v,m,t,delay=a
            h=.05-delay;a[5]=0.
            xy=p[:2]-P[:2]
            if norm1(xy)<R:
                floor=P[2]+max(0.,self.depth()+self.skin.top(*xy))
            elif k=='scoop':floor=self.rig.pos('reserve')[2]+.005
            else:
                i=np.argmin(np.linalg.norm(B[:,:2]-p[:2],axis=1))
                floor=B[i,2]+self.skins[i].level(*(p[:2]-B[i,:2]))
            hit=(v[2]+sqrt(v[2]**2+19.62*max(0.,p[2]-floor)))/9.81
            u=min(h,hit)
            p+=v*u;p[2]-=4.905*u*u;v[2]-=9.81*u
            if h>=hit:self.land(k,p,v,m,t)
            else:keep.append(a)
        self.fall=keep
    def operate(self):
        k=self.drive
        self.reaction[:]=0
        self.drag=0
        spin=0.
        center=np.zeros(2)
        if self.spice and self.pot[2]<.001 and self.toast>0:
            for s in self.spice:
                if s[2]<=0 and self.rng.random()<.0032*self.toast:s[3]=self.rng.uniform(.25,.48);self.jumps+=1
                if s[2] or s[3]:
                    s[2]+=.05*s[3]-.0122625;s[3]-=.4905
                    if s[2]<=0:
                        self.impulse+=s[1].sum()*.001*abs(s[3]);self.hits+=1
                        s[2]=s[3]=0.
        if k:
            i=keys.index(k)
            a=self.rig.x[i]-P
            v=self.rig.v[i]
            gap=self.depth()+self.skin.top(*a[:2])-a[2]
            if norm1(a[:2])+.031<R:
                if k=='scoop' and -.0005<a[2]<.00085 and v[1]>.006 and self.rig.floor_impulse[i]>.00005:
                    keep=[]
                    for s in self.spice:
                        dx,dy=s[0]-a[:2]
                        if (dx/.024)**2+(dy/.029)**2<1 and s[2]<.003 and self.scoop.sum()+s[1].sum()<=2.33:
                            self.pot-=s[1];self.scoop+=s[1]
                            self.impulse+=s[1].sum()*.001*v[1]
                        else:keep.append(s)
                    self.spice=keep
                    self.reaction[i,1]=-.056
                    self.drag=.056*v[1]
                    self.scratch_J+=.05*self.drag
                if k in ('blender','paddle') and gap>.003:
                    area=.0016*clamp(gap/.03)
                    speed=norm1(v)
                    f=-.5*1030*area*v*speed
                    self.reaction[i]=f
                    self.drag=abs(f@v)
                    center=a[:2]
                    spin=clamp(self.drag*18)*np.sign(a[0]*v[1]-a[1]*v[0])*4.8
                    if self.stir:self.saltMix+=(1-self.saltMix)*min(1,.8*speed)
                if k=='server':self.ladle(i,a)
        a=self.rig.pos('blender')-P
        immersed=clamp((self.depth()-a[2]-.008)/.016)*clamp((.079-norm1(a[:2]))/.012)
        # 20 mm rotor, torque balance; pass flux through the shear annulus.
        # Parcels pass the blade after the rotor subcycle. Drag depends
        # on the same entry fraction throughout the twelve velocity updates.
        coefficient=.00000016+.00000046*immersed*(1+.65*self.cut.mean())
        for _ in range(12):
            self.torque=coefficient*self.omega**2
            self.omega+=dt*((.32*max(0.,1-self.omega/1060.) if self.motor else 0.)-self.torque-.00014*self.omega)/.000084
            self.angle+=dt*self.omega
            self.torqueWork+=dt*self.torque*self.omega*immersed
        if self.omega>1 and immersed>0:
            tip=self.omega*.020
            spin+=tip*.61*immersed
            center=a[:2]
            # Pumping number model, return flow around the bell. Each parcel
            # passes from the outside to the blade then out near the free surface.
            flux=.40*(self.omega/(2*pi))*.04**3*immersed
            vol=max(.0001,self.depth()*pi*R**2)
            cycles=.05*flux/vol
            phase=self.layer+cycles*(.87+.26*np.sin(self.phi)**2)
            through=phase>=1
            self.layer=phase%1
            toughness=.12+.88*self.soft*self.cooked
            self.cut[through]*=exp(-max(0.,tip-1.25)*.137*toughness)
            self.shear+=cycles*tip/.0013*.05
            self.rr=.093*np.sqrt(1-self.layer)
            self.split+=int(through.sum())
        self.phi+=.05*(spin+self.skin.w)*.5
        return spin,center
    def error(self):
        m=self.pot+self.plate.sum(0)+self.reserve+self.scoop+self.charge+self.vapor+self.waste+self.jug
        for a in self.fall:m+=a[3]
        m[-1]+=bmass.sum()
        return float(np.abs(issued-m).max())
    def read(self):
        return dict(tick=self.tick,material_s=self.seconds,event=self.event,pan_C=self.pan,bulk_C=self.bulk,seed_C=self.seedT,reserve_C=self.resT,
            root_C=self.tissue,grain_C=self.grain,charge_C=self.raw.copy(),hydrated_g=self.water,swelling=1+self.water/max(1.,self.pot[4]),
            toast=self.toast,jumps=self.jumps,aroma=self.aroma,boil_g_s=self.boil,evaporated_g=self.vapor.copy(),holding_s=self.simmer,
            softened=self.soft,cooked=self.cooked,rotor_rad_s=self.omega,shear=self.shear,passes=self.split,mean_uncut=self.cut.mean(),
            worst_uncut=self.cut.max(),blade_work_J=self.torqueWork,pot_g=self.pot.copy(),jug_g=self.jug.copy(),scoop_g=self.scoop.copy(),
            saved_g=self.reserve.copy(),issued_left_g=self.charge.copy(),bowl_g=self.plate.copy(),soup_C=self.bt.copy(),yogurt_C=self.yt.copy(),
            bread_C=self.br.copy(),bread_surface_C=self.crust.copy(),bread_xyz=self.rig.x[14:].copy(),bread_vel=self.rig.v[14:].copy(),
            waste_g=self.waste.copy(),mass_error_g=self.error(),flow_g=self.outflow,impact_Ns=self.impulse,contacts=self.hits,
            splashes=self.skin.pops,drag_W=self.drag,saltMix=self.saltMix,drive=self.drive,gas_W=self.watt,torque_Nm=self.torque,
            pitch_rad=self.rig.pitch.copy(),w_rad_s=self.rig.rate.copy(),pitch_Nm=self.rig.twist.copy(),
            pitch_J=self.rig.turn_work.copy(),max_pitch_Nm=self.rig.max_twist.copy(),sweep_J=self.scratch_J,
            carrier_kg=self.rig.loaded[:,0].copy(),support_N=self.rig.contact[:,2].copy(),
            gram_load_N=np.r_[self.pot.sum(),self.plate.sum(1)]*.00981,impact_vector_Ns=self.last_momentum.copy(),
            supported=self.rig.native.observation() if self.rig.native else None,
            ladle_C=self.serveT,draw_g=self.draw_g,draw_depth_m=self.draw_depth,ladle=self.ladle_state(),
            wet=[dict(soup_g=f.grams,cell_g=f.cell_g.sum(),radius_m=f.radius,center_m=f.center.copy(),
                      mean_depth_m=f.mean_depth,wet_cells=int(np.count_nonzero(f.cell_g)),
                      surface_C=(f.T*f.cell_g).sum()/max(f.grams,1.e-12)) for f in self.skins],
            stock_power_W=self.stock_power_W,stock_burner=bool(self.stockheat),
            delivered_J=[self.estock,self.eburn,self.ewarm],depth=self.depth(),aperture=self.aperture.copy())
    def step(self,k=None,target=None,factor=1):
        if self.emit:self.emit.start_control(self)
        load=self.load()
        if self.rig.native:self.rig.native.loads(self,load)
        if self.emit:self.emit.before(self)
        self.drive=k
        self.hits=0
        self.impulse=self.outflow=self.pressure=0.
        self.rig.board_impulse.fill(0.)
        self.rig.floor_impulse.fill(0.)
        self.aperture.clear()
        self.rig.board_onset=None
        external=self.reaction+self.jet
        self.jet.fill(0.)
        self.flight_impulse.fill(0.)
        # Integrate the actuator every 16 2/3 ms or faster. The narrow
        # spoon contact and touchdown of a released carrier resolve at
        # 240 Hz. The immersion rotor remains on its own 240 Hz clock.
        sweep=k=='scoop' and self.rig.pos(k)[2]<P[2]+.035
        falling=k is None and np.any(abs(self.rig.v[:,2])>.005)
        sub=12 if sweep or falling or (k is None and self.last_driver) else self.steps
        self.last_driver=k
        self.h=.05/sub
        if self.rig.native:self.rig.native.remaining=sub
        mass=tare+load[:,None]*.001
        for j in range(sub):
            self.rig.step(k,target,mass,external,self.h)
            if self.rig.board_onset is None and self.rig.board_impulse.any():
                self.rig.board_onset=(j+.5)*self.h
        if self.gate and self.to_go>1.e-7:
            i=keys.index(k)
            if i<9:
                src=np.zeros(10);src[i]=self.charge[i]
            else:src={'scoop':self.scoop,'reserve':self.reserve,'server':self.jug}[k]
            self.to_go-=self.fire(k,src,self.to_go)
            if i<9:self.charge[i]=src[i]
        self.flight()
        spin,c=self.operate()
        self.last_momentum=self.flight_impulse.copy()
        if self.jug.sum()>0:self.serveT+=(21-self.serveT)*.05*1.7/(self.jug.sum()*3.8+40)
        for _ in range(factor):self.thermal(.05)
        self.skin.step(self.bulk,self.depth(),spin,c,self.boil,factor*.05,self.rng)
        self.peakDepth=max(self.peakDepth,self.depth())
        for i,l in enumerate(self.plate):
            if l.sum()>0:
                self.skins[i].advance(self.bt[i],self.fill(i),self.rng)
                for dot in self.cream[i]:dot[3]+=(self.bt[i]-dot[3])*.05/57
                for dot in self.seeds[i]:dot[3]+=(self.bt[i]-dot[3])*.05/19
        self.seconds+=factor*.05
        self.tick+=1
        self.maxerr=max(self.maxerr,self.error())
        if self.emit:self.emit.after(self)

    def result(self):
        r=self.rig
        check=dict(boiled=max(s['boil_g_s'] for s in self.summary)>.15,
          tender=self.soft>.94 and self.cooked>.96 and self.simmer>=899.99,
          saved=.44<self.saved.sum()/4.6<.56 and self.saved[0]>1.8 and self.saved[1]>.12,
          smooth=self.cut.max()<.04 and self.split>2304,
          four=bool(np.all(self.plate.sum(1)>392.) and self.plate[:,8].min()>14.95 and self.plate[:,0].min()>.43),
          bread=bool(np.linalg.norm(r.x[14:]-board,axis=1).max()<.004 and abs(r.v[14:]).max()<.02 and self.br.min()>37.),
          balance=self.maxerr<.00001 and self.waste.sum()<.1,
          clearance=r.low>-.0005 and self.peakDepth<.125,
          force=bool(np.all(r.peak<=r.limit[:,0]+1.e-7)))
        return dict(case=self.miss or 'positive',check=check,ticks=self.tick,elapsed=time.monotonic()-self.time0,material_s=self.seconds,
          deposits=self.transfer,parking=self.support,ladle_arrivals_C=self.service_T,torque_limits_Nm=pitch_limit,
          peak_speed=r.high,under_floor=r.low,peakDepth=self.peakDepth,peak_N=r.peak,limits_N=r.limit[:,0],work_J=r.work,reserve=self.saved,
          raw_g=issued,keys=keys,lots=S,naan_g=bmass,windows=self.captures,final=self.read(),timeline=self.summary)
