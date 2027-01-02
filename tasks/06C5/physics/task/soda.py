"""06C5. Reduced continuum, SI, forces at 200 Hz, commands at 20 Hz."""
import math, json, time
from pathlib import Path
import numpy as np
from math import sin,cos,pi,exp,sqrt
A=np.array
ROOT=Path(__file__).resolve().parents[1]
G={k:v['total_g'] for k,v in json.loads((ROOT/'amounts.json').read_text())['lots'].items()}
DRY=['white_flour','wholemeal_flour','porridge_oats','bicarbonate','salt']
MIX=DRY+['butter','buttermilk']
# Keep all sweeps in front of Mantel handles (y=.222) and east/west pulls (.356).
B=A([-1.844,.196,.929])
BOARD=A([-1.441,.224,.940])
TRAY=A([-.94,.084,.920])
IN=A([0.,.316,.482])
OUT=A([.962,.084,.92])
RACK=A([1.454,.187,.962])
PARK=RACK+A([0.,-.72,.23])
SERVE=A([2.106,.223,.944])
PLATE=A([1.802,.224,.952])
PAT=PLATE+A([.052,.072,.007])
NOSE=.014
CORNER=A([-1.2368,.256])
PAD_X,PAD_Y=.019,.0105
PAD_AREA=4*PAD_X*PAD_Y
FAT_DENSITY=915000. # g/m3
def fat_height(g):return g/(FAT_DENSITY*PAD_AREA)
CUTS=(-.059,-.035,-.011)
PIECES=('heel','plain','slice')
LOWER=PLATE+A([-.005,.006,0])
UPPER=PLATE+A([.001,.029,CUTS[1]-CUTS[0]])
# Net radius, kg/m^3 and shutter radius (zero for the open pitcher).
CUPS={
'white_flour':(-2.191,.168,.049,545,.022),
'wholemeal_flour':(-2.322,.171,.052,565,.023),
'porridge_oats':(-2.198,.289,.046,355,.021),
'bicarbonate':(-2.058,.153,.021,920,.009),
'salt':(-2.052,.301,.022,1200,.010),
'butter':(-2.061,.224,.032,915,.022),
'buttermilk':(-2.324,.298,.051,1030,0.),
'dusting_flour':(-1.645,.179,.024,545,.012)}
MILK_R=CUPS['buttermilk'][2]
LIP=.086
MX=np.linspace(-MILK_R,MILK_R,161)
AREA=np.sqrt(np.maximum(0,MILK_R**2-MX**2))
AREA*=pi*MILK_R**2/AREA.sum()
def lip(a):
    return A([MILK_R*cos(a)+LIP*sin(a),0.,LIP*cos(a)-MILK_R*sin(a)])
def milk_angle(u):
    return .30*ease(u*6)+1.62*ease((u-.10)/.86)
def milk_goal(u):
    a=milk_angle(u)
    return B+vec(-.043+.025*sin(3*pi*u),.015*cos(4*pi*u),.225-.060*ease(u*2))-lip(a)
TABLE=.92
def unit(x):return min(1.,max(0.,x))
def norm(v):return sqrt(v@v)
def limit(v,cap):return v*min(1.,cap/max(1.e-10,norm(v)))
def blend(a,b,f):return a+(b-a)*unit(f)
def ease(t):
    t=unit(t)
    return t*t*(3-2*t)
def conv(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def dump(x):return json.dumps(x,default=conv,allow_nan=False,separators=(',',':'))

class Drive:
    """Guided translation and optional hinge. Targets are spring anchors only."""
    def __init__(self,p,kg):
        self.x=A(p,float);self.v=np.zeros(3);self.m=kg
        self.a=self.w=self.work=self.peak=self.hit=self.support=self.tau=0.
        self.f=np.zeros(3);self.hit_sub=None
    def force(self,goal,cap,speed=1.75):
        if goal is None:return np.zeros(3)
        return limit(self.m*(56*(limit((goal-self.x)*25,speed)-self.v)+9.81*Z),cap)
    def step(self,h,goal=None,floor=None,angle=0.,cap=36.,reaction=0.,speed=1.75):
        m=self.m
        ext=self.force(goal,cap,speed)
        self.f=ext;self.peak=max(self.peak,norm(ext))
        self.v+=(ext+reaction)*(h/m);self.v[2]-=9.81*h
        self.x+=self.v*h
        self.support=0.
        if callable(floor):floor=floor(self,h)
        if floor is not None and self.x[2]<=floor:
            impulse=max(0.,-self.v[2])*m
            excess=max(0.,impulse-m*9.81*h-max(0.,-reaction[2]*h if isinstance(reaction,np.ndarray) else 0.))
            self.hit=max(self.hit,excess)
            self.support=impulse/h
            self.x[2]=floor; self.v[2]=max(0.,self.v[2])
            self.v[:2]-=limit(self.v[:2],.48*impulse/m)
        I=m*.0042
        self.tau=max(-1.6,min(1.6,I*(510*(angle-self.a)-43*self.w))) if goal is not None else 0.
        self.w+=self.tau*h/I;self.a+=self.w*h
        self.work+=h*(ext@self.v+self.tau*self.w)
    def obs(self):
        return dict(x=self.x,v=self.v,angle=self.a,omega=self.w,N=self.f,Nm=self.tau,support_N=self.support,
                    kg=self.m,peak_N=self.peak,work_J=self.work,excess_Ns=self.hit,impact_sub=self.hit_sub)

class Heat:
    """Five effective parallel conduction paths, coupled radially. Water in grams.
    Columns: heart, middle, outer rind, score and shoulder. Nodes bottom to skin.
    Initial water includes grain moisture. Finite volume capacity in J/K."""
    weights=A([.18,.32,.18,.12,.20])
    def __init__(self):
        self.mass=self.weights[:,None]*A([.054,.20,.465,.22,.061])*sum(G[n] for n in MIX)
        self.T=np.full((5,5),19.)
        self.water=self.mass*.452
        self.set=np.zeros_like(self.T)
        self.brown=np.zeros_like(self.T)
        self.gas=self.loss=self.inJ=self.co2=self.hot=self.cool=self.crack=0.
        self.rack=self.tray=self.air=self.linen=21.
        self.q=self.steam=0.
    def evolve(self,h,oven,inside,ontray,rack,cover,score,hydrated):
        # Thermostat air control, steel sheet, dough, rack and towel have distinct capacities.
        T=self.T;wt=self.weights
        self.tray+=h*((oven if inside else 21)-self.tray)*(1/32 if inside else 1/110)
        self.rack+=h*(21-self.rack)/260
        # edge transport and exposed score walls shorten the central heat path
        path=A([.90,1.,1.38,1.+.89*score,1.14])
        k=wt[:,None]*A([3.2,3.85,3.8,3.0])*path[:,None]*(1+.15*self.gas)
        j=k*(.43+.57*np.minimum(1,np.minimum(self.water[:,:-1]/self.mass[:,:-1],self.water[:,1:]/self.mass[:,1:])*3.5))*np.diff(T,axis=1)
        flow=np.zeros_like(T);flow[:,:-1]+=j;flow[:,1:]-=j
        lateral=np.diff(T,axis=0)*.069
        flow[:-1]+=lateral;flow[1:]-=lateral
        lower=self.tray if ontray else (self.rack if rack else 21.)
        base=wt*(3.1 if ontray else (.76 if rack else .42))*(lower-T[:,0])
        if ontray:self.tray-=h*base.sum()/453
        if rack:self.rack-=h*base.sum()/228
        upper=oven if inside else (self.linen if cover else 21.)
        skin=wt*(1.95 if inside else (1.2 if cover else .93))*(upper-T[:,4])
        if cover:self.linen+=h*((21-self.linen)*2.2-skin.sum())/174
        flow[:,0]+=base;flow[:,4]+=skin
        side=(upper-T[2,1:4])*(.089 if inside else .075)
        flow[2,1:4]+=side
        self.q=flow.sum();self.inJ+=h*self.q
        # Moisture transport and latent heat. Small capillary flux to dry edges.
        m=self.water;frac=m/self.mass
        dm=np.diff(frac,axis=1)*wt[:,None]*.038*h
        m[:,:-1]+=dm;m[:,1:]-=dm
        capacity=(self.mass*.548*1.62+m*4.18)
        T+=h*flow/capacity
        surface=np.zeros_like(T);surface[:,[0,4]]=1.;surface[2,1:4]=.55
        evap=np.minimum(m*.96, np.maximum(T-99.,0.)*capacity/2260+
            h*surface*self.mass*.000105*np.maximum(T-42.,0.)/58*(.18 if cover else 1.))
        m-=evap;T-=evap*2260/capacity
        self.loss+=evap.sum();self.steam=evap.sum()/h
        self.set+=(1-self.set)*(-np.expm1(-h*np.maximum(T-61,0)*.00085))*hydrated
        self.brown+=(1-self.brown)*(-np.expm1(-h*np.maximum(T-117.,0)*.000044*np.maximum(1-frac*4,0)))
        reaction=hydrated*unit((T[:,2].mean()-24)/41)
        self.gas+=(.1+.9*unit((T[:,2].mean()-52)/35)-self.gas)*(-math.expm1(-h*.0064*reaction))
        self.co2=G['bicarbonate']*44/84*.68*self.gas
        strain=max(0,self.gas-.17-.08*self.set[:,4].mean())
        self.crack+=(1-self.crack)*(-math.expm1(-h*strain*.008*score))
    def report(self):
        return dict(C=self.T,dispersed_fat_C=self.T,set=self.set,water_g=self.water,brown=self.brown,gas=self.gas,
            fracture=self.crack,steam_g=self.loss,escaped_CO2_g=self.co2,heat_J=self.inJ,heat_W=self.q,
            tray_C=self.tray,rack_C=self.rack,cloth_C=self.linen,oven_C=self.air,
            bake_integrated_s=self.hot,cool_integrated_s=self.cool)


Z=A([0.,0.,1.])
def vec(x=0,y=0,z=0):return A([x,y,z],float)
def path(p,points,u):
    i=min(int(u*len(points)),len(points)-1)
    return blend(p if not i else points[i-1],points[i],ease(u*len(points)-i))

# All rows have a finite horizon. Only the two unattended segments can be compressed.


class Batch:
    def __init__(self,case='bread',short=True):
        self.case=case;self.short=short
        self.heat=Heat()
        self.stock=dict(G);self.added={n:0. for n in G}
        self.fall=[];self.dust=[];self.flour_board=[];self.rng=np.random.default_rng(605)
        self.drive={k:Drive(vec(x,y,.92),.125+G[k]/1000) for k,(x,y,*_) in CUPS.items()}
        self.drive.update(loaf=Drive(B,.001),tray=Drive(TRAY,.510),cloth=Drive(PARK,.13),
              tableknife=Drive(B+Z*.218,.088),lame=Drive(TRAY+Z*.211,.097),fingertips=Drive(B+Z*.223,.17),
              knuckle=Drive(OUT+vec(0,-.216,.155),.145),saw=Drive(SERVE+Z*.19,.17),
              spreader=Drive(PAT+Z*.183,.082))
        self.work={};self.tick=0;self.miss=[];self.groove=np.zeros((2,81));self.kerf=[0.]*len(CUTS)
        self.hollow=False;self.tap=None;self.closed=0.;self.dial=0.;self.loose=False
        self.flow=self.hyd=self.bind=self.dry=self.rub=self.shape=self.flour=self.loaded=self.adhere=0.
        self.vapour=0.;self.cover=False;self.gripped=False
        self.in_bowl=True;self.ontray=False;self.onrack=False;self.inside=False
        self.film=np.zeros((45,115));self.soak=np.zeros_like(self.film)
        self.cream_T=np.full_like(self.film,19.)
        self.lip_flow=0.;self.jug_head=0.;self.held_g=G['buttermilk']
        self.slice_map=None;self.spring=0.;self.bracket=True
        self.min_corner=None;self.touch=None;self.pad=None
        self.drive['cloth'].support=.13*9.81
        self.drive['tray'].support=.510*9.81
        self.uv=np.meshgrid(np.linspace(-.092,.092,115),np.linspace(.001,.065,45))
        self.contact='';self.load=self.friction=self.power=0.;self.stage='reset';self.active='';self.wetC=14.
        self.start=None;self.heat0=0;self.fracture=0.
        self.frac=[0.]*len(CUTS);self.cuts=[];self.exit=False;self.oven_angle=0.;self.last_goal=None
        self.events=[]
        self.sections={};self.cache={};self.pad_load=0.;self.press=None
    @property
    def score(self):return float(np.minimum(1,self.groove/.021).mean())
    @property
    def mass(self):return sum(self.added[n] for n in MIX)+self.adhere-self.heat.loss-self.heat.co2
    @property
    def radius(self):return .118-.033*self.bind+.015*self.shape+.006*self.heat.gas
    @property
    def height(self):
        volume=sum(self.added[k]/CUPS[k][3] for k in MIX)*.001
        volume*=1-.42*self.hyd
        return volume*(1+.686*self.heat.gas)/(pi*self.radius**2*.756)
    @property
    def ready(self):
        h=self.heat
        return min(h.T[:,2])>=93 and min(h.set[:,2])>.92 and h.brown[:,0].mean()>.29
    def flag(self,msg):
        if msg not in self.miss:self.miss.append(msg)
    def contact_work(self,pair,f,speed,h):
        self.load=max(self.load,f);self.friction=max(self.friction,abs(speed))
        self.contact=pair
        j=abs(speed)*f*h;self.power+=j/.05
        self.work[pair]=self.work.get(pair,0.)+j
        return j
    def pour_milk(self,d,h):
        # Integrate wetted sections below the low rim in the rotating vessel.
        # Free discharge from the excess head over the lip, then drain when inverted.
        a=d.a;g=self.stock['buttermilk']
        height=np.clip(LIP-.004-(MILK_R-MX)*math.tan(max(0.,a)),0.,LIP-.004) if a<pi/2 else MX*0
        self.held_g=float(1.03e6*(AREA@height))
        excess=max(0.,g-self.held_g)
        head=excess/(1.03e6*pi*MILK_R**2)
        self.jug_head=head
        v=sqrt(19.62*head)
        q=min(excess,1.03e6*h*.69*.060*head*v)
        if a>pi/2:q=min(g,max(q,h*1.03e6*.002*sqrt(19.62*(head+.006)*(-cos(a)))))
        if q<=0:return
        self.lip_flow+=q/.05
        self.stock['buttermilk']-=q;d.m-=q*.001
        P=lip(a)
        vel=d.v+d.w*vec(P[2],0,-P[0])+vec(.24*v*sin(a),0,-.22*v)
        self.fall.append(['buttermilk',q,d.x+P,vel])
    def pour(self,n,d,h):
        x,y,r,rho,bore=CUPS[n];g=self.stock[n]
        head=g*.001/(pi*r*r*rho)
        rate=.69*pi*bore**2*sqrt(19.62*max(.006,head))*rho*1000
        q=min(max(0.,g-(4. if self.stage=="board_dust" else 0.)),rate*h)
        if q<=0:return
        self.stock[n]-=q;d.m-=q*.001
        w=self.rng.uniform(-1,1,2)*bore*.65
        self.fall.append([n,q,d.x+vec(*w),d.v*.16+vec(w[0]*5,w[1]*5,-sqrt(19.62*head)*.68)])
    def deposit(self,h):
        keep=[]
        for n,q,p,v in self.fall:
            v[2]-=9.81*h;p+=v*h
            dest=(BOARD if p[0]<-1.15 else TRAY+.006*Z) if n=='dusting_flour' else B
            z=dest[2]+(0. if n=='dusting_flour' else self.height*max(0.,1.-np.sum((p[:2]-dest[:2])**2)/self.radius**2)**.31)
            if p[2]>z:keep.append([n,q,p,v]);continue
            if norm(p[:2]-dest[:2])>.128:self.flag('spillage '+n)
            self.added[n]+=q;self.flow+=q/.05
            if n=='dusting_flour':(self.dust if p[0]>-1.15 else self.flour_board).append((p[0],p[1],q))
            self.contact_work(n+'/bed',q*.001*abs(v[2])/h,abs(v[2])*.5,h)
        self.fall=keep
    def score_step(self,d,i,h):
        x=d.x-self.drive['tray'].x-.006*Z
        r=norm(x[:2]);a=x[i]
        H=self.height*max(0.,1-(r/self.radius)**2)**.31
        penetration=max(0.,H-x[2])
        load=min(7.,penetration*70)
        if load>0 and r<self.radius:
            j=self.contact_work('edge/dough',load,abs(d.v[i]),h)
            strip=abs(np.linspace(-.1,.1,81)-a)<.008
            self.groove[i,strip]=np.minimum(np.maximum(penetration,self.groove[i,strip]),
                 self.groove[i,strip]+j/.73)
        return Z*load
    def cut_step(self,d,i,h):
        y=CUTS[i];rel=d.x-self.drive['loaf'].x
        if abs(rel[1]-y)>.003 or i<len(self.cuts):return 0.
        high=self.height*max(0,1-(y/self.radius)**2)**.29
        depth=self.kerf[i]
        f=min(10.,max(0,high-rel[2]-depth)*1500)
        if f>0.:
            shear=abs(d.v[0])
            j=self.contact_work('serrations/crumb',f,shear,h)
            self.kerf[i]=min(high,depth+j/(24+15*self.heat.set[:,2].mean()))
            self.fracture+=self.kerf[i]-depth
            if self.kerf[i]>=high-.00015 and rel[2]<.0018:
                if self.heat.hot<1949.99:self.flag('premature division')
                if self.heat.cool<299.99:self.flag('cut before covered rest')
                self.cuts.append(y)
                q=np.linspace(-1,1,1441)
                weights=(1-q*q)**.81
                a=-1 if not i else self.cuts[i-1]/self.radius
                self.frac[i]=weights[(q>=a)&(q<y/self.radius)].sum()/weights.sum()
                self.drive[PIECES[i]]=Drive(self.drive['loaf'].x+vec(0,CUTS[i-1] if i else 0,0),self.mass*.001*self.frac[i])
                self.events.append([self.tick,'new cut surface',y,self.frac[i]])
        return Z*f
    def map_slice(self):
        # Same material nodes as the native cut mesh. Store true surface areas
        # projected on the plane of the slice, including the irregular shoulder.
        from surface import cut_face
        x,v,zz,region,pores,skin,_,relief=cut_face(self,CUTS[-1])
        area=np.abs(np.gradient(x,axis=1)*np.gradient(v,axis=0))
        self.cell_mass_per_m=np.maximum(area,1.e-10)*FAT_DENSITY
        self.uv=(x,v)
        self.heat_cell=(region*5+np.rint(4*zz).astype(int)).ravel()
        self.film=np.zeros_like(x)
        self.cream_T=np.full_like(x,19.)
        self.soak=np.zeros_like(x)
        self.face_depth=CUTS[-1]-CUTS[-2]-relief
        self.slice_map=(skin>.04,pores,region,np.rint(4*zz).astype(int))

    def butter(self,d,h):
        # Called on the free substep, before the unilateral support impulse.
        # The pickup cleaves the pat horizontally. Picked and remaining layers
        # share a moving interface, and their total height stays constant.
        loaded=fat_height(self.loaded)
        speed=norm(d.v[:2])
        force=max(0.,-d.v[2])*d.m/h
        self.pad=None
        if abs(d.x[0]-PAT[0])<PAD_X and abs(d.x[1]-PAT[1])<PAD_Y:
            seat=PAT[2]+fat_height(self.stock['serving_butter'])+loaded
            if d.x[2]<=seat and self.stage=='scoop' and self.stock['serving_butter']>0:
                j=self.contact_work('blade/pat',force,speed,h)
                q=min(self.stock['serving_butter'],j*1650.)
                self.stock['serving_butter']-=q
                self.loaded+=q
            self.pad=dict(face='pat',seat_m=seat,normal_N=force if d.x[2]<=seat else 0.)
            return seat
        piece=self.drive.get('slice')
        if piece is None or abs(piece.a-pi/2)>.001:return TABLE
        x,y,z=d.x-piece.x
        if z>loaded+.05 or abs(y+.032)>.055:return TABLE
        if self.slice_map is None:self.map_slice()
        u,v=self.uv
        mask=self.slice_map[0]
        hit=mask & (abs(u-x)<=PAD_X) & (abs(v+y)<=PAD_Y)
        if not hit.any():return TABLE
        # Contact plane for a rigid flat pad over a yielding incompressible
        # film. A high point in the crumb or trapped butter can carry the load.
        column=self.cell_mass_per_m[hit]
        base=piece.x[2]+self.face_depth[hit]
        old=self.film[hit]
        top=base+old/column
        first=top.max()+loaded
        if d.x[2]>first:return TABLE
        weight=column.sum()
        high=base.max()
        mean=base@column/weight
        plane=max(high,mean+old.sum()/weight)
        stop=plane+loaded
        # If still above the solid stop, squeeze only excess butter downward.
        # No new material crosses from the blade until pressure and slip coexist.
        g=0.
        if d.x[2]<=stop and force>0.:
            j=self.contact_work('blade/butter/crumb',force,speed,h)
            g=min(self.loaded,27.*j,(stop-d.x[2])*FAT_DENSITY*PAD_AREA)
            self.loaded-=g
            self.added['serving_butter']+=g
            plane=max(high,mean+(old.sum()+g)/weight)
            stop=plane+fat_height(self.loaded)
        plane=max(stop,d.x[2])-fat_height(self.loaded)
        capacity=np.maximum(0.,plane-base)*column
        stay=np.minimum(old,capacity)
        surplus=old-stay
        moved=surplus.sum()+g
        if moved>0:
            room=capacity-stay
            fill=room*(moved/max(1.e-16,room.sum()))
            updated=stay+fill
            prev=self.cream_T[hit]
            blend_C=(surplus@prev+19.*g)/moved
            self.cream_T[hit]=np.divide(stay*prev+fill*blend_C,updated,
                                     out=prev.copy(),where=updated>0.)
            self.film[hit]=updated
        actual=(base+self.film[hit]/column).max()
        self.pad=dict(face='slice',crumb_high_m=high,film_or_crumb_m=actual,
                      contact_gap_m=plane-actual,loaded_thickness_m=fat_height(self.loaded),
                      transferred_g=g,patch_cells=int(hit.sum()))
        return stop

    def begin(self,row):
        name,count,who,route,angle,window=row
        self.active=who;self.stage=name;self.start=self.drive[who].x.copy() if who in self.drive else None
        if name.startswith('approach'):
            # Bind the anatomical section on the still-intact parent just before
            # the saw approaches. Both children use this material coordinate set.
            from surface import prepare_section
            prepare_section(self,CUTS[int(name[-1])])
        if name=='bake':
            if not self.inside or not self.ontray:self.flag('failed placement')
            if self.heat.air<190:self.flag('not preheated')
            if self.score<.67:self.flag('unscored')
        if name=='reopen':
            if not self.ready:self.flag('dense centre or pale base')
            self.at_bake=self.heat.T.copy()
        if name=='lift' and not self.ontray:self.flag('lost loaf')
        if name=='cool' and not self.cover:self.flag('not covered')
        if name=='uncover':self.before_uncover=self.heat.T.copy()
        if name=='turnout' and self.bind<.87:self.flag('loose dough')
        if name=='to_tray' and abs(self.radius-.100)>.003:self.flag('bad round')
        if name in ('turnout','to_tray','lift','to_board'):
            self.gripped=self.mass>920 and self.bind>.87 and self.drive['loaf'].support>0
            if not self.gripped:self.flag('missed lift '+name)
        if name in ('settle_board','seat_loaf','cover','rest'):self.gripped=False
        if name=='release':
            if len(self.cuts)!=len(CUTS):self.flag('incomplete slice')
            if self.added['serving_butter']<9.999:self.flag('insufficient spread')
            if not self.hollow:self.flag('no hollow tap')
        self.events.append((self.tick,name))
    def hinges(self):
        st=self.stage
        return (69 if st in ('open','load','reopen','remove') else 0,
                0 if st in ('reset','reopen','remove','shut','lift','turn','tap','right','rack','cover','cool',
                            'uncover','to_board','rest') or hasattr(self,'at_bake') else (18 if self.case=='cold' else 71))
    def step(self,row,it,native=None,*,bowl_only=False):
        name,count,who,route,angle,window=row
        if bowl_only and (native is not None or (name,who) not in (
                ('reset',''),('knife_mix','tableknife'),('gather','fingertips'))):
            raise RuntimeError('Cannot separate the appliance from this action')
        if not it:self.begin(row)
        dt=.05;h=.005
        self.load=self.power=self.friction=self.flow=self.fracture=self.lip_flow=0.;self.contact=''
        for d in self.drive.values():d.hit=0.;d.hit_sub=None
        lo=self.drive['loaf'];tr=self.drive['tray'];cloth=self.drive['cloth'];H=self.heat
        # Absorb from the previous film before the new mechanical contact solve.
        if self.film.sum()>0:
            _,pores,region,band=self.slice_map
            # Thin butter equilibrates faster. Draw sensible heat from local crumb.
            gain=(H.T[region,band]-self.cream_T)*(-np.expm1(-dt/(.85+245*self.film/self.cell_mass_per_m*(FAT_DENSITY*(.184/114)*(.064/44)))))
            self.cream_T+=gain
            J=np.bincount(self.heat_cell,weights=(self.film*gain*2.1).ravel(),minlength=25).reshape(H.T.shape)
            H.T-=J/(H.mass*.548*1.62+H.water*4.18)
            transfer=self.film*(-np.expm1(-dt*.085*(.62+1.9*pores)*np.clip((self.cream_T-26)/42,0,1)))
            self.film-=transfer;self.soak+=transfer
        door,dial=self.hinges()
        if native is None and not bowl_only:
            self.oven_angle+=max(-5,min(5,door-self.oven_angle))
            self.dial+=max(-8,min(8,dial-self.dial))
        elif who=='tray':
            # Only the carrier can touch the door. It needs live clearance
            # before the very first force substep. Other drives are independent
            # of the two appliance hinges until the heat balance below.
            self.oven_angle,self.dial=native(door,dial)
        self.touch=self.pad=None
        self.press=None
        for k in range(10):
            self.spring=0.
            tap_reaction=0.
            u=(it+(k+1)*.1)/count
            d=self.drive.get(who)
            goal=None if not d else (route(u) if callable(route) else path(self.start,route,u))
            if self.case=='blunt' and who=='lame':goal=goal+.10*Z
            if who in CUPS:
                target_angle=milk_angle(u) if name=='pour_buttermilk' else 0.
                d.step(h,goal,.92,target_angle,cap=18.)
                if who=='buttermilk':self.pour_milk(d,h)
                elif name.startswith('pour') or name=='board_dust':self.pour(who,d,h)
            if self.fall:self.deposit(h)
            if who in ('fingertips','tableknife','lame','saw','knuckle','spreader'):
                floor=.92;rev=0.
                if who in ('fingertips','tableknife'):
                    floor=lo.x[2]+.001
                    x=d.x-lo.x;r=norm(x[:2])
                    overlap=self.height*max(0.,1.-(r/self.radius)**2)**.31-x[2]
                    if overlap>0 and name in ('combine','rub','knife_mix','gather','shape'):
                        f=min(2.3 if self.added['buttermilk']>0 else 5.,overlap*235)
                        j=self.contact_work(name,f,norm(d.v[:2]),h)
                        rev=Z*f
                        self.press=dict(relative_m=x.copy(),compression_m=overlap,normal_N=f,sub=k,
                                        tip_count=3 if who=='fingertips' else 1)
                        if name=='combine':self.dry+=j*1.12*(1-self.dry)
                        if name=='rub':self.rub+=j*1.08*(1-self.rub)*self.dry
                        if name=='knife_mix':self.hyd+=j*1.36*(1-self.hyd)*self.rub*(self.added['buttermilk']/515)
                        if name=='gather':self.bind+=j*2.1*(1-self.bind)*self.hyd
                        if name=='shape':self.shape+=j*3.85*(1-self.shape)*self.bind
                if who=='lame' and name.startswith('score'):rev=self.score_step(d,int(name[-1]),h)
                if who=='saw':
                    floor=lo.x[2]
                    if name.startswith('cut'):rev=self.cut_step(d,int(name[-1]),h)
                if who=='knuckle':
                    normal=vec(0,sin(lo.a),-cos(lo.a))
                    # Inelastic collision of the round nose with the flat centre of
                    # the sole. Predict both free velocities, then share the impulse.
                    gap=(d.x-lo.x)@normal-NOSE
                    rel=d.v-lo.v+h*(d.force(goal,18.)/d.m-lo.force(OUT+Z*.182,26.)/lo.m)
                    closing=-rel@normal
                    if gap<h*closing and norm(d.x-lo.x)<.09:
                        speed=max(0.,closing)
                        f=min(27.,(h*closing-gap)/(h*h*(1/d.m+1/lo.m)))
                        rev=normal*f
                        tap_reaction=-rev
                        self.contact_work('knuckle/base',f,speed,h)
                        if speed>.15 and self.tap is None:
                            q=1.5+min(H.set[:,2])*H.gas*H.brown[:,0].mean()*47
                            hz=98+H.set[:,2].mean()*H.gas*113
                            self.tap=dict(tick=self.tick,sub=k,speed=speed,impulse_Ns=f*h,Q=q,Hz=hz,
                                base_C=H.T[:,0].mean(),set=min(H.set[:,2]),rack=self.onrack)
                            self.hollow=self.ready and q>18 and not self.onrack and H.hot>=1949.99
                            if not self.hollow:self.flag('no hollow tap')
                if who=='spreader':
                    floor=self.butter
                d.step(h,goal,floor,cap=8. if who not in ('saw','knuckle') else 18.,reaction=rev)
                if who=='spreader':
                    d.m=.082+.001*self.loaded
                    if self.pad is not None and self.pad.get('face')=='slice':
                        self.spring=d.support
                        self.pad.update(normal_N=d.support,blade_z_m=d.x[2],
                                        loaded_bottom_m=d.x[2]-fat_height(self.loaded))
            self.bracket=norm(cloth.x[:2]-PARK[:2])<.042
            dz=self.height if norm(cloth.x[:2]-RACK[:2])<.12 else 0
            floor=PARK[2] if self.bracket else RACK[2]+dz
            cloth.step(h,goal if who=='cloth' else None,floor,cap=6.)
            self.cover=self.onrack and norm(cloth.x[:2]-RACK[:2])<.06 and cloth.x[2]-RACK[2]<self.height+.003
            residue=sum(p[2] for p in self.dust)-self.adhere
            tr.m=.510+.001*(residue+(self.mass if self.ontray else 0.))
            if who=='tray':
                if abs(tr.x[0])<.50 and -.52<tr.x[1]<.17 and tr.x[2]<.8 and self.oven_angle<60:
                    self.flag('door blocked');goal=tr.x.copy()
                floor=.482 if tr.x[1]>.096 and abs(tr.x[0])<.5 else (.92 if abs(tr.x[0])>.65 and tr.x[1]>.0 else 0)
                tr.step(h,goal,floor,cap=39)
            else:
                tr.step(h,None,.482 if abs(tr.x[0])<.5 and tr.x[1]>.10 else .92)
            self.inside=norm(tr.x-IN)<.015
            if self.mass>0:
                lo.m=self.mass*.001*max(0,1-sum(self.frac))
                t=tr.x+Z*.006
                on=lambda p,r:norm(lo.x[:2]-p[:2])<r
                floor=B[2] if on(B,.15) else (BOARD[2] if on(BOARD,.16) else (t[2] if on(t,.13) else (RACK[2] if on(RACK,.16) else (SERVE[2] if on(SERVE,.29) else .92))))
                if name=='rack' and self.gripped and lo.x[2]-RACK[2]<.010 and on(RACK,.03):
                    self.gripped=False
                clamp=who=='loaf' and self.gripped
                # Loaded sheet has Coulomb stiction, locked only while loaded and below limit.
                if who=='tray' and self.ontray:
                    required=(tr.v-lo.v)/h+vec(0,0,9.81)
                    if norm(required[:2])>.74*max(0,required[2])+.25:self.flag('tray slip')
                    lo.v+=h*(required-9.81*Z);lo.x+=lo.v*h
                    lo.support=lo.m*required[2]
                else:
                    target=goal if clamp else OUT+Z*.182 if name=='tap' and self.gripped else None
                    # The stationary bed transmits the tool normal to its support.
                    if who in ('fingertips','tableknife','lame','saw'):
                        tap_reaction=-rev
                    lo.step(h,target,floor,angle,cap=26.,reaction=tap_reaction)
                if name=='tap':
                    normal=vec(0,sin(lo.a),-cos(lo.a))
                    tip=d.x-normal*NOSE
                    self.touch=dict(tip_m=tip,normal=normal,gap_m=(tip-lo.x)@normal,
                                    radial_m=norm(np.cross(tip-lo.x,normal)),base_N=tap_reaction)
                if name=='to_tray':
                    distance=norm(lo.x[:2]-CORNER)
                    if self.min_corner is None or distance<self.min_corner['center_m']:
                        self.min_corner=dict(tick=self.tick,sub=k,center_m=distance,
                            clearance_m=distance-self.radius,position_m=lo.x.copy())
                self.in_bowl=on(B,.12) and lo.x[2]<B[2]+.115
                self.ontray=on(t,.03) and abs(lo.x[2]-t[2])<.0006
                self.onrack=on(RACK,.045) and abs(lo.x[2]-RACK[2])<.001
                if self.onrack and lo.hit>.001 and lo.hit_sub is None:
                    lo.hit_sub=k
                    self.events.append((self.tick,'rack impact',k,lo.hit))
                if self.ontray:self.adhere+=(sum(p[2] for p in self.dust)*.76-self.adhere)*h*1.8
            for idx in (2,1,0):
                key=PIECES[idx]
                if key not in self.drive:continue
                b=self.drive[key]
                b.m=.001*(self.mass*self.frac[idx]+(self.added['serving_butter'] if key=='slice' else 0))
                onplate=norm(b.x[:2]-PLATE[:2])<.106
                below=self.drive.get('plain')
                stacked=key=='slice' and onplate and below is not None and norm(b.x[:2]-below.x[:2])<.052 and abs(below.a-pi/2)<.02
                floor=(below.x[2]+(CUTS[1]-CUTS[0]) if stacked else PLATE[2] if onplate else SERVE[2])
                downward=self.spring if key=='slice' else (self.drive['slice'].support if key=='plain' and 'slice' in self.drive and norm(self.drive['slice'].x[:2]-b.x[:2])<.052 and onplate else 0.)
                b.step(h,goal if key==who else None,floor,angle if key==who else 0.,cap=8.,reaction=-Z*downward)
                if b.support and key!=who:b.w*=.75
        scale=300/(count*.05) if name in ('bake','cool') else 1.
        # Integrate identical 50 ms assigned ticks in review and continuous modes.
        old=H.loss
        if native is not None or bowl_only:
            if not bowl_only and who!='tray':self.oven_angle,self.dial=native(door,dial)
            from native import integrate
            integrate(self,round(scale),defer_air=bowl_only)
        else:
            # Scalar-control component tests retain the NumPy reference.
            for _ in range(round(scale)):
                inside=self.inside and self.ontray
                oven_target=21+179*unit(self.dial/71)
                H.air+=dt*(min(5.6,(oven_target-H.air)*.13) if oven_target>H.air else (oven_target-H.air)*.008)
                H.air-=dt*.014*unit(self.oven_angle/69)*(H.air-21)
                bake=name=='bake' and inside
                cool=name=='cool' and self.cover
                if bake:H.hot+=dt*6.5
                if cool:H.cool+=dt
                if self.hyd>.01:
                    H.evolve(dt*(6.5 if bake else 1.),H.air,inside,self.ontray,self.onrack,self.cover,self.score,self.hyd)
        self.vapour=(H.loss-old)/(dt*scale)

        if name=='tap' and it==count-1 and not self.tap:self.flag('no underside contact')
        self.tick+=1
    def ledger(self):
        return dict(remaining_g=self.stock,issued_g=G,incorporated_or_deposited_g=self.added,
             falling_g=sum(b[1] for b in self.fall),on_spreader_g=self.loaded,sheet_residue_g=sum(p[2] for p in self.dust)-self.adhere,board_g=sum(p[2] for p in self.flour_board),
             in_pores_g=self.soak.sum(),spread_g=self.film.sum(),loaf_net_g=self.mass,
             heel_g=self.mass*self.frac[0],plain_g=self.mass*self.frac[1],slice_g=self.mass*self.frac[2]+self.soak.sum()+self.film.sum(),
             remainder_g=self.mass*(1-sum(self.frac)),balance_error_g=sum(G.values())-sum(self.stock.values())-
               sum(b[1] for b in self.fall)-self.loaded-self.film.sum()-self.soak.sum()-self.mass-self.heat.loss-self.heat.co2-self.added['dusting_flour']+self.adhere)
    def obs(self):
        return dict(stage=self.stage,tick=self.tick,case=self.case,heater_deg=self.dial,door_deg=self.oven_angle,
           loads={n:d.obs() for n,d in self.drive.items() if n in ['loaf','tray','heel','plain','slice','cloth','buttermilk'] or n==self.active},
           compression=self.press,contact=self.contact,peak_N=self.load,slip_ms=self.friction,contact_W=self.power,contact_J=self.work,
           jug=dict(lip_m=self.drive['buttermilk'].x+lip(self.drive['buttermilk'].a),flow_g_s=self.lip_flow,
                    retention_g=self.held_g,head_m=self.jug_head),cloth_bracket=self.bracket,
           spread_C=np.sum(self.cream_T*self.film)/max(self.film.sum(),1e-12) if self.film.sum() else None,
           g_s=self.flow,lot=self.ledger(),heat=self.heat.report(),dry=self.dry,rub=self.rub,
           hydration=self.hyd,bond=self.bind,shape=self.shape,radius=self.radius,height=self.height,
           tray_contact=self.ontray,rack_contact=self.onrack,covered=self.cover,grip=self.gripped,
           cross=self.score,score_mm=self.groove.max(axis=1)*1000,cut_m=self.kerf,cut_y=self.cuts,
           corner_min=self.min_corner,tapper=self.touch,spreader_patch=self.pad,
           ring=self.tap,hollow=self.hollow,failures=self.miss)
