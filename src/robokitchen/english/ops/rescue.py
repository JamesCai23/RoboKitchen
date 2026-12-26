"""Kitchen 01 actual basin, obstructed strain basket and eight button mushrooms."""
from .motion import *
from .shape import material
from . import strainer_mesh
S='BasketStrainer';C='Colander';W='ScrapReceiver';F=['Button%d'%i for i in range(8)];D=['Pulp%d'%i for i in range(3)]
OUT=np.array([.72,.282,.729]);REC=np.array([1.691,.175,.91]);COL=np.array([1.365,.19,.91])
def spawn(i):
    x,y=((.884,.143),(.973,.105),(1.018,.162),(1.082,.148),
         (.917,.229),(.976,.259),(1.027,.214),(1.084,.270))[i]
    return np.array([x,y,.729])
def dest(i):
    x,y=((-68,9),(-37,57),(-10,8),(20,65),(65,33),(55,-21),(10,-57),(-39,-42))[i]
    return COL+[.001*x,.001*y,.007]
def mushroom(s,n,pos,i):
    obj=body(s,n,pos,.013)
    solid(s,obj,'base',(0,0,.010),(.010,.020),None)
    solid(s,obj,'crown',(0,0,.025),(.021,.017),None)
    ivory=np.array([.885,.752,.618])*(1.-.032*(i%4))
    f.lathe(s,obj,'Stem',0,0,[(.008,0),(.010,.004),(.009,.01),(.011,.019)],tuple(ivory*.81),'rubber')
    f.lathe(s,obj,'Skirt',0,0,[(.011,.017),(.016,.014),(.020,.016),(.022,.019),(.011,.02)],(.272,.142,.083),'patina')
    q=f.circle(48);loops=[];colors=[];rng=np.random.default_rng(234+i)
    for angle in np.linspace(0,math.pi*.5,20):
        pts=q*(.021+.00035*(i%3))*math.cos(angle)
        h=.017+.018*math.sin(angle)+.00052*np.sin(272*pts[:,0])
        loops.append(np.column_stack([pts,h]))
        colors.extend((ivory[None,:]*rng.uniform(.88,1.04,(48,1))).tolist())
    f.skin(s,obj,'Velvet',loops,appearance=None,colours=colors)
class Action:
    complete=True
    limits=['Native 01 jet and depth-averaged free surface. Three loose pulp clumps modulate drain capacity. No added-mass or buoyancy force on solid mushrooms. Colander drains via a gravity-film approximation. Rigid contact bridges the sub-food holes in the sides. At reset, the two rack inserts and press plug are removed to access the mesh basket. Mesh is hydraulically permeable, solid contact uses a coarse-grained 6 mm base.']
    names=[S,C,W,*F,*D]
    def __init__(self,key,b,spec):
        spec.pop('food',None);spec['parking_m']=[-.36,-.90,0.]
        self.initial=None;self.vol=0.;self.prev=set()
    def build(self,s):
        s.GetPrimAtPath('/World/drying_rack').SetActive(False)
        # This reset uses a removable basket instead of the press plug and
        # under-rack. The original scene ships both as render-only geometry
        # 22–35 mm above the actual basin floor. They intersect the food.
        from pxr import UsdPhysics
        sink=s.GetPrimAtPath('/World/basin')
        for child in list(sink.GetChildren()):
            name=child.GetName()
            if not name.startswith(('round_', 'turned_')):continue
            number=int(name.split('_')[-1])
            if 1544<=number<=1552 or 1558<=number<=1610:
                if child.HasAPI(UsdPhysics.CollisionAPI):raise ValueError(name)
                child.SetActive(False)
        # Flush drain flange, no hard ring above the seat.
        f.lathe(s,sink,'DrainFlange',0.,.282,[(.048,-.18099),(.056,-.18095),(.056,-.18067),(.048,-.18075)],STEEL,'alloy',caps=False)
        s.GetPrimAtPath('/World/basin').GetAttribute('plumbing:drainOpen').Set(.03)
        bowl(s,W,REC,None,.078,.067,TEAL)
        strainer=bowl(s,S,OUT+[0.,0.,.001],.09,.049,.031,STEEL)
        s.RemovePrim(strainer.GetPath().AppendChild('shell'))
        f.lathe(s,strainer,'BasketLip',0,0,[(.047,0),(.051,.002),(.052,.008),(.052,.029),
              (.053,.030),(.052,.031),(.049,.031),(.049,.008),(.047,.006)],STEEL,'alloy',caps=False)
        for j in range(-9,10):
            span=math.sqrt(.048**2-(j*.005)**2)*2
            for k in (0,1):
                solid(s,strainer,'grid%d_%d'%(k,j+9),(.005*j,0,.0051) if k else (0,.005*j,.0058),
                      (.0018,span,.0006) if k else (span,.0018,.0006),STEEL,contact=False)
        f.lathe(s,strainer,'MeshEdge',0,0,[(.046,.0054),(.048,.0054),(.048,.0061),(.046,.0061)],STEEL,'alloy',caps=False)
        for i,d in enumerate(D):
            node=body(s,d,OUT+[.021*(i-1),0.,.014],.00085)
            solid(s,node,'core',(0,0,0),(.016,.015,.011),None)
            strainer_mesh.debris(s,node,i)
        col=bowl(s,C,COL+[.128,.14,.001],.277,.114,.066,TEAL)
        strainer_mesh.shell(s,col,TEAL)
        for i,n in enumerate(F):mushroom(s,n,spawn(i)+[0,0,.001],i)
    def initialize(self,t):
        t.dev.sink.reset(445.)
        self.before(t)
        t.tick('reset_flow',5)
        self.initial=None
    def before(self,t):
        p,r=t.k.read(S)
        jam=sum(np.linalg.norm((r.T@(t.k.read(n)[0]-p))[:2])<.052 for n in D)
        gap=np.clip((math.dist(p,OUT)-.003)/.021,0.,1.)
        t.dev.sink.set_drain(1.-(1.-gap)*.98*jam/3.)
    def measure(self,t,r):
        w=t.dev.sink.state()
        r['basin']=w
        p=r['xyz_m']
        if self.initial is None:self.initial=w['drain_ml_s']
        r['aliases']={S:'strainer',C:'colander'}
        p['colander']=list(np.array(p[C])+[0,0,.037])
        p['sink']=[.72,.276,.821]
        r['pieces']={n:dict(kind='button_mushroom',source='sink',mass_g=13.,dims_m=[.042,.042,.035]) for n in F}
        r['zones']=dict(sink=[.82,.54,.225],colander=[.228,.228,.113])
        inside={n for n in F if math.dist(p[n][:2],p[C][:2])<.10 and -.002<p[n][2]-p[C][2]<.054}
        self.vol=(self.vol+.33*len(inside-self.prev))*math.exp(-.05/.55);self.prev=inside
        caught=sum(.85 for n in D if math.dist(p[n][:2],REC[:2])<.079 and REC[2]<p[n][2]<REC[2]+.067)
        debris=sum(.85 for n in D if math.dist(p[n],p[S])<.056)
        r['metrics']=dict(inflow_ml_s=w['flow_ml_s'],drain_ml_s=w['drain_ml_s'],initial_drain_ml_s=self.initial,
            sink_depth_mm=w['depth_mm'],overflow_ml=w['overflow_ml']+w['missed_ml'],colander_pool_ml=self.vol,
            basket_gap_mm=math.dist(p[S],OUT)*1000.,basket_lift_mm=(p[S][2]-OUT[2])*1000,
            sink_mushrooms=sum(p[n][2]<.911 and p[n][0]<1.15 for n in F),colander_count=len(inside),debris_g=debris,waste_g=caught,
            lost_scraps_g=sum(.85 for n in D if p[n][2]<.708 or p[n][0]>1.86 or p[n][1]<0.))
        r['temperature_C'].update({n:18.+4.*math.exp(-r['time_s']/220.) for n in F})
        r['temperature_C'].update({S:18.,C:22.,W:22.})
    def valve(self,t,setting,steps):
        d,_=t.dev.valves['tap']
        d.GetStiffnessAttr().Set(1.35);d.GetDampingAttr().Set(.082)
        t.dev.set('tap',setting);t.targets['tap']=setting
        t.tick('valve',steps)
        d.GetStiffnessAttr().Set(0.);d.GetDampingAttr().Set(.055)
        t.targets.clear()
    def execute(self,t):
        self.valve(t,0.,24)
        carry(t,C,.277,COL+[0.,0.,.002],1.016,.062,.062,.027,'position_colander')
        for i,n in enumerate(F):
            if i==7 and getattr(self,'mistake',None)=='01M':break
            carry(t,n,.013,dest(i)+[0.,0.,.003],1.083,.009,.009,.017,'rescue')
        t.mark('recovered')
        grip(t,S,.09,.026,.026,.014)
        move(t,'unseat',(*OUT[:2],1.112))
        move(t,'empty',(REC[0],REC[1]-.021,1.095))
        move(t,'invert',(REC[0],REC[1]-.021,1.095),1.34,Rotation.from_rotvec([-2.8,0,0]).as_matrix())
        t.tick('empty_basket',9)
        move(t,'upright',(*REC[:2],1.095),1.2)
        move(t,'return',(*OUT[:2],1.11))
        move(t,'reseat',OUT+[0.,0.,.001])
        t.tick('seat',6);t.grip=None;t.tick('release',8)
        # The clear basket does not instantly restore discharge. The basin
        # must build head before the measured drain actually reaches 25 mL/s.
        self.valve(t,.83,65)
        for _ in range(90):
            if clear_test(t.rows[-31:],31) or t.last['metrics']['sink_depth_mm']>2.:break
            t.tick('verify_flow')
        self.valve(t,0.,25)
        for _ in range(120):
            if t.last['metrics']['sink_depth_mm']<.6:break
            t.tick('drain')
    def view(self,t):
        if t.last['phase'] in ('reset','free_hold'):return [1.071,.228,.874],[.015,-.615,.742],75.
        return focus(t,[.808,.264,.839])+[0,0,.024],[.04,-.31,.387],63.

DARK=(.025,.043,.041)
def clear_test(rows,frames=21):
    steps=0
    for r in rows:
        m=r['metrics']
        ok=m['basket_gap_mm']<=2 and m['debris_g']<=.1 and m['waste_g']>=1. and m['drain_ml_s']>=25 and m['inflow_ml_s']>=30
        steps=steps+1 if ok else 0
        if steps>=frames:return True
    return False

def score(key,rows):
    z=rows[-1]['metrics']
    return dict(recovered=all(any(hit(r,C,n)>0 for r in rows[-10:]) for n in F),waste=all(any(hit(r,W,n)>0 for r in rows[-10:]) for n in D),
       cleared=z['debris_g']<.05 and z['basket_gap_mm']<2 and z['overflow_ml']<1 and z['inflow_ml_s']==0,
       flow_test=clear_test(rows) and gate(rows,[lambda r:r['metrics']['basket_lift_mm']>100,lambda r:r['metrics']['drain_ml_s']>25 and r['metrics']['inflow_ml_s']>30]),
       water_balance=max(abs(r['basin']['residual_ml']) for r in rows)<.5)
