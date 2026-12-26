"""Separate cleaning stations with raised grooved boards and two actual tap drives."""
from .motion import *
from . import board_face
B=['HerbBoard','MeatBoard'];D='Tableware';T='AmberBrush';U='TealBrush';G='DrainFeet';A='CleanRack'
P=[np.array([.852,y,.712]) for y in (-1.416,-1.608)]
Q=np.array([.43,-1.558,.924])
DEST=np.array([-1.466,-1.834,.914])
BAY=np.array([-1.473,-.143,.924])
DISH=np.array([-1.47,-.47,.708])
def brush(stage,n,p,col):
    s=body(stage,n,p,.121)
    solid(stage,s,'head',(0,0,.016),(.059,.037,.010),None)
    f.bevel(stage,s,'paint',(0,0,.016),(.061,.038,.012),.013,.003,col,'glaze')
    solid(stage,s,'bristles',(0,0,0),(.050,.029,.020),None)
    for i in range(12):
        for j in range(7):solid(stage,s,'t%d_%d'%(i,j),(.004*(i-5.5),.004*(j-3),0.),(.00177,.020),IVORY,contact=False)
    f.lathe(stage,s,'Button',0,0,[(.016,.02),(.014,.034),(.021,.043),(.02,.054),(.015,.06),(.001,.061)],col)
    solid(stage,s,'neck',(0,0,.029),(.014,.017),None)
    solid(stage,s,'cap',(0,0,.046),(.0205,.019),None)
    solid(stage,s,'crown',(0,0,.057),(.015,.006),None)
class Action:
    names=[*B,T,U,D,A,G]
    complete=True
    limits=['Rigid paired dishes. The bristle contact plane spans the 0.85 mm milled groove. Oil pools depict aggregate residue, not independent droplets. Soil removal follows bristle pressure and measured sliding work. Jet interception tested against the moving board plane, without dispersed splashes. Faucet drives use native private controls.']
    def __init__(self,key,b,spec):
        self.b=b
        self.first=b.fn['tap'];self.second=b.fn['second_tap']['id']
        self.loads=[0.,0.];self.volume=[0.,0.];self.last=None
        self.cross=set();self.splash=0.;self.spots=[]
        spec['parking_m']=[.505,-.45,0.]
    def build(self,s):
        for i,(n,p) in enumerate(zip(B,P)):
            board=body(s,n,p+[0,0,.001],.363)
            solid(s,board,'core',(0,0,0),(.229,.133,.014),None)
            board_face.board(s,board,i)
            for side in [-1,1]:
                solid(s,board,'mark%d'%(side+1),(.106*side,0,.007),(.005,.096,.0005),[TEAL,RUST][i],contact=False)
            self.spots.append([])
            for j in range(27):
                x=.081*math.sin(j*2.37);y=.031*math.cos(j*4.1)
                o=board_face.spot(s,board,j,x,y)
                self.spots[-1].append(o)
        brush(s,T,Q+[0.,0.,.0005],RUST)
        brush(s,U,[-1.595,-.232,.925],TEAL)
        root=body(s,D,DISH,.232)
        solid(s,root,'underside',(0.,0.,.001),(.072,.011),None)
        for j in range(2):
            dz=.013*j
            f.lathe(s,root,'china%d'%j,0,0,[(.051,dz-.004),(.061,dz),(.072,dz+.013),(.070,dz+.015),(.056,dz+.005)],IVORY)
        solid(s,root,'guard',(0,0,.014),(.069,.022),None)
        solid(s,root,'rim',(0,0,.026),(.071,.003),None)
        d=body(s,A,BAY-[0,0,.01])
        solid(s,d,'pad',(0,0,.003),(.191,.19,.006),TEAL)
        rack=body(s,G,DEST)
        solid(s,rack,'base',(0,0,.004),(.269,.192,.008),None)
        f.bevel(s,rack,'dripMat',(0,0,.004),(.269,.192,.008),.012,.003,TEAL,'rubber')
        for j in [-1,1]:
            for i in [-1,1]:
                solid(s,rack,'rail%d_%d'%(i+1,j+1),(0,j*.049+i*.014,.037),(.218,.007,.059),STEEL)
    def measure(self,t,r):
        xyz=r['xyz_m']
        p=np.array(xyz[T])
        a=t.dev.state[self.first]*self.b.plan['water']['rate_ml_s']
        b=t.dev.state[self.second]*self.b.fn['second_tap']['rate_ml_s']
        tip=np.array(self.b.fn['second_tap']['tip'])
        dt=.05 if t.rows else 0.
        oil=[]
        for i,n in enumerate(B):
            bp=np.array(xyz[n]);R=np.array(r['rot'][n])
            if self.last is not None and dt:
                d=(p-bp)-(self.last[0]-self.last[i+1])
                self.loads[i]+=.29*hit(r,T,n)/dt*min(.025,float(np.linalg.norm(d[:2])))
            oil.append(.94*math.exp(-self.loads[i]/.017))
            for j,o in enumerate(self.spots[i]):
                if j>=round(oil[-1]*27/.94):o.MakeInvisible()
            if oil[-1]>.03 and bp[0]<-.35:self.cross.add(n)
            local=R.T@(np.array([*tip[:2],bp[2]])-bp)
            if bp[2]<tip[2] and R[2,2]>.86 and abs(local[0])<.106 and abs(local[1])<.063 and oil[-1]<.03:
                self.volume[i]+=b*dt
        if math.dist(xyz[D][:2],tip[:2])<.078:self.splash+=b*dt
        self.last=[p,*[np.array(xyz[n]) for n in B]]
        r['pieces']={};r['zones']={}
        r['aliases']={B[0]:'board_a',B[1]:'board_b',D:'dishes',T:'dirty_brush'}
        r['temperature_C'].update({n:18.+3.9*math.exp(-v/96.) for v,n in zip(self.volume,B)})
        r['temperature_C'].update({D:22.,T:21.,U:22.,A:22.,G:22.})
        r['metrics']=dict(dirty_flow_ml_s=a,clean_flow_ml_s=b,min_board_oil_g=min(oil),max_board_oil_g=max(oil),
               min_brush_work_J=min(self.loads),min_clean_rinse_ml=min(self.volume),dish_dry_clearance_mm=1000*(xyz[D][2]-.906),
               dirty_brush_dish_N=hit(r,D,T)/.05,greasy_crossings=len(self.cross),dishes_water_ml=self.splash,
               groove_oil_g=.17*sum(oil),rack_contacts=sum(hit(r,n,G)>0 for n in B),
               board_spacing_mm=1000*(math.dist(xyz[B[0]],xyz[B[1]])-.014),
               min_board_tilt_deg=min(tilt(r,n) for n in B))
        r['boards']={n:dict(oil_g=oil[i],scrub_J=self.loads[i],rinse_ml=self.volume[i]) for i,n in enumerate(B)}
    def execute(self,t):
        for n in [self.first,self.second]:t.command(n,0.)
        t.tick('stop',26);t.release()
        carry(t,D,.232,BAY+[0,0,.002],1.042,.041,.041,.007,'shelter')
        grip(t,T,.121,.018,.012,.013)
        move(t,'raise',(*Q[:2],1.002))
        for i,n in enumerate(B):
            if i==1 and getattr(self,"mistake",None)=="08E":break
            x,y,z=t.k.read(n)[0]
            move(t,'align',(x,y,1.002))
            move(t,'press',(x,y,z+.012),.81)
            for j in range(8):
                bp=t.k.read(n)[0]
                move(t,'scrub',bp+[.079*(-1 if j%2 else 1),.019*(-1 if j%3 else 1),.0115],.56)
                if j>=3 and self.loads[i]>.078:break
            move(t,'withdraw',(*t.grip.p[:2],1.002),.71)
        move(t,'reserve',(*Q[:2],1.02));move(t,'stow',Q+[0,0,.0015]);t.tick('seat',5);t.grip=None;t.tick('release',5)
        for i,n in enumerate(B):
            if t.last['metrics']['max_board_oil_g']>.03:break
            grip(t,n,.363,.065,.039)
            move(t,'raise_washed',(*t.grip.p[:2],1.032))
            move(t,'exit_sink',(.441,-1.516,1.061))
            move(t,'aisle',(-1.0,-.77,1.061))
            move(t,'align_rinse',(-1.44,-.772,1.024))
            tap(t,self.second,.82,38)
            tap(t,self.second,0.,22)
            move(t,'drain',(-1.46,-1.022,1.045))
            R=Rotation.from_rotvec([math.pi/2,0,0]).as_matrix()
            move(t,'upright',(-1.46,-1.033,1.135),.92,R)
            p=DEST+[0,(2*i-1)*.049,.076]
            move(t,'stand',(*p[:2],1.14),R=R)
            move(t,'rack',p,.84,R)
            t.tick('seat',6);t.grip=None;t.tick('free',9)
    def view(self,t):
        phase=t.last['phase']
        if phase=='free_hold':return DEST+[0,0,.086],[.345,.12,.271],56.
        if phase in ['reset','idle','stop']:return [.84,-1.51,.78],[-.244,.251,.61],57.
        p=focus(t,DEST)
        return p,[.40,.068,.344] if p[0]<-.55 else [-.24,.203,.416],57.
def score(key,rows):
    a=rows[-1]
    return dict(clean=all(v['oil_g']<.03 and v['rinse_ml']>=100 for v in a['boards'].values()),
       physical_separation=all(sum(hit(r,G,b)>0 for r in rows[-10:])>=7 for b in B),
       no_dirty_contact=not any(hit(r,D,T) or r['metrics']['greasy_crossings'] for r in rows),
       clean_rack=any(hit(r,D,A)>0 for r in rows[-8:]),scrub=all(any(hit(r,n,T)>0 for r in rows) for n in B))
