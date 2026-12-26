"""Cold-chain operations with live hinges, loose stock, staging and release checks."""
from __future__ import annotations

import math
import numpy as np
from .common import fixed,shifted
from .common import (body,carry,consecutive,dist,drive,first,grasp,held,impulse,let_go,
                     levels,piece,pose,stable,touched,travel,up,wake,zone)

OLD='ColdStock0'
LEAK,GOOD='ColdStock0','ColdStock1'
A,B,VEG,BOX='Milk18','Milk20','Napa','DeliveryTote'
TRAY,SHELF='EggHolder','HalfShelf'
SLOT,ISOLATE,TOWEL='CleanTray','SpillCup','Towel'
LEFT,RIGHT='RunnerL','RunnerR'
EGGS=tuple('Egg%d'%i for i in range(6))
START10={OLD:(2.982,-3.072,.8065),A:(1.894,-2.975,.010),B:(1.994,-2.975,.010),
         VEG:(2.149,-2.975,.010),BOX:(2.037,-2.975,0.)}
END10={OLD:(2.921,-3.127,.8065),A:(3.063,-2.953,.8065),B:(3.211,-3.043,.8065),
       VEG:(3.077,-3.023,.5285),BOX:(1.412,-2.967,.915)}
G10={OLD:(.022,.022,.077),A:(.029,.029,.077),B:(.029,.029,.077),VEG:(.066,.036,.061),BOX:(.151,.068,.014)}
HOME={SHELF:(1.397,2.359,.9015),LEAK:(1.343,2.234,.9155),GOOD:(1.454,2.234,.9155),TRAY:(1.397,2.469,.9155)}
PARK={LEAK:(.597,1.175,.868),GOOD:(.602,1.429,.868),TRAY:(.582,1.662,.868)}
WASH=(.819,.528,1.020)
WIPE=(.240,1.428,.874)
G07={SHELF:(.081,.151,.007),LEAK:(.030,.030,.092),GOOD:(.030,.030,.092),TRAY:(.068,.043,.009)}
DOORS={'07E':'Chiller','10E':'FreshDoor'}
MILK_REMAIN=421.


def date_label(stage,p,day,depth):
    """Embossed two-digit lot day on the aisle face, under the folded seam."""
    from ..services.bodies import shape
    from ..services.thermometer import SEGMENTS,MASK
    for k,d in enumerate(str(day)):
        for seg in MASK[d]:
            x,z,h=SEGMENTS[seg]
            w,l=(.011,.0022) if h else (.0022,.0096)
            shape(stage,p,'date'+str(k)+seg,(-depth,.009*(1-2*k)-.613*x,.122+.62*z),(.001,w,l),(.016,.024,.039),contact=False)


def carton(stage,n,xyz,cold=False,old=False):
    from ..services.bodies import shape
    if cold:
        p=stage.GetPrimAtPath('/World/'+n)
        wake(p)
        for c in (('Body1','Bore1','Round1','Round2') if old else ('Carafe','Label','Top','Contact')):
            p.GetChild(c).SetActive(False)
        pose(stage,n,(*xyz[:2],xyz[2]+.0025))
    else:
        p=body(stage,n,(*xyz[:2],xyz[2]+.004),.50)
    white=(.838,.806,.698)
    ink={LEAK:(.66,.056,.033),GOOD:(.047,.230,.351),A:(.044,.188,.329),B:(.022,.278,.176)}[n]
    shape(stage,p,'box',(0.,0.,.078),(.072,.072,.156),white)
    shape(stage,p,'band',(0.,0.,.066),(.0726,.0726,.048),ink,contact=False)
    from .foodshape import gable
    gable(stage,p,ink)
    shape(stage,p,'seam',(0.,0.,.185),(.072,.004,.011),white)
    if not cold:
        date_label(stage,p,18 if n==A else 20,.0369)
    if old:
        date_label(stage,p,12,.0369)
    elif n==LEAK:
        shape(stage,p,'wick',(0.,-.0355,.011),(.054,.003,.019),(.622,.554,.393),contact=False)
        shape(stage,p,'tear',(.016,-.0363,.031),(.005,.002,.021),(.113,.042,.034),angle=.17,contact=False)
    return p


def bin_shape(stage,p,w,d,h,c):
    from ..services.bodies import shape
    shape(stage,p,'foot',(0.,0.,.005),(w,d,.010),c)
    for j,s in enumerate((-1.,1.)):
        shape(stage,p,'side%d'%j,(s*(w/2-.004),0.,h/2),(.008,d,h),c)
        shape(stage,p,'end%d'%j,(0.,s*(d/2-.004),h/2),(w-.016,.008,h),c)
        shape(stage,p,'handle%d'%j,(s*(w/2-.004),0.,h+.004),(.014,.127,.008),tuple(v*1.4 for v in c))


def produce(stage):
    from .foodshape import napa
    p=body(stage,VEG,(*START10[VEG][:2],.015),.642)
    napa(stage,p)


def ten(stage):
    from ..services.bodies import shape
    p=body(stage,BOX,(*START10[BOX][:2],.0015),.532)
    bin_shape(stage,p,.455,.213,.094,(.022,.117,.138))
    for n in A,B:
        carton(stage,n,START10[n])
    carton(stage,OLD,START10[OLD],cold=True,old=True)
    # Slim jamb at the outer gasket edge. The closed-face contact records the seal.
    jamb=body(stage,'DairyJamb',(2.7645,-2.898,.972))
    shape(stage,jamb,'bumper',(0.,0.,0.),(.022,.013,.19),(.091,.112,.120))
    produce(stage)
    marks=body(stage,'Walkway',(2.146,-2.73,.0008))
    for j in range(2):
        for k in range(8):
            shape(stage,marks,'line%d_%d'%(j,k),((2*j-1)*.392,(k-3.5)*.154,0),(.018,.10,.0007),(.71,.445,.113),contact=False)
    gasket=stage.GetPrimAtPath('/World/FreshDoor')
    for j in range(2):
        shape(stage,gasket,'seal%d'%j,(.055,.029+j*.296,0),(.004,.008,1.665),(.141,.153,.158),contact=False)


def egg_holder(stage):
    from ..services.bodies import shape
    x,y,z=HOME[TRAY]
    p=body(stage,TRAY,(x,y,z+.0025),.164)
    c=(.574,.488,.330)
    shape(stage,p,'holder',(0,0,.004),(.188,.125,.008),c)
    for i,n in enumerate(EGGS):
        dx=(i%3-1)*.061
        dy=(i//3-.5)*.061
        for j in range(8):
            a=math.pi*j/4
            shape(stage,p,'cup%d_%d'%(i,j),(dx+.026*math.cos(a),dy+.026*math.sin(a),.018),(.003,.021,.021),c,angle=a)
        egg=body(stage,n,(x+dx,y+dy,z+.013),.055)
        from .foodshape import egg as mould
        mould(stage,egg,i,carrier=True)


def seven(stage):
    from ..services.bodies import shape
    x,y,z=HOME[SHELF]
    for j,n in enumerate((LEFT,RIGHT)):
        p=body(stage,n,(x+(2*j-1)*.096,y,.8805))
        shape(stage,p,'rail',(0.,0.,.0105),(.031,.456,.021),(.45,.52,.61))
    p=body(stage,SHELF,(x,y,z+.001),.621)
    shape(stage,p,'deck',(0.,0.,.007),(.224,.428,.014),(.292,.467,.535),alpha=.72)
    for j in range(2):
        shape(stage,p,'binding%d'%j,((2*j-1)*.109,0.,.007),(.006,.428,.014),(.434,.474,.522),contact=False)
    patches=[]
    for j in range(18):
        a=j*2.40
        patches.append(shape(stage,p,'drop%d'%j,(-.054+.026*math.cos(a),-.125+.051*math.sin(a),.0144),
                   (.014+.008*(j%3),.0007),(.846,.808,.691),contact=False))
    for n in (LEAK,GOOD):
        carton(stage,n,HOME[n],True)
    egg_holder(stage)
    bench=body(stage,'DrainStand',(.407,1.429,0.))
    shape(stage,bench,'worktop',(0.,0.,.844),(.630,.754,.028),(.433,.316,.216))
    for i in range(4):
        shape(stage,bench,'leg%d'%i,((i%2-.5)*.538,(i//2-.5)*.667,.415),(.032,.032,.830),(.223,.241,.252))
    dry=body(stage,TOWEL,(*WIPE[:2],.859),.119)
    shape(stage,dry,'fleece',(0.,0.,.008),(.198,.268,.016),(.419,.205,.087))
    for i in range(14):
        shape(stage,dry,'line%d'%i,(0.,(i-6.5)*.018,.0161),(.194,.006,.0003),(.657,.417,.251),contact=False)
    clean=body(stage,SLOT,(.58,1.542,.858))
    bin_shape(stage,clean,.269,.450,.026,(.248,.491,.440))
    quarantine=body(stage,ISOLATE,(*PARK[LEAK][:2],.858))
    bin_shape(stage,quarantine,.185,.188,.061,(.616,.112,.044))
    # Isolated milk flows into the open side of the spill tray, clear of
    # the supported carton footprint. This is a local optical inventory.
    pool=shape(stage,quarantine,'captured',(-.060,0.,.0101),(.039,.151,.0002),
               (.804,.764,.655),contact=False)
    pool.MakeInvisible()
    marks=[]
    for j in range(16):
        x,y=.067*math.cos(2.4*j),.078*math.sin(3.31*j)
        marks.append(shape(stage,dry,'wick%d'%j,(x,y,.01632),
                     (.011+.003*(j%4),.00042),(.159,.067,.019),contact=False))
        marks[-1].MakeInvisible()
    return patches,pool,marks


def tray_seated(r):
    return dist(r,SHELF,HOME[SHELF])<.014 and up(r,SHELF)>.995 and all(impulse(r,SHELF,n)>.002 for n in (LEFT,RIGHT))


def wet_events(r):
    """Milk from the lower seam collects in the shelf well or absorbent sleeve."""
    p=r['xyz_m'][SHELF]
    leak=r['xyz_m'][LEAK]
    drips=math.dist(leak,HOME[LEAK])<.022 and dist(r,SHELF,HOME[SHELF])<.014
    outlet=(.765,.403,1.239)
    patch=np.asarray(p)+np.asarray(r['rot'][SHELF])@np.array([-.054,-.125,.014])
    rinsing=math.dist(outlet[:2],patch[:2])<.060 and .926<patch[2]<1.225 and up(r,SHELF)>.94
    blot=impulse(r,SHELF,TOWEL)>.025 and up(r,SHELF)<-.974
    return drips,rinsing,blot


class Action:
    complete=True
    def __init__(self,key,b,spec):
        self.restock=key=='10E'
        self.door=DOORS[key]
        spec['initial']={self.door:.97}
        self.names=tuple(START10 if self.restock else [*HOME,*EGGS,TOWEL])+(self.door,)
        self.limits=['Assisted drives and force-limited handling. Hinge closure measured geometrically. No separate magnetic latch.']
        if self.restock:
            self.names+=('robot_base',)
            self.pieces=[piece(OLD,'12th, retained milk carton',360.,(.072,.072,.191)),
                         piece(VEG,'one napa cabbage',642.,(.195,.124,.120)),
                         piece(BOX,'delivery crate',532.,(.461,.213,.102))]
            self.pieces.extend(piece(n,'milk, date '+n[-2:],500.,(.072,.072,.191)) for n in (A,B))
            self.zones={'milk':zone((3.09,-3.054,.937),(.433,.290,.259)),
                        'greens':zone((3.09,-3.054,.660),(.433,.290,.258)),
                        'return':zone((1.412,-2.967,.965),(.564,.502,.105)),
                        'aisle':zone((2.146,-2.73,.60),(.784,1.235,1.20))}
            self.limits+=['Rigid cabbage core with individually shaped leaves. Damage proxy is contact impulse. Aisle uses conservative chassis envelope and measured stock and door position.']
        else:
            self.pieces=[piece(SHELF,'removable half shelf',621.,(.224,.428,.014)),piece(TRAY,'moulded egg holder',164.,(.188,.125,.029))]
            self.pieces.extend(piece(n,'intact egg',55.,(.042,.042,.051)) for n in EGGS)
            self.pieces.extend(piece(n,'leaking milk' if n==LEAK else 'sealed milk',480.,(.072,.072,.191)) for n in (LEAK,GOOD))
            self.zones={ISOLATE:zone(PARK[LEAK],(.169,.172,.051)),SLOT:zone((.58,1.542,.868),(.253,.434,.016)),
                        SHELF:dict(body=SHELF,inside_m=[.220,.421,.35],offset_m=[0.,0.,.189])}
            self.limits+=['Six loose eggs with visible 42 x 42 x 51 mm shells used directly as convex hulls. Milk transfer and water drainage use mass balances, no free liquid solver. Small leakage does not change rigid inertia. Contact on an inverted shelf transfers water to a dry towel.']
        self.leak=MILK_REMAIN
        self.blot=0.
        self.egg_cracks=set()
        self.egg_milk=0.
        self.max_leaf=0.
        self.milk,self.sleeve,self.isolated,self.drain=8.,0.,0.,0.
        self.wet=self.absorbed=self.flow=self.rinsed=0.
        self.temp={n:4. if n in (OLD,GOOD,TRAY,*EGGS) else 19. for n in self.names if n not in ('robot_base',self.door)}

    def build(self,stage):
        if self.restock:
            ten(stage)
            from pxr import UsdLux,Gf
            self.lights=[]
            for j,z in enumerate((.745,1.026)):
                light=UsdLux.SphereLight.Define(stage,'/World/StockLed%d'%j)
                light.CreateRadiusAttr(.030)
                light.CreateColorAttr(Gf.Vec3f(.84,.92,1.))
                light.AddTranslateOp().Set(Gf.Vec3d(2.884,-3.049,z))
                self.lights.append(light.CreateIntensityAttr(0.))
            self.fixed=fixed(stage,"SideBySide/Collider11","SideBySide/Collider9")
        else:
            self.patches,self.capture,self.stains=seven(stage)
            self.fixed=fixed(stage,ISOLATE)

    def initialize(self,t):
        if self.restock:
            d,p,linear,span=t.dev.joints[self.door]
            # The native discovery stroke is 54 degrees, shelf access needs 90.
            t.dev.joints[self.door]=(d,p,linear,90.)
            drive(t,self.door,1.,'open_reset',44)
            t.release()

    def measure(self,t,r):
        r['appliance_revision']='10E-b-leaves-depth' if self.restock else '07E-d-clear-cartons'
        levels(t,r,[self.door] if self.restock else [self.door,'WaterValve'])
        r['pieces']=self.pieces
        r['zones']=self.zones
        r['metrics']=m=dict(air_C=t.model.cold_C,door=r['raw'][self.door])
        for n in self.temp:
            pos=r['xyz_m'][n]
            inside=pos[0]>2.872 if self.restock else pos[1]>2.068
            air=t.model.cold_C if inside else 22.
            if t.rows:
                self.temp[n]+=.05*(air-self.temp[n])/175.
        r['temperature_C'].update(self.temp)
        if self.restock:
            m['dates']={OLD:12,A:18,B:20}
            m['peak_leaf_Ns']=max([0.]+[v for k,v in r['contacts_Ns'].items() if VEG in k.split('/')])
            m['base_xy']=r['xyz_m']['robot_base'][:2]
        else:
            drips,rinsing,blot=wet_events(r)
            if t.rows:
                g=min(.05*.26,self.leak)
                self.leak-=g
                if drips:
                    self.milk+=g
                elif impulse(r,LEAK,ISOLATE)>.001:
                    self.isolated+=g
                else:
                    self.sleeve+=g
                ml=t.model.water_flow*.05 if rinsing else 0.
                self.flow+=ml
                if impulse(r,SHELF,TOWEL)>.015 and up(r,SHELF)>.97 and tray_seated(r):
                    take=min(self.milk,max(0.,6.-self.blot),.86*impulse(r,SHELF,TOWEL))
                    self.milk-=take
                    self.blot+=take
                removed=self.milk*(1-math.exp(-ml/28.))
                self.drain+=removed
                self.milk-=removed
                self.wet+=ml
                runoff=max(0.,self.wet-6.)
                self.wet-=runoff
                self.rinsed+=runoff
                if blot:
                    take=min(self.wet,impulse(r,SHELF,TOWEL)*1.35,max(0.,22.-self.absorbed))
                    self.wet-=take
                    self.absorbed+=take
            m.update(first_blot_g=self.blot,leaker_g=self.leak,milk_g=self.milk,sleeve_g=self.sleeve,isolated_g=self.isolated,
                     washed_g=self.drain,rinse_ml=self.flow,water_ml=self.wet,drained_ml=self.rinsed,cloth_ml=self.absorbed,
                     tap_ml_s=t.model.water_flow,film_contact=drips,in_jet=rinsing,towel_contact=blot)
            p=r['xyz_m'][SHELF]
            patch=np.asarray(p)+np.asarray(r['rot'][SHELF])@[-.054,-.125,.014]
            m['nearest_egg_m']=min(math.dist(r['xyz_m'][n],patch) for n in EGGS)

        measurements(self,t,r)

    def publish(self,t):
        t.dev.publish()
        if self.restock:
            for intensity in self.lights:
                intensity.Set(220. if t.last['metrics']['door_deg']>4. else 0.)
        else:
            from pxr import Gf
            if self.isolated>.4:
                h=self.isolated*1.e-6/(1.03*.039*.151)
                self.capture.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.060,0.,.010+h*.5))
                self.capture.GetPrim().GetAttribute('xformOp:scale').Set(Gf.Vec3f(.039,.151,h))
                self.capture.MakeVisible()
            for j,d in enumerate(self.stains):
                d.MakeVisible() if j<round(16*min(1.,(self.absorbed+self.blot)/12.)) else d.MakeInvisible()
            for j,d in enumerate(self.patches):
                d.MakeVisible() if j<round(18*min(1.,self.milk/8.)) else d.MakeInvisible()

    def view(self,t):
        if self.restock:
            phase=t.last['phase']
            if phase in ('reset','idle','free_hold','retreat'):
                # Ceiling-height aisle view past the robot mast. Includes the
                # obstructed floor rectangle and the return bay on the left.
                return (1.942,-2.604,.387),(.045,.224,1.945),87.
            if phase in ('check_open','stow_crate'):
                return (1.974,-2.978,.412),(-.166,.399,1.227),65.
            if phase=='close':
                return (2.658,-3.041,.851),(-.571,.288,.305),74.
            if phase.startswith('stock_'):
                name=phase[6:]
                x,y,z=t.last['xyz_m'][name]
                if x<2.61:
                    return (x,y,z+(.060 if name==VEG else .095)),(-.329,.413,.273),68.
                if name==VEG:
                    return (3.04,-3.054,.592),(-.848,.020,.120),47.
            return (3.040,-3.051,.888),(-.846,.012,.052),45.
        phase=t.last['phase']
        if phase=='isolate':
            return t.last['xyz_m'][LEAK],(-.197,-.398,.237),69.
        if phase=='safe' or (phase=='dry_stock' and t.last['xyz_m'][TRAY][1]<1.90):
            return (.53,1.464,.910),(.018,-.430,.644),70.
        if phase in ('return_EggHolder','return_ColdStock1','contain'):
            n=TRAY if phase=='return_EggHolder' else GOOD if phase=='return_ColdStock1' else TOWEL
            return t.last['xyz_m'][n],(-.122,-.449,.16),68.
        if phase in ('wash','rinse','drip'):
            return (.792,.459,1.012),(-.221,.451,.318),68.
        if t.last['phase'] in ('dry','turn_over','invert','dry_stock'):
            return (.422,1.44,.88),(.12,-.292,.755),70.
        return (1.430,2.241,.961),(-.240,-.736,.26),66.

    def rotate(self,t,reverse_dates=False):
        from ..services.loads import smooth
        drive(t,self.door,1.,'check_open',15)
        carry(t,OLD,END10[OLD],G10[OLD],'rotate_stock',.039,speed=.235)
        order=(A,B,VEG) if reverse_dates else (B,A,VEG)
        for n,slot in zip(order,(B,A,VEG)):
            to=END10[slot]
            grasp(t,n,G10[n],21.)
            for p in [(*START10[n][:2],to[2]+.038),(2.575,to[1],to[2]+.038),(*to[:2],to[2]+.038),to]:
                travel(t,'stock_'+n,p,speed=.38)
            let_go(t,'stock_'+n)
            t.mark('stocked_'+n)
        drive(t,self.door,0.,'close',56)
        t.release()
        carry(t,BOX,END10[BOX],G10[BOX],'stow_crate',.119,speed=.59)
        q=np.array([j['home'] for j in t.k.joints])
        for i in range(104):
            q[17]=-.874*smooth((i+1)/104.)
            t.k.drive(q.tolist())
            t.tick('retreat')

    def stock(self,t,n,back):
        phase='return_'+n if back else 'isolate' if n==LEAK else 'dry_stock'
        grasp(t,n,G07[n],23.)
        if n==TRAY:
            t.grip.payload_kg=.330
            t.grip.virtual_payload=False
        start,dest=HOME[n],PARK[n]
        way=[(*start[:2],1.016),(start[0],1.869,1.016),(1.05,1.713,1.068),(*dest[:2],1.068)]
        for p in reversed(way) if back else way:
            travel(t,phase,p,speed=.353 if n==TRAY else .491)
        travel(t,phase,start if back else dest,speed=.208)
        let_go(t,phase,14)

    def cleanup(self,t,short_blot=False):
        drive(t,self.door,1.,'check_open',19)
        for n in (LEAK,GOOD,TRAY):
            self.stock(t,n,False)
        t.mark('safe')
        grasp(t,TOWEL,(.072,.098,.008),8.)
        route=[(*WIPE[:2],1.127),(1.005,1.521,1.113),(1.396,1.908,1.102),(1.396,2.266,1.102)]
        for p in route:
            travel(t,'contain',p)
        travel(t,'contain',(1.396,2.266,.892))
        t.tick('contain',54)
        for p in reversed(route):
            travel(t,'contain',p)
        travel(t,'cloth_return',(*WIPE[:2],.858))
        let_go(t,'cloth_return')
        grasp(t,SHELF,G07[SHELF],23.)
        way=[(*HOME[SHELF][:2],1.031),(1.397,1.919,1.031),(1.397,1.598,1.041),
             (1.255,1.598,1.041),(1.038,1.043,1.042)]
        for p in way:
            travel(t,'remove_shelf',p)
        travel(t,'wash',(.819,.857,1.020))
        travel(t,'wash',WASH)
        drive(t,'WaterValve',.88,'rinse',73)
        t.mark('washed')
        drive(t,'WaterValve',0.,'drip',34)
        travel(t,'drip',(.819,.858,1.049))
        travel(t,'turn_over',(.238,1.07,1.18))
        invert=np.diag([-1.,1.,-1.])
        travel(t,'invert',(*WIPE[:2],1.18),invert,sec=2.4)
        travel(t,'dry',(*WIPE[:2],WIPE[2]-.003+.014),speed=.32)
        # 07E-a recorded about 0.065 Ns per 50 ms contact. Hold through
        # variable pressure until the integrated towel uptake clears the film.
        # The actual transfer is still driven by measured inverted contact only.
        for i in range(5 if short_blot else 140):
            t.tick('dry')
            if i>=46 and t.last['metrics']['water_ml']<.04:
                break
        if not short_blot and t.last['metrics']['water_ml']>=.1:
            t.warnings.append('blotting failed; wet shelf left off rails')
            return
        t.mark('towel')
        # Rotate above the towel before leaving the drying station. With
        # the 112 mm half-width swinging down over the cartons, the earlier
        # diagonal rubbed both top seams. Cross at a fixed upright altitude.
        travel(t,'turn_over',(*WIPE[:2],1.223))
        travel(t,'turn_over',(*WIPE[:2],1.223),np.eye(3),sec=2.64)
        travel(t,'turn_over',(.836,1.309,1.223))
        travel(t,'turn_over',(.836,1.309,1.132))
        for p in reversed(way):
            travel(t,'replace_shelf',p)
        travel(t,'replace_shelf',HOME[SHELF])
        let_go(t,'replace_shelf',16)
        t.mark('both_rails')
        for n in TRAY,GOOD:
            self.stock(t,n,True)
        drive(t,self.door,0.,'close',49)
        t.release()

    def execute(self,t,*,reverse_dates=False,short_blot=False):
        if self.restock:
            self.rotate(t,reverse_dates)
        else:
            self.cleanup(t,short_blot)


def eggs_in_holder(r):
    p=np.array(r['xyz_m'][TRAY])
    Q=np.array(r['rot'][TRAY])
    for i,n in enumerate(EGGS):
        u=Q.T@(np.array(r['xyz_m'][n])-p)
        if math.dist(u,((i%3-1)*.061,(i//3-.5)*.061,.008))>.017:
            return False
    return True


def score(key,rows):
    d=DOORS[key]
    z=rows[-20:]
    out=dict(opened=rows[0]['raw'][d]>.8,
             sealed=all(r['raw'][d]<.035 for r in z),
             no_rebound=max(r['raw'][d] for r in z)-min(r['raw'][d] for r in z)<.012)
    if key=='10E':
        out.update(
            loaded=all(touched(rows[1:11],n,BOX) for n in (A,B,VEG)),
            rotate_first=first(rows,lambda r:held(r,OLD))<first(rows,lambda r:held(r,B) or held(r,A)),
            front_to_back=all(r['xyz_m'][OLD][0]+.093<r['xyz_m'][A][0] and
                     r['xyz_m'][A][0]+.093<r['xyz_m'][B][0] and r['metrics']['dates']=={OLD:12,A:18,B:20} for r in z),
            no_crush=max(r['metrics']['peak_leaf_Ns'] for r in rows)<1.25 and all(not touched(rows,VEG,n) for n in (A,B,d)),
            aisle=all(r['xyz_m']['robot_base'][0]+.42<1.754 or r['xyz_m']['robot_base'][1]-.31>-2.112 for r in z),
            retreat=math.dist(rows[-1]['xyz_m']['robot_base'],rows[0]['xyz_m']['robot_base'])>.48)
        for n,p in END10.items():
            out['load_'+n]=any(held(r,n) and r['xyz_m'][n][2]>START10[n][2]+.022 for r in rows)
            out['stow_'+n]=stable(z,n,p,.021) and touched(z,n,{OLD:'Collider11',A:'Collider11',B:'Collider11',VEG:'Collider9',BOX:'Collider1'}[n])
            if n!=BOX:
                out['gasket_'+n]=not touched(rows,n,d)
    else:
        w=first(rows,lambda r:r['metrics']['rinse_ml']>0)
        shelf=first(rows,lambda r:held(r,SHELF))
        wet=first(rows,lambda r:r['metrics']['cloth_ml']>.1)
        m=rows[-1]['metrics']
        out.update(
            wet_start=rows[0]['metrics']['milk_g']>=7. and rows[0]['metrics']['leaker_g']>350. and tray_seated(rows[4]),
            stages=first(rows,lambda r:held(r,LEAK))<first(rows,lambda r:held(r,GOOD))<shelf<w<wet<len(rows),
            quarantine=stable(z,LEAK,PARK[LEAK],.024) and touched(z,LEAK,ISOLATE) and m['isolated_g']>3.,
            milk_balance=all(abs(sum(r['metrics'][k] for k in ('leaker_g','milk_g','sleeve_g','isolated_g','washed_g','first_blot_g'))-MILK_REMAIN-8.)<.001 for r in rows),
            water_balance=all(abs(sum(r['metrics'][k] for k in ('water_ml','drained_ml','cloth_ml'))-r['metrics']['rinse_ml'])<.001 for r in rows),
            egg_separation=all(eggs_in_holder(r) and r['metrics']['nearest_egg_m']>.074 for r in rows),
            six_supported=all(touched(z,n,TRAY) and not touched(rows,n,LEAK) for n in EGGS),
            wash=consecutive(rows,lambda r:r['metrics']['tap_ml_s']>31 and wet_events(r)[1],41)
                and m['washed_g']>1.9 and m['first_blot_g']>4. and m['milk_g']<.08,
            dry=consecutive(rows,lambda r:wet_events(r)[2],12) and m['water_ml']<.1 and m['cloth_ml']>5.,
            clear_return=all(not any(impulse(r,SHELF,n)>0. for n in (LEAK,GOOD,TRAY,'Tall6'))
                             for r in rows if held(r,SHELF)),
            rails=all(tray_seated(r) and r['fraction']['WaterValve']==0 for r in z),
            no_wet_install=not any(tray_seated(r) and r['metrics']['water_ml']>.1 for r in rows[w:]))
        for n in (TRAY,GOOD):
            out['clean_'+n]=consecutive(rows[:shelf],lambda r:impulse(r,n,SLOT)>.001,8)
            out['restore_'+n]=stable(z,n,HOME[n],.025) and touched(z,n,SHELF)
    return out


def measurements(a,t,r):
    from .common import gap,policy,tilt
    m=r['metrics']
    span=abs(t.dev.joints[a.door][3])
    xyz=r['xyz_m']
    xyz.update(a.fixed)
    def center(n,z):
        return shifted(r,n,(0.,0.,z))
    m.update(door_deg=span*m['door'],gasket_gap_mm=gap(m['door'],span,.35 if a.restock else .59))
    if a.restock:
        r['aliases']={OLD:'old_stock',A:'milk_a',B:'milk_b',VEG:'cabbage',BOX:'crate',a.door:'fridge_door',
                      'Collider11':'dairy_shelf','Collider9':'produce_shelf'}
        xyz['fridge_door']=shifted(r,a.door,(0.,.34,.0))
        r['policy_pieces']={'old_stock':policy('milk_carton','old',360.,(.072,.072,.191)),
                            'milk_a':policy('milk_carton','new1',500.,(.072,.072,.191)),
                            'milk_b':policy('milk_carton','new2',500.,(.072,.072,.191)),
                            'cabbage':policy('napa_cabbage','head',642.,(.195,.124,.12))}
        r['policy_zones']={'dairy_shelf':[.435,.293,.26],'produce_shelf':[.435,.293,.26],'crate':[.439,.197,.205]}
        xyz['dairy_shelf']=[3.089,-3.054,.9365]
        xyz['produce_shelf']=[3.089,-3.054,.6585]
        xyz['crate']=center(BOX,.112)
        for n in (OLD,A,B,VEG):
            xyz[r['aliases'][n]]=center(n,.06 if n==VEG else .0955)
        def in_box(n):
            return all(abs(xyz[n][j]-xyz[BOX][j])<h for j,h in enumerate((.22,.098,.070)))
        # Proxy: measured transient load above weight acting through 2.8 kN/m leaves.
        crush=100.*max(0.,impulse(r,VEG)/.05-.642*9.81)/2800./.12
        a.max_leaf=max(a.max_leaf,crush)
        milk=int(in_box(A))+int(in_box(B))
        greens=int(in_box(VEG))
        base_x=1.754-(xyz['robot_base'][0]+.42)
        crate_x=xyz[BOX][0]+.228-1.754
        projection=max(0.,2.538-xyz['fridge_door'][0])
        m.update(aisle_blocked_mm=1000.*max(projection,crate_x,-base_x),crate_load_g=500.*milk+642.*greens,
                 milk_in_crate=milk,cabbage_in_crate=greens,old_stock_advance_mm=1000.*(START10[OLD][0]-xyz[OLD][0]),
                 date_depth_mm=1000.*min(xyz[A][0]-xyz[OLD][0],xyz[B][0]-xyz[A][0]),
                 base_clearance_mm=1000.*base_x,crate_bay_error_mm=1000.*dist(r,BOX,END10[BOX]),
                 min_carton_upright_deg=min(90.-tilt(r,n) for n in (A,B,OLD)),leaf_compression_pct=a.max_leaf,
                 gasket_trapped_g=sum(g for n,g in ((A,500),(B,500),(OLD,360),(VEG,642)) if impulse(r,n,a.door)>.001))
    else:
        r['aliases']={TRAY:'egg_tray',SHELF:'shelf',ISOLATE:'spill_tray',LEAK:'leaker',GOOD:'good_carton',TOWEL:'cloth'}
        for n in EGGS:
            r['aliases'][n]=n.lower()
            xyz[n.lower()]=center(n,.025)
        r['policy_pieces']={'good_carton':policy('milk_carton','intact',480.,(.072,.072,.191)),
                            'leaker':policy('milk_carton','leaking',480.,(.072,.072,.191)),
                            **{n.lower():policy('egg','tray',55.,(.042,.042,.051)) for n in EGGS}}
        r['policy_zones']={'shelf':[.224,.428,.35],'egg_tray':[.188,.125,.073],'spill_tray':[.169,.172,.215]}
        xyz['shelf']=center(SHELF,.189)
        xyz['egg_tray']=center(TRAY,.036)
        xyz['spill_tray']=[*PARK[LEAK][:2],PARK[LEAK][2]+.1075]
        for n in (LEAK,GOOD):
            xyz[r['aliases'][n]]=center(n,.0955)
        if m['nearest_egg_m']<.074 and a.milk>0:
            a.egg_milk=max(a.egg_milk,a.milk)
        for n in EGGS:
            if impulse(r,n)>.35:
                a.egg_cracks.add(n)
        aligned=dist(r,SHELF,HOME[SHELF])<.04
        leak_clearance=min(.0485-abs(xyz[LEAK][0]-PARK[LEAK][0]),.050-abs(xyz[LEAK][1]-PARK[LEAK][1]))
        m.update(shelf_milk_ml=a.milk/1.03,leak_ml_s=.26/1.03 if a.leak>0 else 0.,
                 leaker_tray_margin_mm=1000.*leak_clearance if impulse(r,LEAK,ISOLATE)>0. else -1.,
                 temporary_eggs=6 if impulse(r,TRAY,SLOT)>.001 and eggs_in_holder(r) else 0,
                 temporary_cartons=int(impulse(r,GOOD,SLOT)>.001),
                 shelf_extension_mm=1000.*(HOME[SHELF][1]-xyz[SHELF][1]),spill_captured_ml=a.blot/1.03,
                 shelf_water_ml=a.wet,shelf_cartons=sum(impulse(r,n,SHELF)>.001 for n in (GOOD,LEAK)),
                 shelf_eggs=6 if impulse(r,TRAY,SHELF)>.001 and eggs_in_holder(r) else 0,
                 rebound_deg=max(0.,m['door_deg']-t.last['metrics']['door_deg']) if t.rows else 0.,
                 egg_milk_ml=a.egg_milk/1.03,egg_cracks=len(a.egg_cracks),
                 escaped_milk_ml=max(0.,a.sleeve-2.5)/1.03)
        for n,label in ((LEFT,'rail_left_mm'),(RIGHT,'rail_right_mm')):
            m[label]=max(0.,428.-1000.*abs(HOME[SHELF][1]-xyz[SHELF][1])) if aligned and impulse(r,SHELF,n)>.002 else 0.
