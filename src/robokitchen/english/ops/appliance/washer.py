"""Three dishwasher trials with native doors, dynamic racks, and measured load paths."""
from __future__ import annotations
import math
import numpy as np
from .common import fixed,shifted
from . import glass as film

from .common import (body,consecutive,dist,drive,first,grasp,held,impulse,let_go,levels,
                     piece,policy,stable,tilt,touched,travel,up,wake,zone)

LOW='SlideBasket0'
HIGH='SlideBasket1'
ARM='SprayArm'
PUMP_RPM=43.
CYCLE=.84
MAT='RibMat'
BOWLS=tuple('Ramekin'+str(i) for i in range(4))
PLATES=('SteelA','SteelB')
GLASS=('StemA','StemB')
SINK05=(-.452,.444,.816)
ORDER05=(*GLASS,*PLATES,*BOWLS)
HOME05={n:(.382+.158*(i%4),.365+.215*(i//4),.863) for i,n in enumerate(ORDER05)}
BAY05={GLASS[0]:(.409,.811,.862),GLASS[1]:(.560,.811,.862)}
PADS=(.035,.035,.021)
FLIP=np.diag((-1.,1.,-1.))
SLOT05={PLATES[0]:(-.450,-.148,.263),PLATES[1]:(-.289,-.148,.263),
        **{n:(-.437+.149*(i%2),-.220+.143*(i//2),.498) for i,n in enumerate(BOWLS)}}
FILT='SumpScreen'
LADLE='CrossLadle'
BIG='Chowder'
SMALL='Ramen'
PARK03={BIG:(-1.558,.584,.307),SMALL:(-1.673,.425,.307),FILT:(-1.482,.428,.307)}
L03=(-1.563,.708,.338)
ARM03=(-1.609,.511,.247)
BIN03=(-.612,1.213,.862)
STOW03=(-.584,.970,1.020)
FILL03=(-1.713,1.51,.987)


def stand(stage,x,y,width,depth,z=.85):
    from ..services.bodies import shape
    p=body(stage,'Staging',(x,y,0.))
    shape(stage,p,'worktop',(0.,0.,z-.012),(width,depth,.024),(.537,.402,.229))
    for i in range(4):
        shape(stage,p,'upright%d'%i,((i%2-.5)*(width-.08),(i//2-.5)*(depth-.08),(z-.024)/2),
              (.032,.032,z-.024),(.21,.25,.27))
    return p


def dish(stage,n,p,kg,r,h,col,*,glass=False):
    from ..services.bodies import shape,wall
    root=body(stage,n,p,kg)
    shape(stage,root,'disk',(0.,0.,.003),(r,.006),col,alpha=.41 if glass else 1.)
    wall(stage,root,r-.004,.006,h,.004,col,n=18,alpha=.38 if glass else 1.)
    wall(stage,root,r-.004,h-.003,h+.0002,.004,tuple(.79*v for v in col),n=20,contact=False,prefix='line')
    return root


def spin(stage,center,radius):
    from ..services.bodies import shape
    from pxr import Gf,UsdPhysics as P
    x=body(stage,ARM,center,.172)
    shape(stage,x,'wing',(0.,0.,0.),(2*radius,.023,.014),(.214,.293,.337))
    shape(stage,x,'boss',(0.,0.,-.011),(.022,.032),(.267,.339,.355))
    drops=[]
    for k in range(10):
        dx=(k-4.5)*radius/5.
        shape(stage,x,'nozzle%d'%k,(dx,0.,.008),(.003,.003),(.039,.055,.069))
        spray=shape(stage,x,'jet%d'%k,(dx,0.,.050),(.0017,.079),(.339,.482,.577),contact=False,alpha=.50)
        spray.MakeInvisible()
        drops.append(spray)
    pivot=P.RevoluteJoint.Define(stage,x.GetPath().AppendChild('spin'))
    pivot.CreateAxisAttr('Z')
    pivot.CreateBody1Rel().SetTargets([x.GetPath()])
    pivot.CreateLocalPos0Attr(Gf.Vec3f(*center))
    pivot.CreateLocalPos1Attr(Gf.Vec3f(0.))
    motor=P.DriveAPI.Apply(pivot.GetPrim(),'angular')
    motor.CreateMaxForceAttr(.14)
    motor.CreateStiffnessAttr(0.)
    motor.CreateDampingAttr(.04)
    motor.CreateTargetVelocityAttr(0.)
    return motor,drops


def split_racks(stage,b):
    from pxr import UsdPhysics as P
    from ..services.washer import guide
    from ..services.bodies import shape
    if b.n=='03':
        for node in stage.GetPrimAtPath('/World/Dishwasher').GetChildren():
            if node.GetName().startswith(('rack0_','band0_','lip0_','slide0_')):
                node.SetActive(False)
    else:
        for i in range(702,798):
            stage.GetPrimAtPath('/World/washer/p'+str(i)).SetActive(False)
    for i,n in enumerate((LOW,) if b.n=='03' else (LOW,HIGH)):
        rack=guide(stage,n,b,i)
        wake(rack)
        if b.n=='03':
            # Two rails hold the scoop just outside the basket in the arm path.
            for j in range(2):
                shape(stage,rack,'ladleSupport%d'%j,(-.120+.15*j,.191,.019),(.024,.077,.022),(.25,.30,.31))
            for j in range(2):
                shape(stage,rack,'socket%d'%j,(.051+.049*(2*j-1),-.083,.012),(.009,.077,.020),(.32,.39,.42))
        d=P.DriveAPI.Apply(stage.GetPrimAtPath('/World/'+n+'/guide'),'linear')
        d.CreateMaxForceAttr(48.)
        d.CreateTargetVelocityAttr(0.)
        d.CreateStiffnessAttr(1050.)
        d.CreateDampingAttr(64.)
        d.CreateTargetPositionAttr(0.)


def build03(stage):
    from ..services.bodies import shape,wall
    stand(stage,-.585,1.095,.420,.473,.852)
    box=body(stage,'Compost',(*BIN03[:2],.852))
    shape(stage,box,'cup',(0.,0.,.005),(.084,.010),(.073,.155,.108))
    wall(stage,box,.080,.010,.082,.004,(.081,.155,.108),20)
    block=body(stage,'LadleCradle',(*STOW03[:2],.852))
    for j in range(2):
        shape(stage,block,'support%d'%j,((j*2-1)*.087,0.,.084),(.022,.104,.168),(.112,.175,.182))
    ld=body(stage,LADLE,L03,.184)
    shape(stage,ld,'shaft',(0.,0.,.005),(.247,.018,.010),(.35,.385,.418))
    shape(stage,ld,'drop',(0.,0.,-.031),(.014,.012,.067),(.33,.36,.38))
    shape(stage,ld,'scoop',(0.,0.,-.097),(.022,.006),(.34,.39,.43))
    wall(stage,ld,.018,-.094,-.063,.004,(.362,.412,.446),16)
    dish(stage,BIG,(*PARK03[BIG][:2],.31),.238,.068,.063,(.198,.399,.444))
    dish(stage,SMALL,(*PARK03[BIG][:2],.318),.149,.051,.073,(.744,.57,.325))
    p=dish(stage,FILT,(*PARK03[FILT][:2],.310),.121,.033,.053,(.257,.331,.352))
    for j in range(2):
        shape(stage,p,'lug%d'%j,(0.,(2*j-1)*.036,.013),(.010,.010,.008),(.65,.316,.069))
    for i in range(14):
        a=i*math.pi/7.
        shape(stage,p,'screen%d'%i,(.033*math.cos(a),.033*math.sin(a),.030),(.001,.009,.031),(.042,.053,.061),angle=a,contact=False)
    # The coloured rim tick is carried by the real filter. It turns from
    # -Y to +X at ninety degrees against the stationary slot marks.
    shape(stage,p,'lockTick',(0.,-.029,.0534),(.006,.009,.001),(.894,.449,.037),contact=False)
    back=stage.GetPrimAtPath('/World/'+LOW)
    for j in range(2):
        shape(stage,back,'lockMark%d'%j,(.100,.010*j-.088,.023),(.008,.006,.002),(.904,.412,.025),contact=False)
    dirty=[]
    captured=[]
    for i in range(12):
        dirty.append(shape(stage,p,'seed%d'%i,(.018*math.cos(i*2.40),.018*math.sin(i*2.40),.011+i*.002),
                           (.006,.011),(.569,.170,.042),contact=False))
        captured.append(shape(stage,box,'seed%d'%i,(.041*math.cos(i*2.40),.035*math.sin(i*2.40),.015+i*.0006),
                              (.006,.011),(.569,.170,.042),contact=False))
        captured[-1].MakeInvisible()
    return dirty,captured


def build05(stage):
    from ..services.bodies import shape
    stand(stage,.614,.576,.672,.681,.850)
    mat=body(stage,MAT,(.486,.811,.850))
    shape(stage,mat,'silicone',(0.,0.,.006),(.342,.144,.012),(.123,.219,.205))
    for i in range(17):
        shape(stage,mat,'stripe%d'%i,((i-8)*.019,0.,.012),(.004,.142,.0003),(.206,.309,.266),contact=False)
    for i,n in enumerate(ORDER05):
        if n in GLASS:
            dish(stage,n,HOME05[n],.151,.036,.104,(.511,.729,.783),glass=True)
        elif n in BOWLS:
            dish(stage,n,HOME05[n],.175,.056,.054,(.551,.616,.664) if i%2 else (.231,.380,.431))
        else:
            dish(stage,n,HOME05[n],.186,.072,.015,(.423,.447,.479))
    # Existing geometry on the tap and the curved pull extends beyond
    # the coarse original proxies. Give these outer metal surfaces contact.
    from pxr import UsdPhysics as P
    for name in ('tap/p682','tap/p683',*('washerDoor/p%d'%i for i in range(890,910))):
        P.CollisionAPI.Apply(stage.GetPrimAtPath('/World/'+name)).CreateCollisionEnabledAttr(True)
    # The programme mark is an in-world bezel near the native actuator.
    dial=stage.GetPrimAtPath('/World/washDial')
    shape(stage,dial,'index',(.029,0.,.015),(.003,.004,.014),(.971,.716,.094),contact=False)
    ring=body(stage,'ProgramMarks',(-.053,-.312,.829))
    for i,angle in enumerate((0.,17.,34.,48.,72.,72.*CYCLE)):
        phi=math.radians(angle)
        c=(.974,.650,.043) if i==5 else (.545,.563,.570)
        tick=shape(stage,ring,'mark%d'%i,(0.,-.032*math.sin(phi),.032*math.cos(phi)),
                   (.002,.005 if i==5 else .0025,.010 if i==5 else .007),c,contact=False)
        # Rotate in the plane of the bezel before applying the rectangular
        # mark's local scale. Post-scale rotation shears the programme ticks.
        orientation=tick.AddRotateXOp()
        orientation.Set(angle)
        offset,scale,_=tick.GetOrderedXformOps()
        tick.SetXformOpOrder([offset,orientation,scale])


def exposed(r):
    x,y=r['xyz_m'][BIG],r['xyz_m'][SMALL]
    return math.dist(x[:2],y[:2])>.120 and all(up(r,n)<-.97 and impulse(r,n,LOW)>.001 for n in (BIG,SMALL))


def locked(r):
    p=np.array(r['xyz_m'][LOW])+np.array([.051,-.083,0.])
    return dist(r,FILT,p)<.010 and abs(r['rot'][FILT][0][1])>.966 and up(r,FILT)>.97 and impulse(r,FILT,LOW)>.001


def arm_gap(r):
    p=np.asarray(r['xyz_m'][LADLE])+np.asarray(r['rot'][LADLE])@[0.,0.,-.10]
    return 1000.*max(p[2]-.254,math.dist(p[:2],ARM03[:2])-.249)


# Turn a measured closed-door pose into the actual tongue insertion, in mm.
# A 16 mm steel tongue extends from the back of the 44 mm door slab. The
# strike sits 9 mm proud of the cabinet. Maximum insertion at the stop is
# 4 mm. The receiver's central slot remains an open channel.
TAB=(-.015,0.,.700)
STRIKE=(-1.364,.511,.852)


def build_catch(stage):
    from ..services.bodies import shape
    door=stage.GetPrimAtPath('/World/WashDoor')
    metal=(.428,.460,.464)
    shape(stage,door,'latchTongue',(-.007,0.,.700),(.016,.024,.006),metal)
    plate=body(stage,'WashStrike',STRIKE)
    for i,side in enumerate((-1.,1.)):
        shape(stage,plate,'cheek%d'%i,(-.0045,side*.017,0.),(.009,.005,.019),metal)
        shape(stage,plate,'lip%d'%i,(-.0045,0.,side*.0075),(.009,.029,.004),metal)
    try:
        from pxr import PhysxSchema
    except ImportError:
        return
    # Millimetre insertion occurs at velocities below the door's default
    # sleep threshold. The moving door must remain observable after release.
    PhysxSchema.PhysxRigidBodyAPI.Apply(door).CreateSleepThresholdAttr(0.)


def insertion(r):
    p=np.asarray(r['xyz_m']['WashDoor'])+np.asarray(r['rot']['WashDoor'])@TAB
    x,y,z=np.asarray(STRIKE)-p
    if abs(y)>.0025 or abs(z)>.0025:
        return 0.
    return max(0.,float(x)*1000.)


def machine_state(a,r):
    xyz=r['xyz_m']
    extensions=[abs(xyz[n][0]-a.orig[n][0]) for n in a.racks]
    angle=r['raw'][a.door]*a.span
    shut=angle<1.8 and max(extensions)<.005
    dial=r['fraction'][a.dial]
    return angle,extensions,shut,dial


class Action:
    complete=True
    def __new__(cls,key,b,spec):
        if key=='04M':
            from .stockpot import Pot
            return Pot(key,b,spec)
        return super().__new__(cls)

    def __init__(self,key,b,spec):
        self.b=b
        self.sort=key=='05M'
        self.racks=(LOW,HIGH) if self.sort else (LOW,)
        self.door,self.dial=b.fn['washer'],b.fn['washer_dial']
        self.tap=b.fn['tap'] if self.sort else b.fn['second_tap']['id']
        self.names=(self.door,self.dial,self.tap,ARM,*self.racks,*(ORDER05 if self.sort else (FILT,LADLE,SMALL,BIG)))
        self.limits=['Native door and cycle dial. Session sliding wire baskets and motorised spray hub. Bounded external dish handling.',
                     'Recirculation calibrated from measured rotor speed when the native washer is active. Spray visibility approximates nozzle jets.']
        self.total=0.
        self.last_angle=0.
        self.illegal=0.
        self.waste=0.
        self.filter_soil=2.1
        self.rinse=0.
        self.test=False
        self.v={n:0. for n in GLASS}
        self.flow={n:0. for n in GLASS}
        self.drained=dict.fromkeys(GLASS,0.)
        self.soil={n:.32 for n in GLASS}
        self.cracked=set()
        if self.sort:
            self.limits+=['Glass fracture estimated from peak impact and support impulses. Rinse and residual films use cup inventories, separate from the native sink ledger. Water weight loads the gripped glass. Rigid inertia stays dry.']
            self.pieces=[piece(n,'thin glass',151.,(.072,.072,.104)) for n in GLASS]+[
                         piece(n,'ramekin',175.,(.112,.112,.054)) for n in BOWLS]+[
                         piece(n,'metal plate',186.,(.144,.144,.015)) for n in PLATES]
        else:
            self.limits+=['Filter capture follows measured orientation over compost and position under the native secondary tap. Bayonet engagement estimated from lug angle and support, no separate lock spring.']
            self.pieces=[piece(FILT,'filter',121.,(.066,.082,.053)),piece(LADLE,'ladle',184.,(.247,.044,.113)),
                         piece(BIG,'large bowl',238.,(.136,.136,.063)),piece(SMALL,'inner bowl',149.,(.102,.102,.073))]

    def build(self,stage):
        split_racks(stage,self.b)
        if self.sort:
            build05(stage)
            self.films=film.build(stage,GLASS)
            self.fixed=fixed(stage,MAT)
        else:
            self.scraps,self.captured=build03(stage)
            build_catch(stage)
            self.limits.append('Visible latch tongue and slotted strike. Passive catch approximated by a bounded torsional return spring on the released door hinge.')
        # Shaft speed indication remains readable with the machine shut.
        from .readout import Meter
        pos=(-.033,-.171,.832) if self.sort else (.052,0.,.675)
        parent='/World' if self.sort else '/World/WashDoor'
        self.rpm_meter=Meter(stage,'PumpRpm',pos,scale=.48,up=False,color=(.096,.724,.754),parent=parent,suffix='r')
        from pxr import UsdGeom as G
        G.Xform(stage.GetPrimAtPath(parent+'/PumpRpm')).AddRotateZOp().Set(90.)
        self.motor,self.drops=spin(stage,(-.391,-.148,.189) if self.sort else ARM03,.167 if self.sort else .227)

    def initialize(self,t):
        from pxr import UsdPhysics as P
        self.orig={n:tuple(t.k.read(n)[0]) for n in self.racks}
        self.drives={n:P.DriveAPI.Get(t.k.stage.GetPrimAtPath('/World/'+n+'/guide'),'linear') for n in self.racks}
        d,p,lin,target=t.dev.joints[self.door]
        self.span=min(88.,float(d.GetPrim().GetAttribute('physics:upperLimit').Get()))
        t.dev.joints[self.door]=(d,p,lin,self.span)
        self.dial_span=abs(t.dev.joints[self.dial][3])

    def before(self,t):
        if not t.rows:
            return
        angle,_,shut,dial=machine_state(self,t.last)
        rpm=PUMP_RPM if shut and (self.test or dial>.25) else 0.
        self.motor.GetTargetVelocityAttr().Set(rpm*6.)

    def measure(self,t,r):
        r['appliance_revision']='05M-a-dual-rack' if self.sort else '03M-b-strike'
        levels(t,r,(self.door,self.dial,self.tap))
        xyz=r['xyz_m']
        angle,extensions,shut,dial=machine_state(self,r)
        q=r['rot'][ARM]
        psi=math.atan2(q[1][0],q[0][0])
        delta=(psi-self.last_angle+math.pi)%(2*math.pi)-math.pi if t.rows else 0.
        self.last_angle=psi
        speed=abs(math.degrees(delta))/.05
        if shut and speed<400:
            self.total+=abs(math.degrees(delta))
        running=t.model.wash_s>0 and dial>.25
        pump=min(1.,speed/(6.*PUMP_RPM))*48. if running else 0.
        if not shut:
            self.illegal+=.05*pump
        r['temperature_C'].update({n:(t.model.wash_C if n in (ARM,self.door) else 22.) for n in self.names if n not in self.racks})
        r['pieces']=self.pieces
        r['metrics']=dict(door_deg=angle,rack_extension_mm=1000.*max(extensions),latch_depth_mm=max(0.,4.-math.sin(math.radians(angle))*700.) if self.sort else insertion(r),
            rotor_target_deg_s=float(self.motor.GetTargetVelocityAttr().Get()),
            spray_ml_s=pump,machine_flow_ml_s=pump,arm_travel_deg=self.total,arm_speed_deg_s=speed,
            wash_s=t.model.wash_s,fill_ml=t.model.wash_ml,unlatched_flow_ml=self.illegal,dial=dial,
            supply_ml_s=t.model.water_flow)
        r['metrics']['rotor_rpm_display']=self.rpm_meter.publish(min(999.,speed/6.))
        if self.sort:
            self.data05(t,r)
        else:
            self.data03(t,r)

    def data03(self,t,r):
        m=r['metrics']
        xyz=r['xyz_m']
        f=xyz[FILT]
        if up(r,FILT)<-.65 and math.dist(f[:2],BIN03[:2])<.041 and 1.015<f[2]<1.23:
            amount=max(0.,min(self.filter_soil-.16,.05*3.1))
            self.filter_soil-=amount
            self.waste+=amount
        if up(r,FILT)>.96 and dist(r,FILT,FILL03)<.033:
            inp=.05*t.model.water_flow
            self.rinse+=inp
            self.filter_soil*=math.exp(-inp/31.)
        over=math.dist(xyz[SMALL][:2],xyz[BIG][:2])<.08
        m.update(filter_scraps_g=self.filter_soil,waste_g=self.waste,filter_lift_mm=1000.*(f[2]-.307),
                 filter_rinse_ml=self.rinse,arm_clearance_mm=arm_gap(r),lock_depth_mm=7. if locked(r) else 0.,
                 nested_depth_mm=1000.*max(0.,.063-abs(xyz[BIG][2]-xyz[SMALL][2])) if over else 0.,
                 min_exposure_pct=exposure(r) if exposed(r) else 0.)
        r['aliases']={LOW:'rack',FILT:'filter',LADLE:'ladle',BIG:'bowl_a',SMALL:'bowl_b'}
        r['zones']={'rack':dict(body=LOW,inside_m=[.351,.321,.212],offset_m=[-.066,0.,.106])}
        r['policy_zones']={}
        r['policy_pieces']={}

    def data05(self,t,r):
        m=r['metrics']
        xyz=r['xyz_m']
        out={}
        for n in GLASS:
            qin,qout=film.pour(xyz[n],r['rot'][n],t.model.water_flow,self.v[n])
            self.flow[n]+=qin
            self.drained[n]+=qout
            self.v[n]+=qin-qout
            out[n]=qout/.05
            self.soil[n]*=math.exp(-qin/27.)
            if held(r,n):
                t.grip.payload_kg=.001*self.v[n]
            if impulse(r,n)>.51:
                self.cracked.add(n)
        m.update(glasses_dirty=sum(x>.02 for x in self.soil.values()),
                 bowls_unloaded=sum(impulse(r,n,HIGH)==0 for n in BOWLS),
                 plates_unloaded=sum(impulse(r,n,LOW)==0 for n in PLATES),
                 min_glass_rinse_ml=min(self.flow.values()),max_glass_soil_g=max(self.soil.values()),
                 min_glass_tilt_deg=min(tilt(r,n) for n in GLASS),puddle_ml=sum(self.v.values()),
                 upper_items=sum(impulse(r,n,HIGH)>.001 for n in BOWLS),lower_items=sum(impulse(r,n,LOW)>.001 for n in PLATES),
                 arm_clearance_mm=1000.*(xyz[LOW][2]-.008-xyz[ARM][2]-.0095),
                 cycle_angle_error_deg=abs(r['raw'][self.dial]-CYCLE)*self.dial_span,
                 glass_in_machine=sum(xyz[n][0]<-.14 and -.352<xyz[n][1]<.057 and xyz[n][2]<.782 for n in GLASS),
                 glass_exit_ml_s=out,glass_drained_ml=self.drained.copy(),
                 fractured_rims=len(self.cracked),glass_water_ml=self.v.copy(),glass_soil_g=self.soil.copy(),glass_rinse_ml=self.flow.copy())
        r['aliases']={LOW:'rack_low',HIGH:'rack_high',MAT:'mat',GLASS[0]:'glass_a',GLASS[1]:'glass_b'}
        r['contact_aliases']={LOW:['lower'],HIGH:['upper']}
        r['zone_members']={'lower':PLATES,'upper':BOWLS}
        xyz.update(self.fixed)
        def rack_center(n):
            return np.asarray(xyz[n])+np.asarray(r['rot'][n])@[-.066,0.,.095]
        r['zones']={'upper':zone(rack_center(HIGH),(.350,.316,.19)),
                    'lower':zone(rack_center(LOW),(.350,.316,.19)),
                    'mat':zone((.486,.811,.921),(.342,.144,.118))}
        r['policy_zones']={n:v['inside_m'] for n,v in r['zones'].items()}
        r['policy_pieces']={}
        for n,v in r['zones'].items():
            xyz[n]=v['center_m']
        for kind,members,prefix in [('glass',GLASS,'glass'),('bowl',BOWLS,'b'),('plate',PLATES,'p')]:
            for i,n in enumerate(members):
                p=next(d for d in self.pieces if d['id']==n)
                label=r['aliases'].setdefault(n,n.lower())
                r['policy_pieces'][label]=policy(kind,prefix+str(i+1),p['mass_g'],p['dimensions_m'])
                xyz[label]=shifted(r,n,(0.,0.,p['dimensions_m'][2]/2))

    def publish(self,t):
        t.dev.publish()
        for jet in self.drops:
            jet.MakeVisible() if t.last['metrics']['spray_ml_s']>0 else jet.MakeInvisible()
        if self.sort:
            film.publish(self.films,t.last)
        else:
            for i,s in enumerate(self.captured):
                s.MakeVisible() if i<round(self.waste*12./2.1) else s.MakeInvisible()
            for i,s in enumerate(self.scraps):
                s.MakeVisible() if i<round(self.filter_soil*12./2.1) else s.MakeInvisible()

    def view(self,t):
        ph=t.last['phase']
        if ph in ('start_cycle','spin_test','wash'):
            return ((-.040,-.225,.825),(.392,.085,.091),55.) if self.sort else ((-1.282,.611,.85),(.448,-.075,.095),63.)
        if self.sort:
            active=t.last.get('held')
            if active in GLASS and ph in ('glass','drain'):
                target=t.last['xyz_m'][active]
                return target,(.221,-.368,.308),68.
            if active in (*PLATES,*BOWLS) and ph.startswith(('take_','invert_','insert_','stack_')):
                x,y,z=t.last['xyz_m'][active]
                return (x,y,z),(.399,.194,.457),68.
            if ph in ('reset','idle','drain','on_mat'):
                return (.542,.626,.872),(.231,-.413,.770),69.
            if ph in ('rinse','pour_back','glass'):
                return (-.371,.442,.880),(.392,-.314,.350),66.
            return (-.014,-.148,.444),(.718,.344,.533),72.
        if ph=='latch':
            return (-1.322,.234,.841),(.158,-.103,.034),53.
        if ph=='twist_lock':
            return (-1.065,.438,.324),(.19,-.128,.351),59.
        if ph in ('empty_filter','discard'):
            return BIN03,(.317,-.153,.376),73.
        if ph in ('rinse','drip'):
            return FILL03,(.361,-.201,.239),71.
        return (-1.256,.542,.347),(.610,.318,.387),70.

    def slide(self,t,n,out):
        slide(t,self.drives[n],n,.42 if out else 0.)

    def sort_load(self,t,dry_rinse=False):
        for n in GLASS:
            grasp(t,n,(.025,.025,.044),8.)
            for p in [(*HOME05[n][:2],1.102),(.084,.444,1.102),(-.287,.444,1.102),(-.287,.444,.816),SINK05]:
                travel(t,'glass',p)
            drive(t,self.tap,0. if dry_rinse and n==GLASS[-1] else .8,'rinse',35)
            drive(t,self.tap,0.,'rinse',31)
            travel(t,'pour_back',(-.270,.444,.834))
            travel(t,'pour_back',(-.270,.444,.834),FLIP,sec=1.83)
            t.tick('pour_back',24)
            travel(t,'drain',(-.270,.444,1.105))
            p=BAY05[n]
            travel(t,'drain',(*p[:2],1.105))
            travel(t,'on_mat',(*p[:2],p[2]+.107))
            let_go(t,'on_mat')
        t.mark('clean_glass')
        drive(t,self.door,1.,'open',46)
        for names,rack in ((PLATES,LOW),(BOWLS,HIGH)):
            self.slide(t,rack,True)
            for n in names:
                p=SLOT05[n]
                z=.054 if rack==HIGH else .015
                grasp(t,n,PADS if rack==HIGH else (.043,.043,.007),8.)
                travel(t,'take_'+n,(*HOME05[n][:2],1.142))
                travel(t,'invert_'+n,(.340,.066,1.104),FLIP,sec=1.75)
                travel(t,'insert_'+n,(.26,p[1],1.104))
                travel(t,'insert_'+n,(.26,p[1],p[2]+z+.088))
                travel(t,'insert_'+n,(p[0]+.42,p[1],p[2]+z+.088))
                travel(t,'stack_'+n,(p[0]+.42,p[1],p[2]+z+.003))
                let_go(t,'stack_'+n)
            t.mark('loaded_'+rack)
            self.slide(t,rack,False)

    def restore(self,t,dry_rinse=False):
        drive(t,self.door,1.,'open',47)
        self.slide(t,LOW,True)
        grasp(t,FILT,(.022,.022,.027),7.)
        p=(*BIN03[:2],1.08)
        for x in [(-1.06,.428,.517),(-1.06,.428,1.08),p]:
            travel(t,'empty_filter',x)
        travel(t,'discard',p,FLIP,sec=1.78)
        t.tick('discard',19)
        t.mark('dump')
        travel(t,'rinse',(-1.137,1.375,1.038),np.eye(3),sec=2.48)
        travel(t,'rinse',FILL03)
        drive(t,self.tap,0. if dry_rinse else .85,'rinse',38)
        drive(t,self.tap,0.,'drip',28)
        for x in [(-1.153,1.455,1.02),(-1.06,.428,1.088),(-1.06,.428,.424)]:
            travel(t,'return_filter',x)
        orient=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        travel(t,'twist_lock',(-1.062,.428,.328),orient,sec=1.36)
        travel(t,'twist_lock',(-1.062,.428,.310))
        let_go(t,'twist_lock')
        grasp(t,LADLE,(.085,.008,.005),9.)
        for x in [(-1.143,.708,.539),(-1.143,.708,1.157),(*STOW03[:2],1.157),STOW03]:
            travel(t,'clear_arm',x)
        let_go(t,'clear_arm')
        for n,h in ((SMALL,.073),(BIG,.063)):
            grasp(t,n,(.033,.033,.026),8.)
            travel(t,'separate',(-1.138,.584,.592))
            x,y,z=PARK03[n]
            travel(t,'expose',(x+.42,y,.628),FLIP,sec=1.85)
            travel(t,'expose',(x+.42,y,z+h+.003))
            let_go(t,'expose')
        t.mark('restored')
        self.slide(t,LOW,False)

    def execute(self,t,*,dry_rinse=False):
        (self.sort_load if self.sort else self.restore)(t,dry_rinse)
        for n,d in self.drives.items():
            d.GetStiffnessAttr().Set(0.)
            d.GetDampingAttr().Set(22.)
            t.targets.pop(n,None)
        drive(t,self.door,0.,'shut',54)
        if not self.sort:
            # The native balanced door already has a zero-target return
            # spring. In the engaged zone the catch stiffens it. Release
            # operator commands before arming the pump. The passive spring
            # has a fixed rest angle and a 6 Nm force limit.
            t.release()
            if insertion(t.last)>.1:
                hinge=t.dev.joints[self.door][0]
                hinge.GetStiffnessAttr().Set(36.)
                hinge.GetDampingAttr().Set(5.4)
                hinge.GetMaxForceAttr().Set(6.)
                t.tick('latch',20)
                t.mark('catch')
            if insertion(t.last)<2.:
                t.warnings.append('latch did not engage')
                return
        if max(machine_state(self,t.last)[1])>.006 or t.last['fraction'][self.door]!=0:
            t.warnings.append('mechanical interlock')
            return
        self.test=True
        t.targets[ARM]=PUMP_RPM*6.
        t.tick('spin_test',39)
        t.targets.pop(ARM,None)
        self.test=False
        drive(t,self.dial,CYCLE,'start_cycle',52)
        t.release()
        t.tick('wash',35)
        t.mark('wash')


def slide(t,d,n,pos):
    from ..services.loads import smooth
    start=float(d.GetTargetPositionAttr().Get())
    d.GetStiffnessAttr().Set(1050.)
    d.GetDampingAttr().Set(64.)
    for j in range(52):
        target=start+(pos-start)*smooth((j+1)/52)
        d.GetTargetPositionAttr().Set(target)
        t.targets[n]=target
        t.tick('withdraw' if pos else 'retract')
    t.tick('settle',14)


def score(key,rows):
    if key=='04M':
        from .stockpot import score as check
        return check(rows)
    end=rows[-20:]
    m=end[-1]['metrics']
    out=dict(extended=max(r['metrics']['rack_extension_mm'] for r in rows)>389.,
             spin=m['arm_travel_deg']>=330.,
             interlock=m['unlatched_flow_ml']<1.,
             start_closed=all(r['metrics']['door_deg']<2 and r['metrics']['rack_extension_mm']<5.
                 and r['metrics']['spray_ml_s']>=30. and r['metrics']['supply_ml_s']==0. for r in end),
             fill=m['wash_s']>=2. and m['fill_ml']>=24.)
    if key=='05M':
        for n in GLASS:
            out['balance_'+n]=all(abs(r['metrics']['glass_rinse_ml'][n]-r['metrics']['glass_drained_ml'][n]
                                           -r['metrics']['glass_water_ml'][n])<.001 for r in rows)
            out['under_tap_'+n]=consecutive(rows,lambda r:r['metrics']['supply_ml_s']>30. and
                film.under_jet(r['xyz_m'][n],r['rot'][n]) and held(r,n),15)
            out['decant_'+n]=any(r['metrics']['glass_exit_ml_s'][n]>5. and
                tilt(r,n)>25. and held(r,n) and -.60<r['xyz_m'][n][0]<-.115 for r in rows)
        out.update(washed=m['min_glass_rinse_ml']>=75 and m['max_glass_soil_g']<.02,
                   drained=m['puddle_ml']<2. and m['min_glass_tilt_deg']>=160.,
                   delicate=all(not r['metrics']['glass_in_machine'] and not r['metrics']['fractured_rims'] for r in rows),
                   program=all(r['metrics']['cycle_angle_error_deg']<3. for r in end))
        for n in ORDER05:
            s=MAT if n in GLASS else LOW if n in PLATES else HIGH
            out['loaded_'+n]=all(impulse(r,n,s)>.001 and up(r,n)<-.95 and dist(r,n,end[-1]['xyz_m'][n])<.003 for r in end)
            out['moved_'+n]=any(held(r,n) and r['xyz_m'][n][2]>1.018 for r in rows)
    else:
        out.update(latched=all(insertion(r)>=2. for r in end)
                   and all(insertion(r)>=2. for r in rows if r['metrics']['spray_ml_s']>=30.),
                   blocked=rows[0]['metrics']['arm_clearance_mm']<=0 and rows[0]['metrics']['nested_depth_mm']>10.,
                   clean=m['filter_rinse_ml']>80 and m['filter_scraps_g']<.05 and m['waste_g']>.9,
                   captured=any(held(r,FILT) and up(r,FILT)<-.9 and math.dist(r['xyz_m'][FILT][:2],BIN03[:2])<.04 for r in rows),
                   locked=all(locked(r) for r in end),exposed=all(exposed(r) for r in end),
                   clear=stable(end,LADLE,STOW03,.025) and touched(end,LADLE,'LadleCradle') and m['arm_clearance_mm']>5.,
                   release_test=any(r['metrics']['arm_travel_deg']>330 and r['metrics']['dial']==0. for r in rows))
    return out


def exposure(r):
    # Vertical jet rays sampled through the two measured bowl mouths. Rack wire
    # strips lie at y=±155 mm in 19.375 mm increments with a 5 mm diameter.
    rack=np.asarray(r['xyz_m'][LOW])
    values=[]
    for n,radius in ((BIG,.064),(SMALL,.047)):
        Q=np.asarray(r['rot'][n])
        center=np.asarray(r['xyz_m'][n])
        hits=0
        for i in range(121):
            phi=i*2.39996
            a=radius*math.sqrt((i+.5)/121)
            x,y,_=center+Q@[a*math.cos(phi),a*math.sin(phi),.063 if n==BIG else .073]
            wire=round((y-rack[1])/.019375)*.019375
            if abs(y-rack[1]-wire)>.0025 and math.dist((x,y),ARM03[:2])<.227:
                hits+=1
        values.append(100.*hits/121.)
    return min(values)
