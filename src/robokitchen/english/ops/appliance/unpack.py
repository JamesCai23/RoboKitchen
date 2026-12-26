"""A fold-flat, four-panel shopping bag on a packing cart in native Kitchen 01.

The scene's archived deformable tote and contents stay intact. This independent
bag has load-bearing panel hinges and a flexible-liner approximation. Door motion
uses the native refrigerator torque drive. No actor pose writes after reset.
"""
from __future__ import annotations
import math
import numpy as np
from .common import fixed,shifted

from .common import (body,carry,consecutive,dist,first,grasp,held,impulse,let_go,
                     piece,policy,stable,tilt,touched,travel,up,wake,zone)
from .washer import stand

BASE='FoldingBase'
PANELS=('WestPanel','EastPanel','NorthPanel','SouthPanel')
EGGS=tuple('MarketEgg%d'%i for i in range(6))
TOM=tuple('VineTomato%d'%i for i in range(4))
BOWL='ProduceBowl'
BREAD='SeedLoaf'
BIN='BreadKeeper'
STOW='FoldShelf'
STOP='BagBrace'
DOOR='fridge'
GOODS=(*EGGS,*TOM,BREAD)
Z=.803
ORIGIN=(-.328,-2.952,Z)
BAY=(.198,-2.952,Z+.010)
DISH=(-.855,-2.790,Z)
BOWL0=(-.754,-2.804,Z)
BINPOS=(-.841,-3.112,Z+.010)
MASS={**dict.fromkeys(EGGS,.056),**dict.fromkeys(TOM,.096),BREAD:.312}
START={**{n:(ORIGIN[0]+(i-2.5)*.062,ORIGIN[1]+.096,Z+.037) for i,n in enumerate(EGGS)},
       **{n:(ORIGIN[0]+(i-1.5)*.09,ORIGIN[1]+.006,Z+.043) for i,n in enumerate(TOM)},
       BREAD:(ORIGIN[0],ORIGIN[1]-.087,Z+.012)}
SLOTS={n:(-1.462,-2.372+.050*i,.821) for i,n in enumerate(EGGS)}
TLOC={n:(DISH[0]+(i%2-.5)*.074,DISH[1]+(i//2-.5)*.074,Z+.041) for i,n in enumerate(TOM)}
SENSOR='rim_support_N'


def socket(stage,p,name,offset,r,z):
    from ..services.bodies import shape
    for j in range(8):
        a=j*math.pi/4.
        shape(stage,p,name+'_%d'%j,(offset[0]+r*math.cos(a),offset[1]+r*math.sin(a),z),
              (.003,.700*r,.015),(.529,.431,.285),angle=a)


def grocery(stage,n):
    from ..services.bodies import shape
    from pxr import Gf,UsdGeom as G,UsdPhysics as P
    p=body(stage,n,START[n],MASS[n])
    if n==BREAD:
        from .foodshape import loaf
        return loaf(stage,p)
    if n in EGGS:
        from .foodshape import egg
        egg(stage,p,EGGS.index(n))
        return
    shell=G.Sphere.Define(stage,p.GetPath().AppendChild('shell'))
    shell.CreateRadiusAttr(.029)
    color=(.591+.061*TOM.index(n),.035,.013)
    shell.CreateDisplayColorAttr([color])
    P.CollisionAPI.Apply(shell.GetPrim())
    for i in range(5):
        a=i*2*math.pi/5
        shape(stage,p,'leaf%d'%i,(.006*math.cos(a),.006*math.sin(a),.028),
              (.018,.004,.002),(.098,.201,.026),angle=a,contact=False)


def hinge(stage,idx):
    from ..services.bodies import shape
    from pxr import Gf,UsdPhysics as P
    n=PANELS[idx]
    lateral=idx<2
    sign=-1 if idx in (1,3) else 1
    offset=(-sign*.226,0.,.017) if lateral else (0.,sign*.151,.029)
    p=body(stage,n,np.add(ORIGIN,offset),.061)
    color=(.331,.186,.053) if lateral else (.173,.340,.260)
    dims=(.006,.280,.132) if lateral else (.457,.006,.119)
    shape(stage,p,'weave',(0.,0.,dims[2]/2),dims,color)
    for j in range(2):
        size=(.007,.276,.006) if lateral else (.454,.009,.005)
        shape(stage,p,'piping%d'%j,(0.,0.,.004+j*(dims[2]-.008)),size,(.601,.478,.311),contact=False)
    if not lateral:
        for j in range(2):
            shape(stage,p,'webbing%d'%j,((2*j-1)*.069,sign*.0031,.054),(.023,.002,.109),
                  (.802,.656,.411),contact=False)
        shape(stage,p,'strap',(0.,sign*.0031,.107),(.151,.002,.021),(.802,.656,.411),contact=False)
    hinge=P.RevoluteJoint.Define(stage,p.GetPath().AppendChild('crease'))
    hinge.CreateBody0Rel().SetTargets([stage.GetPrimAtPath('/World/'+BASE).GetPath()])
    hinge.CreateBody1Rel().SetTargets([p.GetPath()])
    hinge.CreateAxisAttr('Y' if lateral else 'X')
    hinge.CreateLocalPos0Attr(Gf.Vec3f(*offset))
    hinge.CreateLocalPos1Attr(Gf.Vec3f(0.))
    hinge.CreateLowerLimitAttr(-4. if sign==1 else -90.)
    hinge.CreateUpperLimitAttr(90. if sign==1 else 4.)
    motor=P.DriveAPI.Apply(hinge.GetPrim(),'angular')
    motor.CreateMaxForceAttr(.34)
    motor.CreateTargetVelocityAttr(0.)
    motor.CreateStiffnessAttr(4.1)
    motor.CreateDampingAttr(.091)
    motor.CreateTargetPositionAttr(-3.95*sign if not lateral else 0.)
    return motor,sign


def bag(stage):
    from ..services.bodies import shape
    base=body(stage,BASE,ORIGIN,.343)
    shape(stage,base,'board',(0.,0.,.005),(.464,.316,.010),(.151,.259,.208))
    # Shallow wells arrest rolling stock and fit below the folded panel stops.
    for i,n in enumerate((*EGGS,*TOM)):
        dx,dy,_=np.subtract(START[n],ORIGIN)
        radius=.021 if n in EGGS else .029
        for j in range(6):
            a=math.pi*j/3.
            shape(stage,base,'cup%d_%d'%(i,j),(dx+radius*math.cos(a),dy+radius*math.sin(a),.012),
                  (.005,radius*.75,.004),(.332,.275,.115),angle=a)
    support=body(stage,STOP,ORIGIN)
    for i in range(2):
        s=2*i-1
        shape(stage,support,'post%d'%i,(-.170,s*.170,.072),(.018,.018,.144),(.287,.290,.275))
        shape(stage,support,'bar%d'%i,(0.,s*.165,.132),(.36,.010,.017),(.334,.351,.333))
    return [hinge(stage,i) for i in range(4)]


def tray(stage,n,p,w,d):
    from ..services.bodies import shape
    container=body(stage,n,(*p[:2],Z))
    wood=(.413,.239,.111) if n==BIN else (.084,.178,.167)
    shape(stage,container,'floor',(0.,0.,.005),(w,d,.010),wood)
    height=.109 if n==BIN else .038
    for j in range(2):
        shape(stage,container,'a%d'%j,((2*j-1)*(w*.5-.004),0.,height/2),(.008,d,height),wood)
        shape(stage,container,'b%d'%j,(0.,(2*j-1)*(d*.5-.004),height/2),(w-.016,.008,height),wood)


def stores(stage):
    from ..services.bodies import shape,wall
    for i,n in enumerate(EGGS):
        pos=SLOTS[n]
        p=body(stage,'Socket%d'%i,(*pos[:2],.812))
        shape(stage,p,'foot',(0.,0.,.0045),(.024,.009),(.659,.714,.673))
        socket(stage,p,'ring',(0.,0.),.0225,.0165)
    bowl=body(stage,BOWL,(*BOWL0[:2],Z+.001),.294)
    shape(stage,bowl,'crock',(0.,0.,.006),(.120,.012),(.185,.348,.395))
    wall(stage,bowl,.112,.012,.056,.008,(.256,.454,.521),n=28)
    for i in range(4):
        socket(stage,bowl,'well%d'%i,((i%2-.5)*.074,(i//2-.5)*.074),.033,.0195)
    # The panel's closed inside face is x=-1.226 m. A half-millimetre
    # raised rubber snubber creates a real seal contact, clear of door liners.
    seal=body(stage,'SealStop',(-1.2345,-2.421,.722))
    shape(stage,seal,'bumper',(0.,0.,0.),(.018,.012,.103),(.091,.097,.104))
    tray(stage,BIN,BINPOS,.324,.195)
    tray(stage,STOW,BAY,.522,.369)


def in_bag(r,n):
    p=np.asarray(r['xyz_m'][n])-r['xyz_m'][BASE]
    return abs(p[0])<.224 and abs(p[1])<.147 and -.002<p[2]<.155


def folded(r):
    p=r['xyz_m']
    return 1000.*max(p[n][2]-p[BASE][2]+abs(up(r,n))*(.132 if i<2 else .119)+.004 for i,n in enumerate(PANELS))


def supported(r):
    return sum(impulse(r,n,STOP) for n in PANELS[2:])/.05


class Action:
    complete=True
    names=(BASE,*PANELS,*GOODS,BOWL,DOOR)
    limits=['Additional reusable bag with four hinged load-bearing fabric panels and 0.34 Nm folding drives. It does not replace or alter the archived tote. No continuum cloth.',
            'Six loose eggs use the visible 40 x 40 x 49 mm convex shells as colliders, fracture and bread compression use contact-load estimates. The loaf is a rigid convex crust with surface sesame embedding driven by measured load. Bread and fracture limits are proxies.',
            'Bounded spring guidance and native refrigerator torque drive. No autonomous robot handling.']
    def __init__(self,key,b,spec):
        spec.pop('food',None)
        self.broken=set()
        self.step_loss=0
        self.compression=0.
        self.high=0.
        self.held_miss=0
        self.extraction=set()
        self.temperatures=dict.fromkeys(GOODS,19.)
        self.pieces=[piece(n,'egg',56.,(.040,.040,.049)) for n in EGGS]+[
            piece(n,'tomato',96.,(.058,.058,.058)) for n in TOM]+[
            piece(BREAD,'seed loaf',312.,(.210,.080,.079)),piece(BASE,'foldable bag base',343.,(.464,.316,.010)),
            piece(BOWL,'tomato bowl',294.,(.240,.240,.056))]
        self.zones={'tomato_bowl':dict(body=BOWL,inside_m=[.223,.223,.083],offset_m=[0.,0.,.0535]),
                    'bag':dict(body=BASE,inside_m=[.448,.296,.146],offset_m=[0.,0.,.083]),
                    'bread_bin':zone((*BINPOS[:2],BINPOS[2]+.05),(.308,.179,.10)),
                    'bag_slot':zone((*BAY[:2],BAY[2]+.022),(.506,.353,.044))}
        for i,n in enumerate(EGGS):
            self.zones['socket_'+str(i)]=zone((*SLOTS[n][:2],SLOTS[n][2]+.023),(.048,.048,.058))

    def build(self,stage):
        # Match the loaded room's 27 mm visible grip. The original 30 mm
        # pull proxy extends 3 mm beyond the outer face of the grip.
        from pxr import Gf,UsdGeom as G
        handle=G.Cylinder(stage.GetPrimAtPath('/World/fridge/pull_0843'))
        handle.GetRadiusAttr().Set(.0135)
        handle.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(-.744,-.0855,.16))
        stand(stage,-.286,-2.966,1.58,.715,Z)
        self.drives=bag(stage)
        stores(stage)
        self.fixed=fixed(stage,BIN,STOW,*("Socket"+str(i) for i in range(6)))
        for n in GOODS:
            op=grocery(stage,n)
            if n==BREAD:
                self.skin=op

    def measure(self,t,r):
        from robokitchen.scenes.kitchen.live import opening
        pos=r['xyz_m']
        pos.update(self.fixed)
        angle=opening(t.dev.rest[DOOR],np.asarray(r['rot'][DOOR]),2,107.)
        support=supported(r)
        if t.rows:
            self.step_loss=0 if support>.12 else self.step_loss+1
            for n in GOODS:
                if n not in self.extraction and in_bag(t.last,n) and not in_bag(r,n):
                    self.extraction.add(n)
                    if self.step_loss>2:
                        self.held_miss+=1
            for n in EGGS:
                if impulse(r,n)>.218:
                    self.broken.add(n)
            # Normal load acting through a 1.35 kN/m crumb and a 95 ms relaxation.
            compression=100.*impulse(r,BREAD)/(.05*1350.*.079)
            self.compression+=(compression-self.compression)*(1.-math.exp(-.05/.095))
            self.high=max(self.high,self.compression)
            for n in GOODS:
                self.temperatures[n]+=.05*((4. if pos[n][0]<-1.372 else 22.)-self.temperatures[n])/140.
        r['temperature_C'].update(self.temperatures)
        r['pieces']=self.pieces
        r['zones']=self.zones
        r['appliance_revision']='01E-c-crust'
        # The load zone is rigidly attached to the base. The north flap moves
        # independently, contributes support, and is not the bag origin.
        r['aliases']={BREAD:'loaf',BASE:'bag_fabric',DOOR:'fridge_door',BOWL:'tomato_bowl',BIN:'bread_bin',STOW:'bag_slot',
                      **{'Socket'+str(i):'socket_'+str(i) for i in range(6)}}
        r['contact_aliases']={BASE:['bag']}
        r['policy_zones']={n:d['inside_m'] for n,d in self.zones.items()}
        for n,d in self.zones.items():
            if 'body' in d:
                pos[n]=(np.asarray(pos[d['body']])+np.asarray(r['rot'][d['body']])@d['offset_m']).tolist()
            else:
                pos[n]=d['center_m']
        pos['loaf']=shifted(r,BREAD,(0.,0.,.0395))
        pos['bag_fabric']=shifted(r,BASE,(0.,0.,.005))
        pos['fridge_door']=shifted(r,DOOR,(-.784,0.,0.))
        r['policy_pieces']={**{n:policy('egg','bag',56.,(.04,.04,.049)) for n in EGGS},
                            **{n:policy('tomato','bag',96.,(.058,.058,.058)) for n in TOM},
                            'loaf':policy('loaf','bag',312.,(.210,.080,.079)),
                            'bag_fabric':policy('bag_fabric','bag',343.,(.464,.316,.01))}
        def north(i):
            n=PANELS[i]
            return pos[n][1]+r['rot'][n][1][2]*.119
        r['metrics']=dict(door_deg=angle,gasket_gap_mm=.805*1000.*math.sin(math.radians(angle)),
            rim_support_N=support,bag_opening_mm=1000.*abs(north(2)-north(3)),
            bag_load_g=1000.*sum(MASS[n] for n in GOODS if in_bag(r,n)),
            fold_height_mm=folded(r),counter_load_g=1000.*sum(MASS[n] for n in GOODS if impulse(r,n,'Staging')>.0001),
            bowl_tilt_deg=tilt(r,BOWL),egg_fractures=len(self.broken),loaf_compression_pct=self.high,
            current_compression_pct=self.compression,unsupported_extractions=self.held_miss,
            lifted_count=len(self.extraction),panel_deg=[tilt(r,n) for n in PANELS])

    def publish(self,t):
        from pxr import Gf
        t.dev.publish()
        # The visible hull remains the actual rigid collision crust. Only
        # the non-bearing grains settle into the crust under measured load.
        indentation=min(.00060,.000030*self.compression)
        for op,(x,y,z) in self.skin:
            op.Set(Gf.Vec3d(x,y,z-indentation))

    def view(self,t):
        phase=t.last['phase']
        if phase in ('open_cold','door_seal'):
            # Eye beyond both the latch-side sweep and the open door leaf.
            # The inner close-up is used only after measured opening.
            return (-1.10,-2.054,.851),(.666,-.725,.550),74.
        if phase=='sockets':
            return (-1.455,-2.194,.874),(.492,-.211,.177),63.
        if phase in ('reset','idle','support','open_bowl','fold','folded','stow','free_hold'):
            return (-.306,-2.954,.895),(.044,-.618,.960),79.
        if phase=='carry_eggs':
            return (-.824,-2.503,.905),(.54,-.716,.91),75.
        return (-.596,-2.983,.876),(.081,-.519,.848),68.

    def execute(self,t,*,counter_loaf=False):
        t.tick('support',15)
        carry(t,BOWL,(*DISH[:2],Z+.0025),(.071,.071,.011),'open_bowl',.079)
        t.dev.set(DOOR,.966)
        t.targets[DOOR]=.966
        t.tick('open_cold',76)
        if t.last['metrics']['door_deg']<85.:
            t.dev.free_door(DOOR)
            t.targets.clear()
            t.warnings.append('fridge door failed to clear egg approach')
            return
        for i,n in enumerate(EGGS):
            p=START[n]
            x,y,z=SLOTS[n]
            grasp(t,n,(.012,.012,0.),2.25)
            for q in [(*p[:2],1.098),(-.942,-2.615,1.119),(-1.111,y,1.086)]:
                travel(t,'carry_eggs',q,speed=.71)
            travel(t,'sockets',(x,y,.943))
            travel(t,'sockets',(x,y,z+.026),speed=.223)
            let_go(t,'sockets',7)
        t.mark('loaded')
        for n in TOM:
            p=START[n]
            grasp(t,n,(.016,.016,0.),4.)
            travel(t,'take_tomatoes',(*p[:2],1.115))
            travel(t,'tomato_bowl',(*TLOC[n][:2],1.097))
            travel(t,'tomato_bowl',(*TLOC[n][:2],TLOC[n][2]+.0018))
            let_go(t,'tomato_bowl')
        destination=(-.357,-3.219,Z+.001) if counter_loaf else (*BINPOS[:2],BINPOS[2]+.001)
        carry(t,BREAD,destination,(.069,.025,.029),'loaf',.237,limit=8.)
        t.dev.set(DOOR,0.)
        t.targets[DOOR]=0.
        t.tick('door_seal',89)
        t.dev.free_door(DOOR)
        t.targets.clear()
        for ids in ((0,1),(2,3)):
            for i in ids:
                drive,sign=self.drives[i]
                drive.GetTargetPositionAttr().Set(float(90*sign))
                t.targets[PANELS[i]]=float(90*sign)
            t.tick('fold',39)
        t.mark('folded')
        for drive,_ in self.drives:
            drive.GetStiffnessAttr().Set(0.)
        t.targets.clear()
        grasp(t,BASE,(.138,.102,.003),15.)
        t.grip.payload_kg=.244
        t.grip.virtual_payload=False
        travel(t,'stow',(*ORIGIN[:2],1.065))
        travel(t,'stow',(*BAY[:2],1.069))
        travel(t,'stow',(*BAY[:2],BAY[2]+.002))
        let_go(t,'stow')


def score(key,rows):
    end=rows[-20:]
    m=end[-1]['metrics']
    out=dict(full_bag=all(in_bag(rows[0],n) and touched(rows[1:11],n,BASE) for n in GOODS),
             support=consecutive(rows,lambda r:supported(r)>.2,9) and m['unsupported_extractions']==0,
             all_out=m['lifted_count']==11 and m['bag_load_g']==0.,
             fridge=max(r['metrics']['door_deg'] for r in rows)>85. and all(r['metrics']['gasket_gap_mm']<2. for r in end),
             no_damage=m['egg_fractures']==0 and m['loaf_compression_pct']<=15.,
             bowl=stable(end,BOWL,DISH,.018) and touched(end,BOWL,'Staging'),
             loaf=stable(end,BREAD,BINPOS,.017) and touched(end,BREAD,BIN),
             folded=stable(end,BASE,BAY,.022) and touched(end,BASE,STOW) and all(folded(r)<45. for r in end),
             order=first(rows,lambda r:r['metrics']['bag_load_g']==0)<first(rows,lambda r:folded(r)<45.))
    for n in GOODS:
        out['lift_'+n]=any(held(r,n) and r['xyz_m'][n][2]>=1.035 for r in rows)
    for i,n in enumerate(EGGS):
        pos=(*SLOTS[n][:2],SLOTS[n][2]+.0245)
        out['socket_'+n]=all(dist(r,n,pos)<.010 and impulse(r,n,'Socket'+str(i))>.001 for r in end)
    for n in TOM:
        out['bowl_'+n]=all(dist(r,n,TLOC[n])<.019 and impulse(r,n,BOWL)>.001 for r in end)
    return out
