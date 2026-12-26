"""Two different steamer inserts and a calibrated jug, or two moving measures across an aisle."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .services import liquid
from .motion import *
from . import soup_skin
from .faucet import intercept
J='GlassJug';C='Graduate';D='DryPad'
I=['SteamInsert0','SteamInsert1'];L=['Lid0','Lid1']
IP=[(-.889,-2.317,.891),(-1.201,-2.335,.891)]
LP=[(-.846,-1.095,.8905),(.609,-.188,.89)]
DP=(.231,-1.61,.9215)
def cap(angle,r,h):
    if angle>=math.pi/2:return 0.
    # Integrate a horizontal free surface limited by the lower lip.
    u=np.linspace(-.999,.999,71)
    return math.pi*r*r*1e6*np.average(np.clip(h-.006-r*(1.-u)*math.tan(angle),0,h-.006),weights=np.sqrt(1.-u*u))
def insert(s,n,p,r):
    root=body(s,n,p,.117)
    for j in [-1,1]:
        for k in [-1,1]:
            solid(s,root,'foot%d%d'%(j+1,k+1),(j*.46*r,k*.46*r,.018),(.010,.010,.036),STEEL)
    for i in range(-10,11):
        x=i*r/11.
        y=math.sqrt(r*r-x*x)
        solid(s,root,'bar%d'%(i+10),(x,0,.038),(.003,y*2,.0035),STEEL)
    f.lathe(s,root,'ring',0,0,[(r-.004,.036),(r,.037),(r,.049),(r-.002,.050),(r-.003,.037)],STEEL,'alloy',caps=False)
    for i in range(24):
        a=math.pi*i/12.
        solid(s,root,'shell%d'%i,((r-.002)*math.cos(a),(r-.002)*math.sin(a),.043),(.003,.262*r,.014),None,a)
class Action:
    complete=True
    limits=['Passive geometry plus force/pad assistance, fixed pressure-free volume quadrature. No turbulent splashes. Instantaneous lip capture, no slosh reaction or weight of unattended liquid.','Nominal capacity lines and soil are bench fixtures.']
    def __init__(self,key,b,spec):
        self.steam=key=='02P'
        self.ns=['Steamer0','Steamer1'] if self.steam else ['Braiser','Saute']
        self.start={J:(-.732,-1.47,.891)} if self.steam else {J:(.541,-1.464,.915),C:(.537,-1.637,.915)}
        self.names=self.ns+list(self.start)+(I+L if self.steam else [D])
        self.water=[0.,0.] if self.steam else [145.,220.]
        if not self.steam:
            from .island import Wipe
            self.wipe=Wipe()
        self.fill=None
        self.dry=.94
        self.old=None
        self.xyz={n:np.array(b.body(n)) for n in self.ns}
        self.b=b
        self.m={J:.235 if self.steam else .117,C:.094}
        self.cups={J:(.058,.112) if self.steam else (.042,.092),C:(.037,.097)}
        self.vol={J:725. if self.steam else 0.,C:0.}
        self.captured=self.waste=self.poured=0.
        self.peak={J:0.,C:0.}
        self.spill=0.
        self.received=[0.,0.]
        self.geom={}
        self.radii=[b.fn['vessels'][n]['radius_m'] for n in self.ns]
        spec['parking_m']=[.45,-1.146,0.] if self.steam else [-.946,-.602,0.]
    def build(self,s):
        from pxr import Gf,UsdGeom,UsdShade
        from .shape import body as root
        from .services import bodies
        try:from pxr import PhysxSchema
        except ImportError:PhysxSchema=None
        m=liquid.material(s,'WaterMeasure',(.544,.694,.734),.31)
        for n,p in self.start.items():
            r,h=self.cups[n]
            c=bowl(s,n,p,self.m[n],r,h,(.61,.772,.801),glass=True)
            from .graduations import paint
            paint(s,c,r,h)
            surf=UsdGeom.Mesh.Define(s,'/World/ReviewFlow/'+n)
            surf.CreateSubdivisionSchemeAttr('none')
            surf.CreateDoubleSidedAttr(True)
            UsdShade.MaterialBindingAPI.Apply(surf.GetPrim()).Bind(m)
            self.geom[n]=surf
        self.jet=UsdGeom.Mesh.Define(s,'/World/ReviewFlow/PourJet')
        self.jet.CreateSubdivisionSchemeAttr('none')
        UsdShade.MaterialBindingAPI.Apply(self.jet.GetPrim()).Bind(m)
        for i,n in enumerate(self.ns):
            node=s.GetPrimAtPath('/World/'+n)
            r=self.radii[i]
            if PhysxSchema:bodies.report(node)
            if self.steam or n=='Saute':
                from .fresh.ring_contact import add
                add(s,node)
            z=self.b.fn['vessels'][n]['floor_m']+(.0003,.000425)[i]/(math.pi*r*r)
            f.lathe(s,node,'CalibratedMark',0,0,[(r-.001,z-.00075),(r-.002,z),(r-.001,z+.00075)],(.56,.354,.048),'copper',caps=False)
            if self.steam:
                insert(s,I[i],IP[i],r-.009)
                lid=s.GetPrimAtPath('/World/'+L[i])
                if PhysxSchema:bodies.report(lid)
                lid.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*LP[i]))
        if not self.steam:
            towel=root(s,D,DP,.138)
            solid(s,towel,'pad',(0,0,0),(.083,.076,.014),IVORY)
            self.wipe.build(s,towel,m)
    def initialize(self,t):
        for n,v in zip(self.ns,self.water):t.model.pots[n].water_g=v
    def before(self,t):
        self.fill=None
        self.poured=0.
        self.source=None
        self.to=None
        for n in self.start:
            p,R=t.k.read(n)
            r,h=self.cups[n]
            mouth=p+R[:,2]*h
            # Bench.tap is an approach waypoint 120 mm below the physical
            # emitter. Both the fluid inlet and jet must use the latter.
            tip=self.b.plan['water']['tip']
            if mouth[2]<tip[2] and R[2,2]>.87 and math.dist(mouth[:2],tip[:2])<r*.88:
                v=intercept(t.model,t.model.now,.05)
                self.vol[n]+=v;self.captured+=v
                self.fill=n
    def after(self,t):
        for n in self.start:
            p,R=t.k.read(n);r,h=self.cups[n]
            if t.grip and t.grip.name==n:t.grip.payload_kg=self.vol[n]*.001
            self.peak[n]=max(self.peak[n],math.dist(p,self.start[n]))
            a=math.acos(np.clip(R[2,2],-1.,1.))
            spout=liquid.lowest(p,R,r,h)
            out=min(max(self.vol[n]-cap(a,r,h),0.),.05*295)
            self.vol[n]-=out
            if out<1e-9:continue
            for i,pan in enumerate(self.ns):
                p0,_=t.k.read(pan)
                if math.dist(p0[:2],spout[:2])<self.radii[i] and spout[2]>p0[2]:
                    pot=t.model.pots[pan]
                    heat=.88*pot.capacity+4.18*pot.water_g
                    pot.base=(heat*pot.base+4.18*out*18.)/(heat+4.18*out)
                    pot.water_g+=out
                    self.received[i]+=out
                    self.poured=out
                    self.source=spout
                    self.to=i
                    break
            else:self.spill+=out
    def publish(self,t):
        if not self.steam:
            q=t.dev.state[t.fn['tap']]*self.b.plan['water']['rate_ml_s']
            z=0.
            if self.fill:
                n=self.fill
                z=t.k.read(n)[0][2]+.006+1.e-6*self.vol[n]/(math.pi*self.cups[n][0]**2)
            self.wipe.publish(t.k.stage,self.b.plan['water'],q if self.fill else 0.,z)
        for n,o in self.geom.items():
            p,R=t.k.read(n)
            r,h=self.cups[n]
            data=liquid.surface(liquid.vessel(r,r,.006,h),R,self.vol[n])
            soup_skin.set_mesh(o,None if not data else (p+data[0]@R.T,data[1]))
        if self.source is not None:
            z=t.k.read(self.ns[self.to])[0][2]+.015
            soup_skin.set_mesh(self.jet,liquid.stream(self.source,z,self.poured*20))
        else:soup_skin.set_mesh(self.jet,None)
    def measure(self,t,r):
        if not t.rows:self.source=None
        xyz=r['xyz_m']
        vals=[t.model.pots[n].water_g for n in self.ns]
        m=r['metrics']=dict(jug_ml=self.vol[J],cup_ml=self.vol[C],water_a_ml=vals[0],water_b_ml=vals[1],pot_a_ml=vals[0],pot_b_ml=vals[1],
          transfer_a_ml=self.received[0],transfer_b_ml=self.received[1],jug_travel_mm=1000*self.peak[J],cup_travel_mm=1000*self.peak[C],
          balance_error_ml=abs(sum(vals)+sum(self.vol.values())+self.spill-sum(self.water)-self.captured-(725. if self.steam else 0)),
          spill_ml=self.spill,discarded_ml=self.spill,source_ml=self.captured,pour_ml_s=20*self.poured,
          jug_slot_mm=1000*math.dist(xyz[J],self.start[J]))
        r['pieces']={};r['zones']={}
        r['aliases']={J:'jug'} if self.steam else {J:'jug',D:'cloth',C:'cup'}
        r['temperature_C'].update({n:t.model.pots[n].base for n in self.ns})
        r['temperature_C'].update({n:18. if self.vol[n]>0 else 22. for n in self.start})
        if self.steam:
            for i,v in enumerate('ab'):
                n=self.ns[i];lid=L[i];ins=I[i]
                r['aliases'].update({lid:'lid_'+v,ins:'insert_'+v})
                ip=np.array(xyz[ins])-xyz[n]
                lp=np.array(xyz[lid])-xyz[n]
                ref=np.subtract(self.b.body(lid),self.b.body(n))
                m['insert_'+v+'_gap_mm']=abs(ip[2]-.008)*1000
                m['lid_'+v+'_gap_mm']=abs(lp[2]-ref[2])*1000
                m['lid_'+v+'_tilt_deg']=tilt(r,lid)
                m['water_gap_'+v+'_mm']=1000*(ip[2]+.036-.008-vals[i]*1e-6/(math.pi*self.radii[i]**2))
                m['match_error_'+v+'_mm']=1000*max(np.linalg.norm(ip[:2]),np.linalg.norm(lp[:2]))
                r['temperature_C'].update({lid:22.,ins:22.})
        else:
            m['wipe_N'],self.dry=self.wipe.step(r)
            r['metered_vessel']=self.fill
            m.update(route_water_ml=self.dry,cup_slot_mm=1000*math.dist(xyz[C],self.start[C]),
              tap_a_ml_s=t.dev.state[t.fn['tap']]*self.b.plan['water']['rate_ml_s'],tap_b_ml_s=t.dev.state[t.fn['second_tap']['id']]*t.fn['second_tap']['rate_ml_s'])
            r['temperature_C'][D]=22.
    def view(self,t):
        if t.last['phase'] in ('lip','meter','pour','drain','upright'):
            vessel=t.last.get('held')
            if vessel in self.cups:
                jug=np.asarray(t.last['xyz_m'][vessel])
                pot=min((np.asarray(t.last['xyz_m'][n]) for n in self.ns),key=lambda v:math.dist(jug[:2],v[:2]))
                return .52*jug+.48*pot+[.009,0,.050],[.137,-.430,.222],67.
        if not self.steam and t.last.get('held')==D:
            return [.335,-1.61,.919],[.132,.238,.282],48.
        if t.last['phase']=='free_hold' or t.last.get('held') in self.ns+I+L:
            return np.mean([t.last['xyz_m'][n] for n in self.ns],axis=0)+[0,0,.06],[0,-.586,.41],68.
        return focus(t,self.start[J])+[0,0,.05],[.206,-.27,.31],62.
    def measure_water(self,t,n,v):
        grip(t,n,self.m[n],.023,.023,.041,cap=11.)
        x,y,z=self.b.tap
        move(t,'lift',(*t.grip.p[:2],.981))
        move(t,'under_spout',(x,y,.981))
        t.tick('aim',6)
        tap(t,t.fn['tap'],.82,4)
        for _ in range(70):
            if t.model.supplied>=sum(self.received)+v+sum(self.vol[a] for a in self.start if a!=n)-21.:break
            t.tick('measure')
        tap(t,t.fn['tap'],.12,3)
        for _ in range(60):
            if t.model.supplied>=sum(self.received)+v+sum(self.vol[a] for a in self.start if a!=n)-2.3:break
            t.tick('trim')
        tap(t,t.fn['tap'],0.,23)
        move(t,'rack',(*self.start[n][:2],.981))
        move(t,'set_down',self.start[n])
        t.tick('place_measure',5);t.grip=None;t.tick('release_measure',5)
    def execute(self,t):
        if not self.steam:
            for n,v in zip([J,C],[155.,205.]):self.measure_water(t,n,v)
        for i,n in enumerate([J,J] if self.steam else [J,C]):
            if i==1 and getattr(self,"mistake",None)=="08M":break
            r,h=self.cups[n]
            g=grip(t,n,self.m[n],.58*r,.58*r,h*.5,kp=1220.,kd=61.,cap=18.)
            move(t,'lift_filled',(*g.p[:2],1.265))
            path=[(-.492,-1.12),(-.474,-.489)] if self.steam else [(.343,-.66)]
            for x,y in path:move(t,'cross',(x,y,1.276))
            pan=t.k.read(self.ns[i])[0]
            pos=pan+[-.086 if self.steam else -.072,-.031,.231]
            move(t,'align',(*pos[:2],1.266))
            move(t,'lip',pos)
            angle=1.92
            if self.steam and not i:
                retain=510. if getattr(self,"mistake",None)=="02P" else 425.
                lo,hi=0.,math.pi/2
                for _ in range(22):
                    mid=(lo+hi)/2
                    if cap(mid,r,h)>retain:lo=mid
                    else:hi=mid
                angle=lo
            move(t,'pour',pos,1.76,Rotation.from_rotvec([0,angle,0]).as_matrix())
            t.tick('drain',29)
            if self.steam and not i:
                # The suspended 0.4–0.7 kg load biases the actual wrist angle.
                # Approach the 425 mL retention line from below in pitch.
                # The head integration and spout geometry alone transfer water.
                for _ in range(8):
                    if self.vol[n]<=retain+3. or self.spill>.1:break
                    actual=math.acos(np.clip(t.last['rot'][n][2][2],-1.,1.))
                    increment=min(.051,max(0.,.72*(lo-actual)))
                    if increment<.00025:break
                    angle+=increment
                    move(t,'meter',pos,.42,Rotation.from_rotvec([0,angle,0]).as_matrix())
                    t.tick('drain',11)
            t.mark('dose'+str(i))
            move(t,'upright',pos,1.3)
            move(t,'lift_clear',(*pos[:2],1.276))
            for x,y in reversed(path):move(t,'return',(x,y,1.276))
            move(t,'above_slot',(*self.start[n][:2],1.276))
            move(t,'lower',self.start[n])
            t.tick('seat',6);t.grip=None;t.tick('steady',8)
        if self.steam:
            for i,n in enumerate(self.ns):
                p=t.k.read(n)[0]
                carry(t,I[i],.117,p+[0.,0.,.009],1.222,.044,.044,.023,tag='insert',via=[(-.455,-1.257),(-.43,-.53)])
                u=t.k.read(n)[0]+np.subtract(self.b.body(L[i]),self.b.body(n))
                h=self.b.bodies[L[i]]['kg']
                grip(t,L[i],h,.055,.055,.006)
                move(t,'raise_lid',(*LP[i][:2],1.222))
                move(t,'approach_rim',(p[0],-.456,1.222))
                move(t,'lower_lid',(p[0],-.456,u[2]+.006))
                move(t,'center',u+[0.,0.,.003],.77)
                t.tick('align',6);t.grip=None;t.tick('seated',10)
        else:
            grip(t,D,.138,.025,.022)
            for x in [.44,.232]:move(t,'wipe',(x,DP[1],.919),1.18)
            t.grip=None

def score(key,rows):
    m=rows[-1]['metrics']
    ok=dict(conservation=max(r['metrics']['balance_error_ml'] for r in rows)<.2,
            targets=abs(m['pot_a_ml']-300)<10 and abs(m['pot_b_ml']-425)<10,
            transfer=all(any(r['metrics'][k]>120 for r in rows) for k in ('transfer_a_ml','transfer_b_ml')),
            return_jug=m['jug_slot_mm']<6 and m['jug_ml']<3 and contact(rows[-1],J)>0,
            recorded_pour=abs(sum(r['metrics']['pour_ml_s']*.05 for r in rows)-m['transfer_a_ml']-m['transfer_b_ml'])<.01)
    if key=='02P':
        for i in range(2):
            ok['seated'+str(i)]=all(hit(r,I[i],'Steamer'+str(i))>0 and hit(r,L[i],'Steamer'+str(i))>0 for r in rows[-9:])
    else:
        ok.update(cup=m['cup_ml']<1 and m['cup_slot_mm']<8 and contact(rows[-1],C)>0,
                  shut=m['tap_a_ml_s']==0 and m['tap_b_ml_s']==0,
                  wipe=m['route_water_ml']<.08 and any(r.get('held')==D and r['metrics']['wipe_N']>.1 for r in rows))
    return ok
