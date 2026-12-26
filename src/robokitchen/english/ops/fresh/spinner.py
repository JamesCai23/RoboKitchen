"""03P. Free leaves in an actual rotating basket, an independent lid and a tilting collector."""
from __future__ import annotations
import math
import numpy as np
from . import visual as v,room,rinse
from .handling import Hold,Group,transfer,impulse,loads,common
from .stock import Part
from .protocol import canonical

BASKET='basket'
LID='spinner_lid'
TANK='outer_bowl'
A=room.anchor('03P')
HUB=A+[0.,.096,0.]
CATCH=A+[0.,rinse.AT[0],.0]
HOME={BASKET:A+[-.341,.188,.0008],LID:A+[.341,.188,.0008],TANK:HUB+[0,0,.0007]}
MASS={BASKET:.256,LID:.164,TANK:.438}
AT={BASKET:HUB+[0,0,.011],LID:HUB+[0,0,.119],TANK:HUB+[0,0,.0008]}
BOX=('BoxA','BoxB')
OUTER=((.464,-.168),(-.464,-.168))
BED=.016
LEAF_KG=.0094
PIECES=tuple(f'Leaf{lot}{i}' for lot in ('a','b') for i in range(8))
OTHER=('Station','PreBasket','FirstSink')
NAMES=tuple(MASS)+BOX+OTHER+PIECES
VIEWS={'head':([0,0,.067],[.018,.522,.928],79.),'spin':([0.,.103,.067],[.071,.111,.45],55.),
       'rinse':([0.,-.614,.01],[.019,.342,.46],67.),'drain':([0.,-.563,.155],[.139,.414,.49],66.),
       'deliver':([0.,-.124,.04],[.04,.54,.858],75.)}


def geometry(j,r):
    a=j*math.pi/4
    return np.array([r*math.cos(a),r*math.sin(a),0.])


def leaf(stage,root,k):
    angle=k*math.pi/4

    def local(x,y,z):
        return (x*math.cos(angle)-y*math.sin(angle),x*math.sin(angle)+y*math.cos(angle),z)
    v.rect(stage,root,'petiole',local(-.028,0,-.001),(.017,.0048,.010),None,yaw=angle)
    m=v.Surface()
    n=24
    for j in range(24):
        u=j/23
        for i in range(n):
            t=i/(n-1)*2.-1.
            x=(u-.5)*(.052+.003*math.sin(k+1))
            wiggle=math.sin(18*u+5*t+k)
            y=t*(.002+.0148*math.sin(math.pi*u**1.4)**.61)*(1.+.093*wiggle)
            y+=.00196*u*u*math.cos(5.*u+k)
            z=-.0058+(.005+.0033*u)*t*t+.0037*u+.0027*wiggle*t*t+.0018*u*math.sin(k*3.52)
            m.pts.append((x*math.cos(angle)-y*math.sin(angle),x*math.sin(angle)+y*math.cos(angle),z))
            brightness=.86+.21*math.sin(u*37+t*12)
            m.colours.append((.36*(1.-u)**2+.036,.554*brightness-.079*u,.028+.045*(1.-u)))
            p=j*n+i
            if i and j:m.faces.append((p-n-1,p-n,p,p-1))
    m.lump(local(-.012,0.,-.002),(.025,.0021,.0038),(.643,.804,.237),yaw=angle)
    for j in range(6):
        for sign in (-1,1):
            x=-.016+j*.006
            z=-.0041+.00046*j
            m.lump(local(x,.004*sign,z),(.0065,.00049,.0007),
                   (.398,.614,.111),yaw=angle+sign*.827)
    m.emit(stage,root).CreateDoubleSidedAttr(True)
    from .solid import skin_hull
    skin_hull(stage,root,'Produce')
    dirt=v.Surface()
    rng=np.random.default_rng(107+k)
    for i in range(21):
        x,y=rng.uniform([-.018,-.0035],[-.003,.0035])
        z=-.0007+.00035*math.cos(i)
        dirt.lump((x*math.cos(angle)-y*math.sin(angle),x*math.sin(angle)+y*math.cos(angle),z),
                  (.00062,.00041,.00053),(.111,.047,.013),6,4)
    return dirt.emit(stage,root,'RootGrit')


def fill(stage,root,rad,z0,z1,n,shade,slotted=False):
    for i in range(n):
        angle=math.tau*i/n
        w=2*rad*math.tan(math.pi/n)
        v.rect(stage,root,'wall'+str(i),(rad*math.cos(angle),rad*math.sin(angle),(z0+z1)/2),
               (.004,w,z1-z0),None,yaw=angle)
        if slotted:
            v.rect(stage,root,'wire'+str(i),(rad*math.cos(angle),rad*math.sin(angle),(z0+z1)/2),
                   (.004,w*.34,z1-z0),shade,False,yaw=angle)
    from ..finishes import lathe
    for i,z in enumerate((z0,z1)):
        lathe(stage,root,'roll'+str(i),0,0,[(rad-.004,z-.002),(rad+.002,z-.002),(rad+.003,z),
            (rad+.002,z+.002),(rad-.004,z+.002),(rad-.004,z-.002)],shade,'rubber',caps=False)
    if not slotted:
        lathe(stage,root,'enamel',0,0,[(rad-.002,z0),(rad+.002,z0),(rad+.002,z1),(rad-.002,z1),(rad-.002,z0)],
              shade,'glaze',caps=False)


class Rotor:
    """Velocity servo with bounded torque realised through tangential pad forces."""
    def __init__(self,t,target):
        from pxr import PhysicsSchemaTools
        self.k=t.k
        self.name=BASKET
        self.uid=PhysicsSchemaTools.sdfPathToInt('/World/'+BASKET)
        p,R=self.k.read(BASKET)
        self.pads=np.array([geometry(i,.075)+[0,0,.038] for i in range(8)])
        self.last=p+self.pads@R.T
        self.goal=target
        self.omega=0.
        self.peak=0.
        self.work=0.
        self.total=0.
        self.terms=0
        self.net=np.zeros(3)

    def __call__(self):
        import carb
        dt=1/(60*self.k.substeps)
        self.omega+=float(np.clip(self.goal-self.omega,-dt*31.,dt*31.))
        p,R=self.k.read(BASKET)
        points=p+self.pads@R.T
        dp=points-self.last
        self.last=points
        body=points-p
        drift=np.mean(points,axis=0)-(HUB+[0,0,.046])
        error=np.broadcast_to(-drift,points.shape).copy()
        error[:,2]=HUB[2]+.046-points[:,2]
        speed=np.stack([-body[:,1],body[:,0],np.zeros(8)],axis=-1)*self.omega
        f=MASS[BASKET]/8*(765.*error+51.*(speed-dp/dt)+[0.,0.,8.1])
        f*=min(1.,18./max(1e-6,np.linalg.norm(f,axis=1).sum()))
        peak=float(np.linalg.norm(f,axis=1).sum())
        self.peak=max(self.peak,peak)
        self.work+=float(np.sum(f*dp))
        self.net+=f.sum(axis=0)
        self.terms+=1
        self.total+=peak
        for point,force in zip(points,f):
            self.k.sim.apply_force_at_pos(self.k.sid,self.uid,carb.Float3(*force.tolist()),carb.Float3(*point.tolist()),'Force')

    def report(self):
        row=dict(body=self.name,peak_N=self.peak,cap_N=18.,mean_N=self.total/max(1,2*self.terms),
                 net_N=(self.net/max(1,2*self.terms)).tolist(),work_J=self.work,target_rad_s=self.omega)
        self.peak=self.work=self.total=0.
        self.terms=0
        self.net.fill(0.)
        return row


class Ledger:
    """Fluxes in mL, grit in grams. Use measured angular displacement and lid contact."""
    def __init__(self):
        self.rinse=dict.fromkeys(PIECES,0.)
        self.water=dict.fromkeys(PIECES,0.)
        self.previous=None
        self.vol=0.
        self.waste=0.
        self.used=0.
        self.runoff=0.
        self.tear=0.
        self.outflow=0.
        self.active=False

    def advance(self,r):
        xyz=r['xyz_m']
        rot=np.array(r['rot'][BASKET])
        delta=np.eye(3) if self.previous is None else rot@self.previous.T
        self.previous=rot
        rate=abs(math.atan2(delta[1,0],delta[0,0]))*20.
        rpm=rate*60/math.tau
        rel=np.array(r['rot'][TANK]).T@np.subtract(xyz[LID],xyz[TANK])
        gap=max(abs(rel[2]-.116),max(abs(rel[:2]))-.004)
        lid_hit=impulse(r,LID,TANK)>0.
        wash=[n for n in PIECES if impulse(r,n,'PreBasket')>0.]
        installed=(np.linalg.norm(np.subtract(xyz[BASKET],xyz[TANK])[:2])<.012 and
                   abs(xyz[BASKET][2]-xyz[TANK][2]-.008)<.006)
        self.active=bool(wash) and impulse(r,'PreBasket','FirstSink')>0.
        if self.active:
            delta_ml=9.2
            self.used+=delta_ml
            for n in wash:
                water=delta_ml/len(wash)
                reserve=min(2.35-self.water[n],water*.172)
                self.rinse[n]+=water
                self.runoff+=water-reserve
                self.water[n]+=reserve
        angle=math.acos(float(np.clip(r['rot'][TANK][2][2],-1.,1.)))
        self.outflow=0.
        if math.dist(xyz[TANK][:2],CATCH[:2])<.1 and angle>math.pi*.47:
            out=min(self.vol,34.*max(.0,math.sin(angle))*.05)
            self.vol-=out
            self.waste+=out
            self.outflow=out*20.
        contained=[]
        for name in PIECES:
            off=rot.T@np.subtract(xyz[name],xyz[BASKET])
            inside=np.linalg.norm(off[:2])<.101 and .002<=off[2]<=.096
            if inside:contained.append(name)
            if inside and installed and lid_hit and gap<.0025 and rate>5. and impulse(r,name,BASKET)>0.:
                acceleration=rate**2*np.linalg.norm(off[:2])
                expelled=self.water[name]*(1-math.exp(-acceleration*.0075))
                self.vol+=expelled
                self.water[name]-=expelled
            # Only severe impulsive contacts are interpreted as tearing.
            load=max((v for k,v in r['contacts_Ns'].items() if name in k.split('/')),default=0.)/.05
            if load>6.:
                self.tear+=min(LEAF_KG*1000.,(load-6.)*.011)
        count=lambda s:sum(n.startswith('Leaf'+s) for n in contained)
        return dict(heads=2,grit_g=sum(.015*math.exp(-q/4.) for q in self.rinse.values()),
           rinse_ml=self.used,a_in_basket=count('a'),b_in_basket=count('b'),basket_count=len(contained),
           lid_gap_mm=gap*1000.,lid_contact=lid_hit,rpm=rpm,outer_pool_ml=self.vol,drained_ml=self.waste,
           mesh_seated=bool(installed),outflow_ml_s=self.outflow,runoff_ml=self.runoff,leaves_ml=self.water.copy(),rinse_leaf_ml=self.rinse.copy(),
           torn_g=self.tear,tilt_deg=math.degrees(angle),water_error_ml=abs(self.used-self.vol-self.runoff-self.waste-sum(self.water.values())),
           **{'box_'+i+'_pool_ml':sum(self.water[n] for n in PIECES if impulse(r,n,b)>0.) for i,b in zip('ab',BOX)})


class Action:
    complete=True
    key='03P'
    base=A
    names=NAMES
    tools=[]
    limits=['Whole lettuce hearts are fixed rosettes of eight rigid leaves each. Supported opposing pulls release the bonds.',
            'Bounded assistance on bodies and a velocity-controlled torque fixture on the actual free basket. No pose writes.',
            'Impact tearing, rinse film, centrifugal drainage and pouring are lumped contact and pose models. '
            'No flexible leaf dynamics, particle fluid or change of rigid inertia from adhering water.']
    def __init__(self,b,spec):
        spec.pop('portion',None)
        x,y,h=b.fn['parking']['prep']
        spec.update(parking_m=[x,y,0.],heading_rad=h,watch=[],initial={})
        self.parts=[]
        self.ledger=Ledger()
        self.cam='head'
        self.bonds=[[],[]]
        self.pull=[0.,0.]
        self.inventory={}
        for i,letter in enumerate('ab'):
            for j in range(8):
                n=PIECES[i*8+j]
                p=np.array([(.188 if not i else -.188),-.207,.0076])+geometry(j,.044)
                self.parts.append(Part(n,'head_'+letter,'lettuce',LEAF_KG*1000,(.044,.020,.014),tuple(p),i,form='leaf'))
                self.inventory[n]=dict(kind='leaf',mass_g=LEAF_KG*1000,source='head_'+letter,dims_m=[.058,.058,.014])

    def build(self,stage):
        from ..services.prep_scene import attach
        top=v.body(stage,'Station',A)
        v.rect(stage,top,'counter',(0,0,-.02),(1.25,.8,.04),(.452,.255,.122))
        for i in (-1,1):
            for j in (-1,1):v.rect(stage,top,f'leg{i+1}{j+1}',(.55*i,.329*j,-.45),(.034,.034,.84),v.SILVER)
        rinse.build(self,stage)
        for n,p in zip(BOX,OUTER):
            b=v.body(stage,n,A+[*p,0.])
            v.box(stage,b,(.258,.297),.069,v.IVORY)
        roots={}
        self.grit={}
        for i,p in enumerate(self.parts):
            obj=v.body(stage,p.name,A+p.p,LEAF_KG)
            roots[p.name]=obj
            self.grit[p.name]=leaf(stage,obj,i%8)
            if i%8:
                other=self.parts[i-i%8]
                gap=np.subtract(p.p,other.p)
                self.bonds[i//8].append(attach(stage,'Stem'+str(i),roots[other.name],obj,gap/2,-gap/2).GetJointEnabledAttr())
        shell=v.body(stage,TANK,HOME[TANK],MASS[TANK])
        v.rect(stage,shell,'base',(0,0,.003),(.126,.006),v.IVORY,False)
        v.rect(stage,shell,'support',(0,0,.003),(.172,.172,.006),None)
        fill(stage,shell,.124,.006,.116,24,v.IVORY)
        hub=v.body(stage,BASKET,HOME[BASKET],MASS[BASKET])
        v.rect(stage,hub,'axle',(0,0,.004),(.032,.032,.008),v.SILVER)
        v.rect(stage,hub,'disk',(0,0,.012),(.107,.008),v.TEAL)
        fill(stage,hub,.106,.015,.104,32,v.TEAL,True)
        lid=v.body(stage,LID,HOME[LID],MASS[LID])
        from .peninsula import upright,circle_wall
        # Open guard. The shell bears the ring at 124 mm, and the gap
        # between neighbouring spokes leaves a direct sightline into the basket.
        circle_wall(stage,lid,.124,0.,.010,v.TEAL,width=.014)
        for j in range(32):
            a=math.tau*j/32
            v.rect(stage,lid,'Spoke'+str(j),(.0705*math.cos(a),.0705*math.sin(a),.005),
                   (.099,.0024,.0048),v.IVORY,yaw=a)
        upright(stage,lid,'Axle',[(.023,.001),(.024,.004),(.024,.012),(.021,.016),
                     (.014,.018),(.014,.031)],v.SILVER,'alloy')
        upright(stage,lid,'Knob',[(.023,.029),(.030,.031),(.033,.035),(.032,.041),
                     (.029,.044),(.021,.046),(.008,.047)],v.TEAL,'rubber')
        from pxr import UsdGeom
        from ..finishes import lathe
        # The wet band covers a 14 mm wide drainage channel outside the basket.
        self.wet=lathe(stage,shell,'CollectedWater',0.,0.,
               [(.108,.00606),(.121,.00606),(.121,.00655),(.108,.00655),(.108,.00606)],
               (.252,.479,.532),None,caps=False)
        self.wet.CreateDisplayOpacityAttr([.69])
        self.wet.MakeInvisible()
        self.rings=np.asarray(self.wet.GetPointsAttr().Get()).copy()
        self.out=UsdGeom.Cylinder.Define(stage,'/World/SpinReturn')
        self.out.CreateDisplayColorAttr([(.311,.585,.634)])
        self.out.CreateDisplayOpacityAttr([.65])
        self.out.CreateRadiusAttr(.0028)
        self.out.CreateHeightAttr(.10)
        self.center=self.out.AddTranslateOp()
        self.out.MakeInvisible()

    def view(self,t):
        center,offset,fov=VIEWS[self.cam]
        return A+center,offset,fov

    def publish(self,t):
        from pxr import Gf,Vt
        for jet in self.flow[0]:(jet.MakeVisible() if self.ledger.active else jet.MakeInvisible())
        for n,grain in self.grit.items():
            if self.ledger.rinse[n]>15.:grain.MakeInvisible()
        # Never use the control phase for film height or spout alignment.
        if self.ledger.vol>.05 and t.last['metrics']['tilt_deg']<8.:
            pts=self.rings.copy()
            depth=(self.ledger.vol*1.e-6)/(math.pi*(.121**2-.108**2))
            high=pts[:,2]>.0064
            pts[high,2]=.00606+depth*(1.+.096*np.sin(np.arange(sum(high))*math.tau/12))
            self.wet.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
            self.wet.MakeVisible()
        else:self.wet.MakeInvisible()
        if self.ledger.outflow>.2:
            p,R=t.k.read(TANK)
            # Lowest point of the actual tilted rim. Gravity accelerates the stream
            # downward into the drain. This graphic contributes no collision data.
            down=R[2,:2]
            rim=p+R@np.array([*(-.122*down/max(np.linalg.norm(down),1.e-6)),.116])
            length=max(.001,rim[2]-CATCH[2]-rinse.PEDESTAL)
            self.center.Set(Gf.Vec3d(*(rim-[0.,0.,length/2.])))
            self.out.GetHeightAttr().Set(length)
            self.out.GetRadiusAttr().Set(math.sqrt(self.ledger.outflow*1.e-6/(math.pi*math.sqrt(9.81*length))))
            self.out.MakeVisible()
        else:self.out.MakeInvisible()

    def measure(self,t,row):
        row['temperature_C'].update({n:22. for n in self.names})
        row['revision']='03P-open-03'
        row['pieces']=self.inventory
        row['zones']={'box_'+i:[.25,.289,.065] for i in 'ab'}
        canonical(row,{'box_'+i:(box,(0,0,.0365)) for i,box in zip('ab',BOX)})
        row['metrics']=self.ledger.advance(row)
        applied={f['body']:f for f in loads(row)}
        for i in range(2):
            group=PIECES[8*i:8*i+8]
            if all(n in applied for n in group) and sum(impulse(row,n,'Station') for n in group)>.001:
                force=sum(max(.0,np.dot(applied[n]['net_N'],geometry(j,1.))) for j,n in enumerate(group))
                self.pull[i]+=max(0.,force-.376)*.05
                if self.pull[i]>.055:
                    for joint in self.bonds[i]:
                        if joint.Get():joint.Set(False)
        row['metrics']['pluck_Ns']=self.pull.copy()
        row['metrics']['attached']=[sum(bool(j.Get()) for j in bonds) for bonds in self.bonds]

    def machine(self,t,n,remove):
        dest=HOME[n] if remove else AT[n]
        transfer(t,[Hold(n,MASS[n],(.048,.048,.012),9.)],{n:dest},A[2]+.24,
                 ('return_' if remove else 'fit_')+n,durations=(.74,1.13,.79),settle=.47)

    def leaves(self,t,i):
        group=PIECES[i*8:i*8+8]
        holds=[Hold(n,LEAF_KG,(.007,.007),1.86) for n in group]
        t.grip=g=Group(t.k,holds)
        goals={n:A+np.asarray(self.parts[8*i+j].p)+geometry(j,.029)-[0.,0.,.003] for j,n in enumerate(group)}
        g.route(t,'pull_leaves',goals,.53)
        t.tick('pull_leaves',8)
        if t.last['metrics']['attached'][i]:return False
        self.cam='rinse'
        g.route(t,'wash_lift',{n:[*p[:2],A[2]+.171] for n,p in goals.items()},.62)
        g.route(t,'wash_over',{n:CATCH+geometry(j,.072)+[0,0,.171] for j,n in enumerate(group)},1.16)
        g.route(t,'wash',{n:CATCH+geometry(j,.072)+[0,0,rinse.PEDESTAL+.006] for j,n in enumerate(group)},.76)
        t.tick('wash',47)
        t.mark('rinsed_'+str(i))
        g.route(t,'drip',{n:CATCH+geometry(j,.072)+[0,0,.189] for j,n in enumerate(group)},.77)
        self.cam='spin'
        g.route(t,'over_spinner',{n:HUB+geometry(j,.069)+[0,0,.189] for j,n in enumerate(group)},1.71)
        g.route(t,'in_basket',{n:HUB+geometry(j,.067)+[0,0,.034] for j,n in enumerate(group)},.67)
        t.grip=None
        t.tick('leaves_settle',7)
        return True

    def unload(self,t,i):
        names=PIECES[8*i:i*8+8]
        ordered=sorted(names,key=lambda n:math.atan2(*(t.k.read(n)[0]-HUB)[:2][::-1]))
        goals={n:A+[*OUTER[i],.014]+geometry(j-4+.066*math.sin(5*j+i),.081+.005*math.cos(3*j+i)) for j,n in enumerate(ordered)}
        self.cam='deliver'
        transfer(t,[Hold(n,LEAF_KG,(.007,.007),1.9) for n in names],goals,A[2]+.211,
                 'serve_leaves',durations=(.88,1.51,.89))

    def empty(self,t):
        from scipy.spatial.transform import Rotation
        self.cam='drain'
        t.grip=g=Group(t.k,[Hold(TANK,MASS[TANK],(.066,.066,.042),14.)])
        g.route(t,'collect_lift',{TANK:HUB+[0,0,.286]},.86)
        g.route(t,'over_drain',{TANK:CATCH+[0,0,.271]},1.4)
        g.turn[TANK]=Rotation.from_rotvec([1.893,0.,0.]).as_matrix()
        g.route(t,'drain',{TANK:CATCH+[0,0,.24]},1.42)
        t.tick('drain',20)
        g.turn[TANK]=np.eye(3)
        g.route(t,'right',{TANK:CATCH+[0,0,.26]},1.26)
        g.route(t,'return_shell',{TANK:HUB+[0,0,.242]},1.38)
        g.route(t,'set_shell',{TANK:HOME[TANK]},.94)
        t.grip=None
        t.tick('rest',8)

    def execute(self,t,*,second_spin_rad_s=20.2):
        for i in range(2):
            self.cam='spin'
            self.machine(t,BASKET,False)
            self.cam='head'
            if not self.leaves(t,i):
                t.warnings.append('Root bonds retained')
                t.grip=None
                return
            self.machine(t,LID,False)
            t.grip=motor=Rotor(t,20.2 if i==0 else second_spin_rad_s)
            t.tick('spin',76)
            t.mark('spinning_'+str(i))
            motor.goal=0.
            t.tick('stop',25)
            t.grip=None
            t.tick('coast',7)
            self.machine(t,LID,True)
            self.unload(t,i)
            self.machine(t,BASKET,True)
            self.cam='spin'
            t.tick('collector_check',6)
            t.mark('outer_pool_'+str(i))
            self.empty(t)
            t.mark('drained_'+str(i))
        self.cam='deliver'


def make(key,b,spec):
    assert key=='03P'
    return Action(b,spec)


def score(key,rows):
    try:
        flags=common(rows,PIECES+tuple(MASS))
        if not all(flags.values()):return flags
        state=Ledger()
        match=True
        best=[0,0]
        streak=[0,0]
        first=[None,None]
        drains=[]
        for idx,row in enumerate(rows):
            s=state.advance(row)
            match &= all(s[k]==row['metrics'][k] for k in s)
            for i,letter in enumerate('ab'):
                good=(s[letter+'_in_basket']==8 and s['rpm']>=150 and s['lid_gap_mm']<=2
                      and s['lid_contact'] and s['mesh_seated'])
                streak[i]=streak[i]+1 if good else 0
                best[i]=max(best[i],streak[i])
                if streak[i]>=41 and first[i] is None:first[i]=idx
            if s['outer_pool_ml']<5 and s['drained_ml']>=10 and s['rpm']<=10:drains.append(idx)
        flags.update(replay=match,first_spin=best[0]>=41,second_spin=best[1]>=41,
            drain_between=all(x is not None for x in first) and any(first[0]<j<first[1] for j in drains),
            washed_all=min(s['rinse_leaf_ml'].values())>=31.,rinsed=s['grit_g']<.01,
            dry=s['torn_g']<=2 and max(s['box_a_pool_ml'],s['box_b_pool_ml'])<=1,
            empty=s['basket_count']==0 and s['outer_pool_ml']<1 and s['water_error_ml']<1.e-5,
            separated=rows[0]['metrics']['attached']==[7,7] and rows[-1]['metrics']['attached']==[0,0])
        for i,n in enumerate(PIECES):
            flags[n]=all(impulse(row,BOX[i//8],n)>0 for row in rows[-16:])
        return {k:bool(v) for k,v in flags.items()}
    except (KeyError,ValueError,TypeError,IndexError,OverflowError):
        return {'intact':False}
