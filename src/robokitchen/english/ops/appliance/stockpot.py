"""Recover the broth and scrape three distinct dishes before making rack space."""
from __future__ import annotations
import math
import numpy as np
from .common import fixed,shifted
from scipy.spatial.transform import Rotation

from .common import (body,consecutive,dist,drive,first,grasp,held,impulse,let_go,levels,
                     piece,policy,stable,tilt,touched,travel,up,wake,zone)
from .washer import dish,slide

POT='SoupKettle'
BLADE='PlateScraper'
PANS=('SidePlateA','SidePlateB','SidePlateC')
BASKET='Rack0'
TINES='FoldedFork'
SOUP='StockJug'
CADDY='ScrapBin'
STOCK='Plate11'
PIVOT=(-.007,.202,.243)
START={n:(x,.218,.927) for n,x in zip(PANS,(-1.196,-.926,-.656))}
START[POT]=(-.260,.137,.927)
START[BLADE]=(-.557,.556,.927)
TARGET={PANS[0]:(-.29,.17,.231),PANS[1]:(-.13,.17,.231),PANS[2]:(-.283,.349,.231),POT:(.031,.217,.254)}
RECEIVER=(-.276,.493,.927)
DEPOSIT=(-.926,.369,.927)
POUR=(-.276,.375,1.194)
RADIUS=.071
FLOOR=.006
HEIGHT=.132
LOAD=155.
G_POT=(.051,.051,.06)
G_EDGE=(.040,.007,.040)
G_PLATE=(.041,.041,.003)
DIAL='WashDial'
DOOR='WashDoor'


def capacity(theta):
    """Blade-normal quadrature of remaining liquid below the low point, mL."""
    if theta>=math.pi/2:
        return 0.
    axis=np.linspace(-RADIUS,RADIUS,99)
    h=np.maximum(0.,HEIGHT-FLOOR-(RADIUS-axis)*math.tan(theta))
    widths=2*np.sqrt(np.maximum(0.,RADIUS**2-axis**2))
    return float(sum(h*widths)*2*RADIUS/(len(axis)-1)*1.e6)


def stream(r):
    p=np.asarray(r['xyz_m'][POT])
    R=np.asarray(r['rot'][POT])
    down=-R[2,:2]
    lowest=np.r_[down*RADIUS/max(1.e-10,np.linalg.norm(down)),HEIGHT]
    rim=p+R@lowest
    # The steam-pot has a rolled drip edge. A short gravity fall into the jug.
    lands=rim[2]>.999 and math.dist(rim[:2],RECEIVER[:2])<.107
    return rim,lands


def trough(stage,p,w,d,h):
    from ..services.bodies import shape
    root=body(stage,CADDY,p)
    c=(.263,.122,.049)
    shape(stage,root,'bottom',(0,0,.003),(w,d,.006),c)
    for i,s in enumerate((-1.,1.)):
        shape(stage,root,'side%d'%i,(s*(w/2-.003),0,.5*h),(.006,d,h),c)
        shape(stage,root,'back%d'%i,(0,s*(d/2-.003),.5*h),(w-.006,.006,h),c)
    return root


def folding(stage):
    from pxr import Gf,UsdPhysics as P
    from ..services.bodies import shape
    parent=stage.GetPrimAtPath('/World/'+BASKET)
    wake(parent)
    c=(.252,.317,.358)
    for i in range(2):
        shape(stage,parent,'panBar%d'%i,(.146,-.123+(2*i-1)*.051,.0145),(.165,.013,.023),c)
    p=body(stage,TINES,PIVOT,.056)
    shape(stage,p,'pin',(0.,0.,0.),(.007,.078,.008),c)
    for j in range(3):
        shape(stage,p,'pick%d'%j,(0.,(j-1)*.031,.039),(.006,.006,.079),c)
    joint=P.RevoluteJoint.Define(stage,p.GetPath().AppendChild('hinge'))
    joint.CreateBody0Rel().SetTargets([parent.GetPath()])
    joint.CreateBody1Rel().SetTargets([p.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(.108,-.138,.015))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateAxisAttr('Y')
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(90.)
    motor=P.DriveAPI.Apply(joint.GetPrim(),'angular')
    motor.CreateMaxForceAttr(.37)
    motor.CreateStiffnessAttr(3.4)
    motor.CreateDampingAttr(.19)
    motor.CreateTargetPositionAttr(0.)
    motor.CreateTargetVelocityAttr(0.)
    return motor


class Pot:
    complete=True
    names=(POT,BLADE,*PANS,BASKET,TINES,DOOR,DIAL,STOCK)
    limits=['Native lower rack and door. Three resident plates replaced by smaller dirty plates in session. Fourth resident plate stays live.',
            'Force-limited scraper and loose plate contacts. Residue transfer estimated from tool travel under load and caddy alignment, no particles.',
            'Measured vessel tilt and rim position drive reduced-order drainage. Liquid weight is a spring payload while held. Rigid inertia and stationary support loads represent the dry pot.']
    def __init__(self,key,b,spec):
        self.b=b
        self.liquid=LOAD
        self.caught=0.
        self.loss=0.
        self.soil={n:3.5 for n in PANS}
        self.collected={n:0. for n in PANS}
        self.swept={n:0. for n in PANS}
        self.was=None
        self.crumbs={}
        self.pieces=[piece(n,'dirty porcelain',172.,(.126,.126,.009)) for n in PANS]+[
                      piece(POT,'stainless pot',684.,(.268,.152,.132)),
                      piece(BLADE,'scraper',212.,(.092,.036,.098))]
        self.zones={'lower_rack':zone((-.115,.340,.383),(.517,.484,.305))}

    def build(self,stage):
        from ..services.bodies import shape,wall
        from pxr import UsdPhysics as P,UsdGeom as G
        # Preserve the upper rack and one lower plate in the starting load.
        for n in ('Plate00','Plate01','Plate10'):
            stage.GetPrimAtPath('/World/'+n).SetActive(False)
        wake(stage.GetPrimAtPath('/World/'+STOCK))
        self.hinge=folding(stage)
        parent=stage.GetPrimAtPath('/World/'+BASKET+'/guide')
        motor=P.DriveAPI.Apply(parent,'linear')
        motor.CreateMaxForceAttr(48.)
        motor.CreateStiffnessAttr(1050.)
        motor.CreateDampingAttr(64.)
        motor.CreateTargetVelocityAttr(0.)
        motor.CreateTargetPositionAttr(0.)
        self.rack_drive=motor
        receiver=body(stage,SOUP,RECEIVER)
        shape(stage,receiver,'floor',(0,0,.003),(.125,.006),(.295,.322,.381))
        wall(stage,receiver,.119,.006,.073,.006,(.299,.322,.365),n=27)
        self.pool=shape(stage,receiver,'broth',(0,0,.006),(.116,.0001),(.40,.192,.057),contact=False)
        self.pool.MakeInvisible()
        box=trough(stage,DEPOSIT,.72,.136,.051)
        for i,n in enumerate(PANS):
            p=START[n]
            x=body(stage,n,(*p[:2],.929),.172)
            shape(stage,x,'dish',(0.,0.,.0045),(.063,.009),(.715,.668,.566))
            wall(stage,x,.058,.0088,.0094,.004,(.081,.190,.208),n=22,contact=False)
            stops=body(stage,'BenchStop'+str(i),p)
            for j,a in enumerate((.78,2.36,3.94,5.50)):
                shape(stage,stops,'stop%d'%j,(.069*math.cos(a),.069*math.sin(a),.003),
                      (.008,.022,.006),(.101,.139,.15),angle=a)
            self.crumbs[n]=[]
            for j in range(16):
                col=[(.415,.123,.031),(.641,.314,.108),(.226,.290,.087)][j%3]
                # Each wet patch represents 1/16 of a 3.5 g initial
                # residue at unit density. Thin films lie on the bearer.
                # The caddy collects the same volume as a rolled-up scrap.
                x0=(j%4-1.5)*.0218+.0008*math.sin(j*2.4+i)
                y0=(1.5-j//4)*.0218+.0008*math.cos(j*3.5+i)
                r0=.00955+.00039*math.cos(i*8.4+j*4.79)
                r1=.00465+.00043*math.sin(i+j*6.18)
                h0=3.5e-6/(16*math.pi*r0*r0)
                h1=3.5e-6/(16*math.pi*r1*r1)
                dry=shape(stage,x,'crumb%d'%j,(x0,y0,.009+h0/2),(r0,h0),col,contact=False)
                dropped=shape(stage,box,'bit%d_%d'%(i,j),(p[0]-DEPOSIT[0]+x0,y0,.006+h1/2),
                              (r1,h1),col,contact=False)
                dropped.MakeInvisible()
                self.crumbs[n].append((dry,dropped,h0,h1))
        scraper=body(stage,BLADE,(*START[BLADE][:2],.929),.212)
        shape(stage,scraper,'edge',(0.,0.,.013),(.092,.017,.026),(.259,.307,.303))
        shape(stage,scraper,'grip',(0.,0.,.061),(.086,.036,.073),(.095,.190,.171))
        for i in range(8):
            shape(stage,scraper,'groove%d'%i,((i-3.5)*.010,-.018,.059),(.003,.002,.055),(.175,.287,.226),contact=False)
        pot=dish(stage,POT,(*START[POT][:2],.929),.684,.075,.132,(.250,.282,.304))
        shape(stage,pot,'handle',(.132,0.,.106),(.122,.029,.026),(.081,.067,.048))
        self.soup=G.Mesh.Define(stage,pot.GetPath().AppendChild('liquid'))
        self.soup.CreateSubdivisionSchemeAttr('none')
        self.soup.CreateDisplayColorAttr([(.462,.180,.040)])
        self.soup.CreateDoubleSidedAttr(True)
        self.jets=G.Mesh.Define(stage,'/World/PourColumn')
        self.jets.CreateSubdivisionSchemeAttr('none')
        self.jets.CreateDisplayColorAttr([(.418,.175,.026)])
        self.jets.CreateDoubleSidedAttr(True)
        self.jets.MakeInvisible()
        # Supply legitimate geometry even to cold asset inspection. The
        # live stream first appears when the measured lip actually drains.
        from ..services import liquid
        surf=liquid.surface(liquid.vessel(RADIUS,RADIUS,FLOOR,HEIGHT,n=32),np.eye(3),self.liquid)
        pts,faces=surf[:2]
        self.soup.CreatePointsAttr(pts.tolist())
        self.soup.CreateFaceVertexCountsAttr([3]*len(faces))
        self.soup.CreateFaceVertexIndicesAttr(faces.ravel().tolist())

    def initialize(self,t):
        d,p,lin,target=t.dev.joints[DOOR]
        t.dev.joints[DOOR]=(d,p,lin,88.)
        self.orig=t.k.read(BASKET)[0].copy()

    def measure(self,t,r):
        r['appliance_revision']='04M-c-film-wrist'
        levels(t,r,(DOOR,DIAL))
        xyz=r['xyz_m']
        out=0.
        lip,ok=stream(r)
        theta=math.radians(tilt(r,POT))
        if t.rows:
            volume=capacity(theta)
            out=min(max(0.,self.liquid-volume),.05*212.)
            self.liquid-=out
            if ok:
                self.caught+=out
            else:
                self.loss+=out
            if held(r,POT):
                t.grip.payload_kg=.001*self.liquid
        force=0.
        p=xyz[BLADE]
        for n in PANS:
            f=impulse(r,BLADE,n)/.05
            force+=f
            if f>.18 and abs(p[0]-xyz[n][0])<.028 and abs(p[1]-xyz[n][1])<.062 and self.was is not None:
                dy=max(0.,p[1]-self.was[1])
                aligned=abs(xyz[n][0]-DEPOSIT[0])<.30 and .12<DEPOSIT[1]-xyz[n][1]<.18
                if aligned:
                    self.swept[n]+=dy
                    rate=min(self.soil[n],42.*dy)
                    self.soil[n]-=rate
                    self.collected[n]+=rate
        self.was=list(p)
        center=xyz[BASKET]
        ext=self.orig[1]-center[1]
        rotation=np.asarray(r['rot'][POT])
        tip=np.asarray(xyz[POT])+rotation@[.193,0.,.106]
        gap=(min(tip[1]-.013,xyz[POT][1]-.075)-center[1]+.244)
        pairs=(*PANS,POT,STOCK)
        radii={POT:.075,STOCK:.096,**dict.fromkeys(PANS,.063)}
        sep=min(math.dist(xyz[n][:2],xyz[m][:2])-radii[n]-radii[m] for i,n in enumerate(pairs) for m in pairs[:i])
        r['metrics']=dict(liquid_ml=self.liquid,receiver_ml=self.caught,lost_liquid_ml=self.loss,flow_ml_s=out/.05,
            rim_m=lip.tolist(),balance_error_ml=abs(self.liquid+self.caught+self.loss-LOAD),
            pot_tilt_deg=math.degrees(theta),handle_axis_x=r['rot'][POT][0][0],handle_clearance_mm=gap*1e3,
            scraper_N=force,dirty_plates=sum(v>.04 for v in self.soil.values()),caddy_g=sum(self.collected.values()),
            residue_g=sum(self.soil.values()),soil_g=self.soil.copy(),sweep_m=self.swept.copy(),drain_solids_g=0.,
            rack_items=sum(impulse(r,n,BASKET)>.001 for n in (*PANS,POT)),door_deg=r['raw'][DOOR]*88.,
            rack_extension_mm=ext*1000.,min_spacing_mm=1000.*sep,tine_deg=tilt(r,TINES),
            spray_gap_mm=1000.*(min(xyz[n][2] for n in (*PANS,POT))-.196))
        r['pieces']=self.pieces
        r['zones']=self.zones
        r['aliases']={BASKET:'lower_rack',POT:'pot',BLADE:'scraper',**{n:'plate_'+chr(97+i) for i,n in enumerate(PANS)}}
        r['policy_pieces']={'pot':policy('pot','stockpot',684.,(.150,.150,.132))}
        r['policy_zones']={'lower_rack':[.517,.484,.305]}
        xyz['lower_rack']=[*center[:2],center[2]+.1555]
        xyz['pot']=shifted(r,POT,(0.,0.,.066))
        for i,n in enumerate(PANS):
            alias=r['aliases'][n]
            xyz[alias]=shifted(r,n,(0.,0.,.0045))
            r['policy_pieces'][alias]=policy('plate','dish'+str(i+1),172.,(.126,.126,.009))
        r['temperature_C'].update({n:22. for n in (POT,*PANS,BLADE,BASKET,SOUP)})

    def publish(self,t):
        from ..services import liquid
        from pxr import Gf
        t.dev.publish()
        if self.caught>.01:
            self.pool.MakeVisible()
            h=self.caught*1e-6/(math.pi*.116**2)
            self.pool.GetHeightAttr().Set(h)
            self.pool.GetPrim().GetAttribute('xformOp:translate').Set(Gf.Vec3d(0.,0.,.006+h/2))
        for n,items in self.crumbs.items():
            for i,(a,b,h0,h1) in enumerate(items):
                f=min(1.,max(0.,16.*self.soil[n]/3.5-i))
                for obj,height,base in ((a,h0*f,.009),(b,h1*(1.-f),.006)):
                    if height<1.e-9:
                        obj.MakeInvisible()
                        continue
                    op=obj.GetPrim().GetAttribute('xformOp:translate')
                    x,y,_=op.Get()
                    obj.GetHeightAttr().Set(float(height))
                    op.Set(Gf.Vec3d(x,y,base+.5*height))
                    obj.MakeVisible()
        def mesh(node,values):
            if values is None:
                node.MakeInvisible()
                return
            v,f=values[:2]
            node.GetPointsAttr().Set(v.tolist())
            node.GetFaceVertexIndicesAttr().Set(f.flatten().tolist())
            node.GetFaceVertexCountsAttr().Set([3]*len(f))
            node.MakeVisible()
        shape=liquid.vessel(RADIUS,RADIUS,FLOOR,HEIGHT,n=32)
        result=liquid.surface(shape,np.asarray(t.last['rot'][POT]),self.liquid)
        mesh(self.soup,result)
        m=t.last['metrics']
        mesh(self.jets,liquid.stream(np.asarray(m['rim_m']),.934,m['flow_ml_s']))

    def view(self,t):
        ph=t.last['phase']
        if ph in ('pour','tip','recover'):
            return (-.284,.361,1.076),(.361,-.387,.352),64.
        if ph in ('reset','idle','press','scrape','select','release_tool'):
            return (-.89,.284,.959),(.159,-.331,.664),72.
        return (-.07,-.034,.383),(.50,-.860,.584),70.

    def execute(self,t,*,miss_plate=False):
        grasp(t,POT,G_POT,25.)
        t.grip.payload_kg=.155
        for x in [(*START[POT][:2],1.201),POUR]:
            travel(t,'pour',x)
        travel(t,'tip',POUR,Rotation.from_euler('x',-112.,degrees=True).as_matrix(),sec=2.32)
        t.tick('tip',14)
        t.mark('decanted')
        travel(t,'recover',POUR,np.eye(3),sec=2.18)
        travel(t,'recover',(*START[POT][:2],1.201))
        travel(t,'recover',(*START[POT][:2],.929))
        let_go(t,'recover')
        grasp(t,BLADE,G_EDGE,9.)
        travel(t,'select',(*START[BLADE][:2],1.104))
        for n in (PANS[:-1] if miss_plate else PANS):
            x,y,z=START[n]
            for i in range(2):
                travel(t,'select',(x,y-.055,1.048))
                travel(t,'press',(x,y-.055,.920))
                t.tick('press',5)
                travel(t,'scrape',(x,y+.058,.920),sec=1.82)
                travel(t,'select',(x,y+.046,1.047))
                if self.soil[n]<.055:
                    break
        travel(t,'release_tool',(*START[BLADE][:2],1.074))
        travel(t,'release_tool',(*START[BLADE][:2],.929))
        let_go(t,'release_tool')
        t.mark('cleared')
        drive(t,DOOR,1.,'open',49)
        slide(t,self.rack_drive,BASKET,-.42)
        self.hinge.GetTargetPositionAttr().Set(89.)
        t.targets[TINES]=89.
        t.tick('fold',31)
        self.hinge.GetStiffnessAttr().Set(0.)
        t.targets.pop(TINES,None)
        for n in (PANS[2],PANS[0],PANS[1],POT):
            grasp(t,n,G_POT if n==POT else G_PLATE,20.)
            a=START[n]
            x,y,z=TARGET[n]
            travel(t,'lift',(*a[:2],1.112))
            R=Rotation.from_euler('z',137.,degrees=True).as_matrix() if n==POT else np.eye(3)
            # Stay on the worktop side of the parked wrist until X is
            # aligned over the open rack. A direct diagonal from A or B
            # grazes the right camera around (-.69,.02,1.11).
            if n in PANS:
                travel(t,'over_rack',(x,.218,1.136))
            travel(t,'over_rack',(x,-.228,1.136),R,sec=2.82 if n==POT else None)
            travel(t,'lower',(x,-.228,.372))
            travel(t,'place',(x,y-.42,.372))
            travel(t,'place',(x,y-.42,z+.002))
            let_go(t,'place')
        t.mark('stow')
        slide(t,self.rack_drive,BASKET,0.)
        self.rack_drive.GetStiffnessAttr().Set(0.)
        self.rack_drive.GetDampingAttr().Set(22.)
        t.targets.pop(BASKET,None)
        drive(t,DOOR,0.,'close',53)
        t.release()


def score(rows):
    end=rows[-20:]
    m=end[-1]['metrics']
    out=dict(
        clear_robot=not any(v>0 and any(a.startswith('robot_') for a in pair.split('/'))
                and any(a in (*PANS,POT,BLADE) for a in pair.split('/'))
                for r in rows for pair,v in r['contacts_Ns'].items()),
        decant=rows[0]['metrics']['liquid_ml']>=100. and m['receiver_ml']>152. and m['lost_liquid_ml']<3. and m['liquid_ml']<2.,
        conservation=all(r['metrics']['balance_error_ml']<1.e-4 and abs(10.5-r['metrics']['residue_g']-r['metrics']['caddy_g'])<1.e-4 for r in rows),
        pouring=consecutive(rows,lambda r:r['metrics']['flow_ml_s']>1. and stream(r)[1] and tilt(r,POT)>30,6),
        scrape_order=first(rows,lambda r:r['metrics']['receiver_ml']>145)<first(rows,lambda r:r['metrics']['scraper_N']>.10),
        scraped=m['caddy_g']>10.3 and m['residue_g']<.2,
        tines=max(r['metrics']['tine_deg'] for r in rows)>83. and min(r['metrics']['tine_deg'] for r in end)>80.,
        handle=m['handle_axis_x']<-.45 and m['handle_clearance_mm']>=5.,
        spray=m['spray_gap_mm']>6. and m['min_spacing_mm']>=4.,
        free=all(r['metrics']['door_deg']<2 and abs(r['metrics']['rack_extension_mm'])<6. for r in end),
        original=touched(end,STOCK,BASKET) and dist(end[-1],STOCK,rows[0]['xyz_m'][STOCK])<.023)
    for n in (*PANS,POT):
        out['placed_'+n]=stable(end,n,TARGET[n],.024) and all(impulse(r,n,BASKET)>.001 for r in end)
        if n in PANS:
            out['clean_'+n]=touched(rows,n,BLADE,.1) and m['sweep_m'][n]>.078
    return out
