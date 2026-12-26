"""05E and 05P on kitchen 05's original oak peninsula. No support table or scales."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from . import room,stock,visual as v,drying,orchard,linear
from .handling import Hold,Group,impulse,loads,common,transfer
from .protocol import canonical
from .produce import progress,section_load

BASE=np.array([1.901,-.092,.953])
BOXES=('Order0','Order1')
LIDS=('Cover0','Cover1')
SPARE=('OtherApple','OtherPear')
LIVE='peninsula-05-v4'
FRUIT='peninsula-05-v6'
# Measured full shape, including stem. Centre each independent body on its
# own visual and collision frame. Drawer sides clear the taller fruit.
SPARE_DIMS=((.073,.073,.078),(.063,.063,.094))
DRAWER_LIP=.105
FILM=('Sieve0','DripBowl0','Sprinkle0','Sheet0','Scabbard')
DIM=(.234,.259)
LIP=.074
DRAWER=np.array([-.178,-.297,0.])
PULP=np.array([.134,-.419,0.])
STEM=np.array([0.,.155,0.])
SIEVE=np.array([0.,-.327,0.])
Z=.066
HOME={'Knife0':(.264,.008),'Scoop0':(.2,-.224),'WedgeKnife0':(.012,-.232)}
PLATE=tuple(np.array([x,.375,.0007]) for x in (.144,-.144))
BENTO=tuple(np.array([x,.295,.0007]) for x in (.139,-.139))
SEAT=tuple(np.array([x,.601,.0087]) for x in (.139,-.139))
MASSES={'Knife0':.288,'WedgeKnife0':.272,'Scoop0':.194,'Sprinkle0':.146,
        'Sheet0':.108,'OtherPear':.177,'OtherApple':.162}
SEED=('05P','05E')


@dataclass(frozen=True)
class Cut:
    name:str
    actor:str
    center:tuple
    depth:float
    targets:tuple
    release:tuple
    mode:str


def catalogue(key):
    parts,tools=stock.catalog(key)
    if key=='05P':
        cuts=[Cut(u.name,u.mode=='scoop' and 'Scoop0' or 'WedgeKnife0',u.center,u.depth,
                  u.targets,u.targets,u.mode) for u in tools]
        return parts,sorted(cuts,key=lambda u:u.mode!='scoop')
    cuts=[]
    for u in tools:
        sequence=[next(p for p in parts if p.name==n) for n in u.targets]
        for j in range(len(sequence)-1,0,-1):
            before,after=sequence[j-1:j+1]
            cut=((before.p[0]+after.p[0])/2,before.p[1])
            cuts.append(Cut(u.lot+'_'+str(j),'Knife0',cut,u.depth,(before.name,after.name),(after.name,),'slice'))
    return parts,cuts


def brick(stage,node,name,p,dim,r,c,kind):
    """A functional rounded solid. Edge clearances use exactly the same envelope."""
    from ..finishes import bevel
    from pxr import UsdPhysics as P
    shape=bevel(stage,node,name,p,dim,r,.0012,c,kind)
    P.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
    return shape


def upright(stage,node,name,profile,c,kind):
    from ..finishes import lathe
    from pxr import UsdPhysics as P
    mesh=lathe(stage,node,name,0,0,profile,c,kind)
    P.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    return mesh


def circle_wall(stage,node,r,z0,z1,shade,width=.004,count=32):
    """Closed solid rim sectors leave a physically open bore. Each visible sector collides."""
    from pxr import UsdPhysics as P
    from ..shape import mesh,material
    inner=r-width*.5
    outer=r+width*.5
    h=min(.00065,width*.21)
    profile=[(inner,z0),(outer,z0),(outer,z1-h),(outer-h,z1),
             (inner+h,z1),(inner,z1-h)]
    n=len(profile)
    faces=[(j,j+n,(j+1)%n+n,(j+1)%n) for j in range(n)]
    faces.extend([tuple(range(n)),tuple(reversed(range(n,2*n)))])
    for j in range(count):
        points=[(s*math.cos(a),s*math.sin(a),z)
                for a in (math.tau*j/count,math.tau*(j+1)/count) for s,z in profile]
        segment=mesh(stage,node,'Rim%d'%j,points,faces,[shade]*(2*n))
        P.CollisionAPI.Apply(segment.GetPrim()).CreateCollisionEnabledAttr(True)
        P.MeshCollisionAPI.Apply(segment.GetPrim()).CreateApproximationAttr('convexHull')
        if node.GetName() in ('Sieve0','Scoop0','WedgeKnife0'):
            material(stage,segment,'WroughtRim',(.514,.547,.56),.235,.814)
        else:
            material(stage,segment,'Glaze'+''.join(str(int(q*255)) for q in shade),shade,.217,.018)


def caddy(stage,node,dims,h,c,divider=False):
    """Open container built from the actual solid floor, four rails and optional separator."""
    x,y=dims
    brick(stage,node,'Floor',(0.,0.,.002),(x,y,.004),.008,c,'rubber')
    for i,s in enumerate((-1,1)):
        brick(stage,node,'Edge'+str(i),(0.,s*(.5*y-.002),.5*(h+.004)),(x,.004,h-.004),
              .0017,c,'rubber')
        brick(stage,node,'End'+str(i),(s*(.5*x-.002),0.,.5*(h+.004)),(.004,y-.008,h-.004),
              .0017,c,'rubber')
    if divider:
        brick(stage,node,'Divider',(0.,0.,.5*h),(.004,y-.008,h-.008),.00173,c,'rubber')


def board(stage,mode):
    b=v.body(stage,'Board',BASE+([0,-.009,0] if mode=='05E' else [0.,.004,0.]))
    if mode=='05E':
        # Four connected bamboo solids leave a true 27 x 66 mm handle cutout.
        # The load-bearing work area is continuous under all eighteen seams.
        wood=(.618,.383,.174)
        brick(stage,b,'CuttingDeck',(-.017,0.,.008),(.436,.194,.016),.024,wood,None)
        brick(stage,b,'Heel',(.234,0.,.008),(.012,.175,.016),.005,wood,None)
        # Finger opening is between x=.201 and x=.228. The outside edge
        # sits clear of the scabbard. No floor or image covers the hole.
        for sign in (-1,1):
            brick(stage,b,'Bridge'+str(sign+1),(.216,sign*.065,.008),(.048,.064,.016),.016,wood,None)
        m=v.Surface()
        for row in range(96):
            y=(row/95-.5)*.177
            for column in range(31):
                x=(column/30-.5)*.413-.017
                f=.951+.064*math.cos(row*2.435+.532*math.sin(51.*x))+.031*math.cos(x*42+row*.559)
                m.pts.append((x,y+.00091*math.cos(30*x+row*.117),.01605))
                m.colours.append(tuple(c*f for c in wood))
                if row and column:
                    i=row*31+column
                    m.faces.append((i-32,i-31,i,i-1))
        m.emit(stage,b,'Bamboo')
    else:
        brick(stage,b,'ChoppingMat',(0.,0.,.008),(.492,.254,.016),.033,(.62,.711,.65),'rubber')
        for j,x in enumerate((-.238,.238)):
            v.rect(stage,b,'Knurl'+str(j),(x,0.,.01605),(.006,.171,.0002),(.041,.218,.144),False)


def knife(stage,node):
    from ..finishes import grain,lathe
    from pxr import UsdPhysics as P
    # A single broad kitchen bench knife, honed edge down and rounded wooden grip.
    brick(stage,node,'Edge',(0.,0.,.018),(.0036,.099,.036),.0016,(.562,.604,.625),'alloy')
    brick(stage,node,'Spine',(0.,0.,.04),(.008,.1,.008),.003,(.38,.42,.438),'alloy')
    profile=[((0.,0.,z),w,d) for z,w,d in [(-.064,.003,.003),(-.062,.009,.010),(-.054,.011,.013),
            (-.022,.009,.012),(.022,.009,.012),(.054,.011,.013),(.062,.009,.010),(.064,.003,.003)]]
    handle=grain(stage,node,'Walnut',profile)
    handle.AddTranslateOp().Set((0.,0.,.053))
    handle.AddRotateXOp().Set(90.)
    P.CollisionAPI.Apply(handle.GetPrim()).CreateCollisionEnabledAttr(True)
    P.MeshCollisionAPI.Apply(handle.GetPrim()).CreateApproximationAttr('convexHull')
    for j,y in enumerate((-.038,.038)):
        lathe(stage,node,'Pin'+str(j),0,y,[(.0022,.065),(.0021,.0657)],(.535,.355,.147),'copper')


def dry_stage(a,stage):
    from ..finishes import lathe
    # The knife stands in a narrow slotted rest on the actual counter.
    holder=v.body(stage,'Scabbard',BASE+[*HOME['Knife0'],0.])
    for j,x in enumerate((-.013,.013)):
        brick(stage,holder,'Cheek'+str(j),(x,0.,.015),(.016,.106,.03),.004,(.232,.096,.031),None)
    bucket=v.body(stage,'Trimmings',BASE+STEM)
    caddy(stage,bucket,(.337,.102),.027,(.396,.506,.42))
    # One round collector under a single open-wire draining rack.
    basin=v.body(stage,'DripBowl0',BASE+SIEVE)
    v.rect(stage,basin,'Base',(0,0,.002),(.195,.004),(.394,.556,.525))
    circle_wall(stage,basin,.193,.004,.057,(.527,.719,.627))
    rack=v.body(stage,'Sieve0',BASE+SIEVE)
    circle_wall(stage,rack,.193,.057,.077,v.SILVER)
    for j in range(-19,20):
        x=j*.0096
        span=2*math.sqrt(.192**2-x*x)
        v.rect(stage,rack,'Wire'+str(j+19),(x,0.,Z-.0014),(.0038,span,.0028),v.SILVER)
    for j in (-1,0,1):
        y=j*.106
        span=2*math.sqrt(.192**2-y*y)
        v.rect(stage,rack,'Brace'+str(j+1),(0.,y,Z-.004),(span,.004,.003),v.SILVER)
    # A transparent salt cellar with a perforated steel cap is turned upside down.
    shaker=v.body(stage,'Sprinkle0',BASE+[.241,-.166,.042],MASSES['Sprinkle0'])
    body=upright(stage,shaker,'Glass',[(.021,-.041),(.026,-.038),(.026,.014),(.021,.023),(.018,.024)],(.741,.828,.847),None)
    body.CreateDisplayOpacityAttr([.41])
    v.rect(stage,shaker,'Salt',(0.,0.,-.014),(.023,.044),(.858,.854,.744),False)
    upright(stage,shaker,'PerforatedCap',[(.018,.023),(.020,.025),(.020,.037),(.017,.041)],v.SILVER,'alloy')
    for k in range(13):
        t=k*math.tau/12.
        radius=.013 if k else .0
        v.rect(stage,shaker,'Aperture%d'%k,(radius*math.cos(t),radius*math.sin(t),.04105),(.0012,.00022),v.INK,False)
    sheet=v.body(stage,'Sheet0',BASE+[-.25,-.315,.0105],MASSES['Sheet0'])
    pad=brick(stage,sheet,'Cotton',(0,0.,0.),(.058,.263,.019),.008,v.IVORY,None)
    a.cloth=pad
    a.cloth.GetDisplayColorPrimvar().SetInterpolation('constant')
    a.cloth.GetDisplayColorAttr().Set([v.IVORY])
    for j in range(7):
        v.rect(stage,sheet,'Weave%d'%j,(-.022+.007*j,0.,.0095),(.00071,.238,.0002),(.561,.542,.491),False)
    a.layers={}
    pool=v.Surface()
    for i in range(4):
        for j in range(4):
            pool.lump(((i-1.5)*.066,(j-1.5)*.066,.00448),(.020,.012,.000465),(.86,.482,.125),
                      18,9,yaw=i+.33*j,jitter=.073)
    drops=pool.emit(stage,basin,'Liquid')
    drops.MakeInvisible()
    a.pools=[(drops,np.asarray(drops.GetPointsAttr().Get()).copy())]
    a.pads=[]
    for i,n in enumerate(BOXES):
        plate=v.body(stage,n,BASE+PLATE[i],.407)
        v.rect(stage,plate,'Foot',(0.,0.,.002),(.085,.004),(.754,.729,.645))
        v.rect(stage,plate,'Base',(0.,0.,.006),(.13,.004),(.782,.766,.698))
        circle_wall(stage,plate,.128,.008,.018,(.702,.765,.748))
        lathe(stage,plate,'Stripe',0.,0.,[(.118,.0081),(.122,.0082)],(.032,.144,.183),'glaze',caps=False)


def fruit_tools(stage):
    """A hollow tube corer and a hand-held radial slicer with load-bearing wings."""
    from ..finishes import lathe
    core=v.body(stage,'Scoop0',BASE+[*HOME['Scoop0'],.0008],MASSES['Scoop0'])
    circle_wall(stage,core,.0084,.0,.027,(.54,.573,.58),.0022,16)
    # An open stainless bore allows the woody stalk to enter under the grip.
    upright(stage,core,'Ferrule',[(.0094,.026),(.0115,.028),(.0115,.036)],v.SILVER,'alloy')
    upright(stage,core,'Palm',[(.011,.036),(.014,.04),(.015,.052),(.017,.066),
            (.017,.072),(.015,.077),(.011,.079)],(.242,.096,.033),None)
    lathe(stage,core,'Band',0.,0.,[(.0168,.066),(.0173,.067),(.0173,.069),(.0168,.07)],
          (.623,.377,.156),'copper',caps=False)
    wedge=v.body(stage,'WedgeKnife0',BASE+[*HOME['WedgeKnife0'],.0008],MASSES['WedgeKnife0'])
    circle_wall(stage,wedge,.041,.014,.025,(.434,.474,.496),.003,32)
    for j in range(8):
        theta=math.tau*j/8
        # Every visible blade is the active collider on the associated radial seam.
        facet=v.rect(stage,wedge,'Hone'+str(j),(.026*math.cos(theta),.026*math.sin(theta),.010),
                     (.028,.003,.020),v.SILVER,yaw=theta)
        from ..shape import material
        material(stage,facet,'FingerBlade',(.535,.596,.632),.224,.82)
    for j in range(18):
        theta=math.tau*j/18
        v.rect(stage,wedge,'Hub'+str(j),(.012*math.cos(theta),.012*math.sin(theta),.012),
            (.002,.0043,.019),v.SILVER,yaw=theta)
    for j,s in enumerate((-1,1)):
        brick(stage,wedge,'Strut'+str(j),(s*.044,0.,.021),(.018,.022,.009),
              .004,(.318,.373,.392),'alloy')
        brick(stage,wedge,'Palm'+str(j),(s*.057,0.,.026),(.021,.064,.020),
              .009,(.026,.184,.146),'rubber')


def fruit_stage(a,stage):
    from ..finishes import bevel
    drawer=v.body(stage,'ProduceDrawer',BASE+DRAWER)
    caddy(stage,drawer,(.155,.245),DRAWER_LIP,(.497,.329,.164))
    brick(stage,drawer,'Pull',(.0,-.128,.046),(.098,.018,.018),.008,(.231,.162,.102),'alloy')
    for i,n in enumerate(SPARE):
        q=BASE+[(-1 if not i else 1)*.196,.074,room.BOARD+SPARE_DIMS[i][2]*.5+.0006]
        root=v.body(stage,n,q,MASSES[n])
        orchard.spare(stage,root,i,SPARE_DIMS[i])
    bowl=v.body(stage,'Trimmings',BASE+PULP)
    v.rect(stage,bowl,'Base',(0.,0.,.002),(.085,.004),v.IVORY)
    circle_wall(stage,bowl,.083,.004,.044,(.689,.75,.656))
    for i,n in enumerate(BOXES):
        c=v.TICKETS[i]
        tub=v.body(stage,n,BASE+BENTO[i],.209)
        caddy(stage,tub,DIM,LIP,(.729,.753,.674),divider=True)
        lid=v.body(stage,LIDS[i],BASE+SEAT[i],.097)
        brick(stage,lid,'Seal',(0.,0.,.003),(DIM[0]+.013,DIM[1]+.013,.006),.017,c,'rubber')
        for j,s in enumerate((-1,1)):
            brick(stage,lid,'ChannelA'+str(j),(0.,s*(DIM[1]*.5+.005),-.004),
                  (DIM[0]+.013,.003,.008),.001,c,'rubber')
            brick(stage,lid,'ChannelB'+str(j),(s*(DIM[0]*.5+.005),0.,-.004),(.003,DIM[1],.008),.001,c,'rubber')
            brick(stage,lid,'Grip'+str(j),(0.,s*(DIM[1]*.5+.005),.005),(.062,.019,.009),.008,v.IVORY,'rubber')
        v.number(stage,lid,'Ticket',(0.,0.,.0064),i+1,.017,v.IVORY)

def rack_offset(p):
    j=p.shape[0]
    return np.array([.066*(j%2+2*p.dest-1.5),.066*(j//2-1.5),Z+.009])


def plate_offset(p):
    j=p.shape[0]
    angle=(-3,-2,4,-1,3,0,2,1)[j]*math.pi/4
    return np.array([.082*math.cos(angle),.082*math.sin(angle),.017])


class Drain:
    """A finite salt dose falls from the inverted shaker on supported slices."""
    def __init__(self,parts):
        self.names=[p.name for p in parts if p.form=='round']
        self.salt=dict.fromkeys(self.names,0.)
        self.water=dict(self.salt)
        self.surface=self.water
        self.exuded=dict(self.salt)
        self.pool=[0.]
        self.blots=[0.]
        self.available=8.
        self.prev=None

    def update(self,row):
        xyz=row['xyz_m']
        R=np.asarray(row['rot']['Sprinkle0'])
        outlet=np.asarray(xyz['Sprinkle0'])+.041*R[:,2]
        motion=0. if self.prev is None else float(np.linalg.norm(self.prev[:2]-outlet[:2])*20)
        self.prev=outlet
        wet=False
        force=0.
        for n in self.names:
            delta=outlet-xyz[n]
            on=impulse(row,'Sieve0',n)>1.e-5
            if on and R[2,2]<-.925 and motion>.017 and .025<delta[2]<.088 and np.linalg.norm(delta[:2])<.039:
                portion=min(self.available,.245*.05)
                self.salt[n]+=portion
                self.available-=portion
                wet=True
            if on and self.salt[n]>.01:
                delta=min(.73-self.exuded[n],1.33*self.salt[n]*.05)
                self.exuded[n]+=delta
                self.water[n]+=delta
                collected=min(max(0.,self.water[n]-.245),.0075)
                self.pool[0]+=collected
                self.water[n]-=collected
            pressure=impulse(row,n,'Sheet0')/.05
            if on and pressure>.025:
                force+=pressure
                take=min(self.water[n],.05*min(.64,pressure*1.5),6.-self.blots[0])
                self.blots[0]+=take
                self.water[n]-=take
        return dict(salt_g=self.salt.copy(),surface_g=self.water.copy(),expelled_g=self.exuded.copy(),
            shaker_g=self.available,shaker_active=wet,shaker_axis=float(R[2,2]),pad_g=self.blots.copy(),
            pool_ml=self.pool.copy(),blot_N=force,liquid_ml=self.pool[0],sheet_gain_g=self.blots[0],
            surface_water_g=sum(self.water.values()),sheet_saturation_pct=self.blots[0]/6.*100.,
            min_salt_g=min(self.salt.values()),max_salt_g=max(self.salt.values()),
            water_error_g=abs(sum(self.water.values())+self.blots[0]+self.pool[0]-sum(self.exuded.values())),
            salt_error_g=abs(sum(self.salt.values())+self.available-8.))


def signal(row,job,parts):
    names=[p.name for p in parts if p.lot in {q.lot for q in parts if q.name in job.targets}]
    edge=sum(impulse(row,job.actor,name) for name in job.targets)*20.
    support=sum(impulse(row,'Board',name) for name in names)*20.
    weight=sum(p.g*.00981 for p in parts if p.name in names)
    position=np.asarray(row['xyz_m'][job.actor])-BASE
    xy=math.dist(position[:2],job.center)
    blade=position[2]-room.BOARD
    return dict(contact_N=edge,support_N=support,down_N=max(0.,min(edge,support-weight)),
                edge_m=blade,xy_error_m=xy,
                registered=xy<(.005 if job.mode=='slice' else .010) and abs(blade-job.depth)<.013
                           and row['rot'][job.actor][2][2]>.966)


def blade_run(a,t,jobs):
    """One physical tool. For the blade each adjacent joint is cut in a new stroke."""
    n=jobs[0].actor
    pads={'Knife0':(.008,.043,.021),'Scoop0':(.009,.009,.060),'WedgeKnife0':(.057,.022,.026)}
    mass=MASSES[n]
    t.grip=g=Group(t.k,[Hold(n,mass,pads[n],20.)])
    def route(phase,x,y,h,dt):
        g.route(t,phase,{n:BASE+[x,y,h]},dt)
    a.cam='cut'
    route('pick_tool',*HOME[n],.151,.57)
    for idx,job in enumerate(jobs):
        x,y=job.center
        h=room.BOARD+job.depth
        spacing=bool(idx and job.mode=='slice' and abs(jobs[idx-1].center[0]-x)<.03)
        route('register',x,y,h+.043,.18 if spacing else .96)
        preload=.049 if mass<.2 else .039
        route('stroke',x,y,h-preload,.34)
        for k in range(66):
            if t.last['metrics']['cutting'][job.name]['fracture_m']>=job.depth:break
            t.tick('stroke')
        t.tick('stroke',4)
        if idx in (0,len(jobs)-1):t.mark('loaded_'+job.name)
        route('clear_blade',x,y,h+.043,.37)
        for _ in range(9):
            if job.name in a.released:break
            t.tick('clear_blade')
        if job.name not in a.released:
            t.warnings.append('No supported cut at '+job.name)
            t.grip=None
            return False
    route('stow_tool',*HOME[n],.146,.97)
    route('stow_tool',*HOME[n],.002,.7)
    t.tick('stow_tool',4)
    t.grip=None
    t.tick('rest',7)
    return True


def season(a,t):
    from scipy.spatial.transform import Rotation
    a.cam='drain'
    n='Sprinkle0'
    t.grip=g=Group(t.k,[Hold(n,MASSES[n],(.013,.013,.03),5.)])
    home=t.k.read(n)[0].copy()
    high=np.array([*home[:2],BASE[2]+.227])
    g.route(t,'pick_salt',{n:high},.78)
    g.turn[n]=Rotation.from_rotvec([math.pi*.63,0.,0.]).as_matrix()
    g.route(t,'tilt_salt',{n:BASE+SIEVE+[-.142,-.099,.212]},1.16)
    g.turn[n]=Rotation.from_rotvec([math.pi,0.,0.]).as_matrix()
    g.route(t,'aim_salt',{n:BASE+SIEVE+[-.142,-.099,.166]},.84)
    for i in range(4):
        y=(i-1.5)*.066
        x=.142*(-1)**i
        g.route(t,'salt',{n:BASE+SIEVE+[x,y,.166]},1.62)
        if i<3:g.route(t,'advance',{n:BASE+SIEVE+[x,y+.066,.166]},.41)
    g.turn[n]=Rotation.from_rotvec([math.pi*.48,0.,0.]).as_matrix()
    g.route(t,'right_salt',{n:BASE+SIEVE+[-.142,.099,.205]},.86)
    g.turn[n]=np.eye(3)
    g.route(t,'return_salt',{n:high},1.03)
    g.route(t,'return_salt',{n:home+[0.,0.,.002]},.71)
    t.grip=None
    t.tick('drain',37)
    for _ in range(204):
        if min(a.ledger.exuded.values())>=.72:break
        t.tick('drain')
    t.mark('exudate')


def wick(a,t):
    n='Sheet0'
    t.grip=g=Group(t.k,[Hold(n,MASSES[n],(.018,.099,.005),6.)])
    home=t.k.read(n)[0].copy()
    high=np.array([*home[:2],BASE[2]+.18])
    g.route(t,'pick_cloth',{n:high},.72)
    for i in range(4):
        center=BASE+SIEVE+[(i-1.5)*.066,0.,0.]
        g.route(t,'align_pad',{n:center+[0.,0.,.136]},.62)
        g.route(t,'blot',{n:center+[0.,0.,Z+.007]},.55)
        t.tick('blot',27)
        if i==2:t.mark('blot')
        g.route(t,'remove_pad',{n:center+[0.,0.,.145]},.54)
    g.route(t,'return_cloth',{n:high},1.16)
    g.route(t,'return_cloth',{n:home+[0,0,.002]},.79)
    t.grip=None
    t.tick('pad_rest',7)


def serve_dry(a,t,*,blot=True):
    a.cam='cuts'
    ends=[p for p in a.parts if p.form=='end']
    goals={p.name:BASE+STEM+[(i-1.5)*.074,0.,.036] for i,p in enumerate(ends)}
    transfer(t,[section_load(p) for p in ends],goals,BASE[2]+.158,'trimmings')
    waves=[[p for p in a.parts if p.form=='round' and p.shape[0]//2==i] for i in range(4)]
    goals={p.name:BASE+SIEVE+rack_offset(p) for wave in waves for p in wave}
    linear.coins(t,a,waves,goals,'lay_on_sieve')
    season(a,t)
    if blot:wick(a,t)
    a.cam='wide'
    for wave in waves:
        goals={p.name:t.k.read(BOXES[p.dest])[0]+plate_offset(p) for p in wave}
        transfer(t,[Hold(p.name,p.g*.001,(.006,.012),3.,0.,linear.FLAT) for p in wave],
                 goals,BASE[2]+.189,'plate',durations=(.65,1.53,.69))
    a.cam='drain'
    t.tick('inspect_liquid',8)
    a.cam='finish'


def serve_fruit(a,t,*,close_both=True):
    a.cam='fruit'
    targets={n:BASE+DRAWER+[.0,.047 if i else -.047,.008+SPARE_DIMS[i][2]*.5] for i,n in enumerate(SPARE)}
    transfer(t,[Hold(n,MASSES[n],(.012,.012),5.) for n in SPARE],targets,
             BASE[2]+.215,'put_away',durations=(.69,1.2,.76))
    if not blade_run(a,t,[q for q in a.jobs if q.mode=='scoop']):return
    a.cam='fruit'
    cores=[p for p in a.parts if p.form=='core']
    dest={p.name:BASE+PULP+[(i-.5)*.067,.0,.038] for i,p in enumerate(cores)}
    transfer(t,[section_load(p) for p in cores],dest,BASE[2]+.184,'discard_cores')
    t.mark('cored_pair')
    if not blade_run(a,t,[q for q in a.jobs if q.mode=='radial']):return
    a.cam='wide'
    for i,kind in enumerate(('apple','pear')):
        group=[p for p in a.parts if p.kind==kind and p.form=='sector']
        for side in (0,1):
            # Two opposing allocations travel one after the other, keeping the
            # wedges apart along their original radial order.
            wave=sorted([p for p in group if p.dest==side],key=lambda p:p.p[1])
            targets={p.name:t.k.read(BOXES[side])[0]+[(i-.5)*.114,(j-1.5)*.049,.036]
                     for j,p in enumerate(wave)}
            transfer(t,[section_load(p) for p in wave],targets,BASE[2]+.181,'fill_'+kind,
                     durations=(.65,1.32,.71))
    a.cam='boxes'
    t.tick('open_boxes',11)
    t.mark('both_compartments')
    fitted=LIDS if close_both else LIDS[:1]
    targets={n:t.k.read(BOXES[i])[0]+[0.,0.,LIP+.002] for i,n in enumerate(fitted)}
    transfer(t,[Hold(n,.097,(.065,.062),6.) for n in fitted],targets,BASE[2]+.190,
             'close',durations=(.63,1.23,.76),settle=.61)
    a.cam='finish'


def supported_in(r,n,receiver,half,center=(0.,0.)):
    x=r['xyz_m']
    d=np.asarray(r['rot'][receiver]).T@np.subtract(x[n],x[receiver])
    return (impulse(r,n,receiver)>1.e-6 and .003<d[2]<.080 and
            all(abs(d[j]-center[j])<half[j] for j in range(2)))


def field(key,parts,jobs,started,broken,r,ledger):
    """Derive private metrics and policy frames from raw measured channels."""
    xyz=r['xyz_m']
    c=r['metrics']['cutting']
    mass=r['mass_g']
    food=[p for p in parts if p.dest>=0]
    scrap=[p for p in parts if p.dest<0]
    finished=lambda j:c[j.name]['fracture_m']>=j.depth
    force=sum(c[j.name]['contact_N'] for j in jobs)
    pieces={}
    zones={}
    alias={}
    r['pieces']=pieces
    r['zones']=zones
    def point(name,n):alias[name]=(n,(0.,0.,0.))
    def register(p,kind,source,dim):
        pieces[p.name]=dict(kind=kind,source=source,dims_m=list(dim),mass_g=mass[p.name])
    residue=sum(mass[p.name] for p in scrap if not supported_in(r,p.name,'Trimmings',
                (.154,.043) if key=='05E' else (.067,.067)))
    m=r['metrics']
    m.update(joined_cuts=sum(len(j.release) if j.mode!='radial' else len(j.release)-1 for j in jobs if not finished(j)),
             balance_error_g=abs(sum(p.g-mass[p.name] for p in parts)),
             knife_N=force,scrap_capture_pct=100.-100.*residue/sum(p.g for p in scrap))
    if key=='05E':
        for p in food:register(p,'round',p.lot,p.size[::-1])
        for i,s in enumerate('ab'):
            alias['plate_'+s]=(BOXES[i],(0.,0.,.023))
            zones['plate_'+s]=[.25,.25,.030]
        point('knife','Knife0')
        point('salt_shaker','Sprinkle0')
        point('sheet','Sheet0')
        m.update(ledger.update(r))
        overlap=max(0.,max(1.-math.dist(xyz[p.name][:2],xyz[q.name][:2])/.056
                           for i,p in enumerate(food) for q in food[:i]))
        complete={name for j in jobs if finished(j) for name in j.release}
        m.update(whole_count=sum(not any(q in complete for q in (p.name for p in parts if p.lot==lot))
                        for lot in {p.lot for p in parts}),
            round_count=sum(p.name in complete for p in food),thickness_spread_mm=1000.*(
            max(p.size[0] for p in food)-min(p.size[0] for p in food)),max_overlap_pct=100.*overlap,
            sieve_clearance_mm=1000.*(xyz['Sieve0'][2]+Z-.0028-xyz['DripBowl0'][2]-.004))
        m['balance_error_g']+=m['water_error_g']+m['salt_error_g']
    else:
        for p in food:register(p,p.kind+'_wedge','ripe_'+p.kind,p.size)
        point('corer','Scoop0')
        point('knife','WedgeKnife0')
        alias['drawer']=('ProduceDrawer',(0.,0.,(DRAWER_LIP+.004)*.5))
        zones['drawer']=[.147,.237,DRAWER_LIP-.004]
        a_count=0
        for i,s in enumerate('ab'):
            n=BOXES[i]
            for j,kind in enumerate(('apple','pear')):
                zone='box_'+s+'_'+kind
                alias[zone]=(n,((j-.5)*.115,0.,(LIP+.004)/2))
                zones[zone]=[(DIM[0]-.012)*.5,DIM[1]-.008,LIP-.004]
            name=('apple','pear')[i]
            point(name+'_spare',SPARE[i])
            pieces[name+'_spare']=dict(kind=name+'_unripe',source='other_'+name,
                                        dims_m=list(SPARE_DIMS[i]),mass_g=mass[SPARE[i]])
            point('lid_'+s,LIDS[i])
            off=np.asarray(r['rot'][n]).T@np.subtract(xyz[LIDS[i]],xyz[n])
            gap=max(abs(off[2]-LIP),max(abs(off[:2]))-.0035)
            m['lid_'+s+'_gap_mm']=gap*1000.
            m['lid_'+s+'_clips']=sum(abs(off[j])<.0035 and gap<.001 for j in (0,1)) if impulse(r,LIDS[i],n)>0 else 0
            a_count+=int(supported_in(r,SPARE[i],'ProduceDrawer',(.038,.091)))
        cores=sum(finished(j) for j in jobs if j.mode=='scoop')
        sliced=sum(finished(j) for j in jobs if j.mode=='radial')
        m.update(whole_count=4-cores,selected_ripe_count=a_count,extracted_cores=cores,
                 corer_N=sum(c[j.name]['contact_N'] for j in jobs if j.mode=='scoop'),
                 wedge_count=8*sliced,core_on_food_g=residue,spare_cuts=sum(
                 impulse(r,n,u)>0 for n in SPARE for u in ('Scoop0','WedgeKnife0')))
    canonical(r,alias)


class Action:
    complete=True
    base=BASE

    def __init__(self,key,b,spec):
        self.key=key
        self.parts,self.jobs=catalogue(key)
        self.wet=key=='05E'
        self.ledger=Drain(self.parts) if self.wet else None
        self.depth=dict.fromkeys((j.name for j in self.jobs),0.)
        self.released=set()
        self.joints={j.name:[] for j in self.jobs}
        tools=('Knife0',)+FILM if self.wet else ('Scoop0','WedgeKnife0','ProduceDrawer')+SPARE+LIDS
        self.names=('Board','Trimmings')+tools+BOXES+tuple(p.name for p in self.parts)
        self.cam='kitchen'
        spec.pop('portion',None)
        x,y,h=b.fn['parking']['prep']
        spec.update(parking_m=[x,y,0.],heading_rad=h,watch=[],initial={})
        self.limits=['Native peninsula p2613, bounded external force assistance, no robot grasp or separate scales.',
          'Predefined cohesive seams use a supported force dose and release on tool withdrawal. '
          'The blade does not cut continuously through deformable tissue.',
          'Ambient temperature assumed equilibrated to 22 C.']
        if self.wet:
            self.limits+=['One upright bench knife performs eighteen individual strokes. The tray is a fixed wire sieve.',
              'Inverted moving shaker, pressure blotting and salt extraction drive a lumped ledger. '
              'The droplets have no collision shape. Physical inertias omit mobile water and individual grains.']
        else:
            self.limits+=['One corer and one eight-way fruit slicer reused on both ripe fruits. '
                'Skin and inventory distinguish the uncut spares. Lids are gravity seats, no airtightness model.']

    def build(self,stage):
        from ..services.prep_scene import attach
        from pxr import UsdGeom as G,Usd
        top=stage.GetPrimAtPath('/World/peninsula/p2613')
        if top:
            bb=G.BBoxCache(Usd.TimeCode.Default(),[G.Tokens.default_,G.Tokens.proxy,G.Tokens.guide],useExtentsHint=False,ignoreVisibility=True)
            ext=bb.ComputeWorldBound(top).ComputeAlignedRange()
            if abs(ext.GetMax()[2]-BASE[2])>1.e-5:raise ValueError('Re-survey kitchen 05 peninsula')
        board(stage,self.key)
        if self.wet:
            dry_stage(self,stage)
            blade=v.body(stage,'Knife0',BASE+[*HOME['Knife0'],.0008],MASSES['Knife0'])
            knife(stage,blade)
        else:
            fruit_stage(self,stage)
            fruit_tools(stage)
        roots={}
        for p in self.parts:
            obj=v.body(stage,p.name,BASE+p.p,p.g*.001)
            roots[p.name]=obj
            if p.form=='sector':
                stock.sector_collision(stage,obj,p)
                stock.point_surface(stage,obj,p)
            elif p.form=='core':
                stock.core_mesh(stage,obj,p)
            else:
                stock.other_mesh(stage,obj,p)
                drying.film(self,stage,obj,p)
        for p in self.parts:
            anchor=next(q for q in self.parts if q.lot==p.lot)
            if p.name==anchor.name:continue
            job=next(j for j in self.jobs if p.name in j.release)
            if self.wet:anchor=next(q for q in self.parts if q.name==job.targets[0])
            d=np.subtract(p.p,anchor.p)
            hinge=attach(stage,'Join'+p.name,roots[anchor.name],roots[p.name],d*.5,-d*.5)
            self.joints[job.name].append(hinge.GetJointEnabledAttr())
        self.masses={n:float(stage.GetPrimAtPath('/World/'+n).GetAttribute('physics:mass').Get())*1000.
                 for n in self.names if stage.GetPrimAtPath('/World/'+n).HasAttribute('physics:mass') and
                 stage.GetPrimAtPath('/World/'+n).GetAttribute('physics:mass').Get()}

    def view(self,t):
        if self.cam=='kitchen':return BASE+[0.,.045,.137],[1.165,-.226,.641],77.
        if self.cam=='cut':
            if self.wet:return BASE+[.0,-.03,.052],[.013,.334,.219],72.
            return BASE+[.0,-.02,.055],[-.021,.272,.209],69.
        if self.cam=='cuts':return BASE+[0.,-.157,.043],[.512,.007,.597],71.
        if self.cam=='drain':return BASE+SIEVE+[0.,0.,.083],[.31,.037,.403],79.
        if self.cam=='fruit':return BASE+[0.,-.122,.057],[.514,-.035,.505],66.
        if self.cam=='boxes':return BASE+[0.,.289,.055],[.031,.297,.491],71.
        if self.cam=='finish':
            if self.wet:return BASE+[0.,.228,.049],[.54,.018,.638],63.
            return BASE+[0.,-.036,.043],[.744,.041,.773],65.
        return BASE+[0.,.027,.045],[.833,-.031,.883],73.

    def measure(self,t,row):
        row['temperature_C'].update(dict.fromkeys(self.names,22.))
        row['layout']=LIVE if self.wet else FRUIT
        row['cut_actors']={j.name:j.actor for j in self.jobs}
        row['mass_g']=self.masses
        c=row['metrics']=dict(cutting={},enabled_bonds={})
        for job in self.jobs:
            sig=signal(row,job,self.parts)
            depth=progress(self.depth[job.name],job,sig)
            self.depth[job.name]=depth
            sig['fracture_m']=depth
            if depth>=job.depth and sig['edge_m']>job.depth+.026 and sig['contact_N']<.03 and job.name not in self.released:
                for attr in self.joints[job.name]:attr.Set(False)
                self.released.add(job.name)
            c['cutting'][job.name]=sig
            c['enabled_bonds'][job.name]=sum(int(attr.Get()) for attr in self.joints[job.name])
        c['released']=sorted(self.released)
        field(self.key,self.parts,self.jobs,self.depth,self.released,row,self.ledger)

    def publish(self,t):
        if not self.wet:return
        # The mesh contains sixteen catchments for eight mL of expressed
        # liquid. Reuse only the piece-local salt and surface film shader.
        pools=self.pools
        self.pools=[]
        try:drying.publish(self)
        finally:self.pools=pools
        from pxr import Vt
        if self.ledger.pool[0]>.02:
            pool,base=pools[0]
            points=base.copy()
            points[:,2]=.00404+(base[:,2]-.004)*min(1.,self.ledger.pool[0]/8.)
            pool.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            pool.MakeVisible()
        self.cloth.GetDisplayColorAttr().Set([tuple(c*(1.-.65*self.ledger.blots[0]/6.) for c in v.IVORY)])

    def execute(self,t,*,close_both=True,blot=True):
        self.cam='cut' if self.wet else 'fruit'
        t.tick('inspect',10)
        if self.wet:
            if not blade_run(self,t,self.jobs):return
            serve_dry(self,t,blot=blot)
        else:serve_fruit(self,t,close_both=close_both)
        t.tick('rest',7)
        t.mark('orders')


def evaluate(key,rows):
    """Reintegrate every seam and extraction from measured motion and contact only."""
    if not rows:return {'rows':False}
    parts,jobs=catalogue(key)
    wet=key=='05E'
    active=('Knife0','Sprinkle0','Sheet0') if wet else ('Scoop0','WedgeKnife0')+SPARE+LIDS
    flags=common(rows,active+BOXES+tuple(p.name for p in parts))
    if not all(flags.values()):return flags
    expected={'Board','Trimmings',*active,*BOXES,*(p.name for p in parts)}
    flags['tools']=all(expected<=r['rot'].keys() and r['layout']==(LIVE if wet else FRUIT) and not
                   {'PrepStation','Platform0','Platform1','Knife1','Scoop1','WedgeKnife1','Sheet1'}&r['rot'].keys()
                   for r in rows)
    flags['whole']=all(math.dist(rows[0]['xyz_m'][p.name],BASE+p.p)<.005 for p in parts)
    flags['mass']=all(all(abs(r['mass_g'][p.name]-p.g)<.001 for p in parts) for r in rows)
    flags['on_peninsula']=all(any(impulse(r,n,surface)>.001 for surface in ('p2613','peninsula'))
                                for n in BOXES for r in rows[-16:])
    ledger=Drain(parts) if wet else None
    depths=dict.fromkeys((j.name for j in jobs),0.)
    forced=dict.fromkeys(depths,0)
    matches=True
    broken=set()
    order=[]
    first_wick=None
    collected=None
    for k,r in enumerate(rows):
        m=r['metrics']
        for j in jobs:
            obs=signal(r,j,parts)
            old=depths[j.name]
            new=progress(old,j,obs)
            depths[j.name]=new
            if new>old and any(f['body']==j.actor and f['peak_N']>.05 for f in loads(r)):forced[j.name]+=1
            if new>=j.depth and obs['edge_m']>j.depth+.026 and obs['contact_N']<.03 and j.name not in broken:
                broken.add(j.name)
                order.append(j.name)
            matches &= abs(new-m['cutting'][j.name]['fracture_m'])<1.e-6
            matches &= (m['enabled_bonds'][j.name]==0)==(j.name in broken)
        matches &= sorted(broken)==m['released']
        if wet:
            vals=ledger.update(r)
            matches &= all(m[n]==v for n,v in vals.items())
            if collected is None and vals['liquid_ml']>=3.:collected=k
            if first_wick is None and vals['sheet_gain_g']>.001:first_wick=k
    flags['loaded']=all(v>=4 for v in forced.values())
    flags['reintegrated']=matches
    flags['real_seams']=len(order)==len(jobs)
    tail=rows[-21:]
    if wet:
        flags['eighteen_strokes']=order==[q.name for q in jobs] and len(order)==18
        flags['exude_before_blot']=first_wick is not None and collected is not None and collected<first_wick
        flags['balance']=vals['water_error_g']<.001 and vals['salt_error_g']<.001
        flags['salt_all']=vals['min_salt_g']>=.03 and vals['max_salt_g']<=.6
        flags['wick']=vals['sheet_gain_g']>=1. and vals['surface_water_g']<=2. and vals['sheet_saturation_pct']<=95
        for p in parts:
            if p.dest>=0:
                n=BOXES[p.dest]
                flags[p.name]=all(impulse(r,p.name,n)>1.e-6 and
                    math.dist(r['xyz_m'][p.name][:2],r['xyz_m'][n][:2])<.099 and
                    abs(r['rot'][p.name][2][0])>.956 for r in tail)
            else:flags[p.name]=all(supported_in(r,p.name,'Trimmings',(.154,.043)) for r in tail)
    else:
        flags['core_then_wedge']=len(order)==4 and set(order[:2])=={'Scoop0','Scoop1'}
        flags['spares']=all(supported_in(r,n,'ProduceDrawer',(.038,.091)) for r in tail for n in SPARE)
        flags['no_clearance_cut']=all(impulse(r,n,m)==0 for n in SPARE for m in ('WedgeKnife0','Scoop0') for r in rows)
        for p in parts:
            if p.dest<0:
                flags[p.name]=all(supported_in(r,p.name,'Trimmings',(.067,.067)) for r in tail)
            else:
                side=-.057 if p.kind=='apple' else .057
                flags[p.name]=all(supported_in(r,p.name,BOXES[p.dest],(.042,.109),(side,0.)) for r in tail)
        for box,lid in zip(BOXES,LIDS):
            flags[lid]=all(impulse(r,box,lid)>0. and math.dist(r['xyz_m'][lid],np.asarray(r['xyz_m'][box])+[0.,0.,LIP])<.005 for r in tail)
    return {k:bool(v) for k,v in flags.items()}
