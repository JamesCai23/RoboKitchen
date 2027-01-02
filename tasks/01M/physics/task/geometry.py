"""Parametric asset library. SI units. All geometry generated locally, Z up."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from numpy import pi, cos, sin
import trimesh

D=np.array([.72,.282,.729])
C=np.array([.992,.255,.924])
U=np.array([1.291,.206,.910])
H=np.array([.785,.652,1.015])
J=np.array([.8299,.47358,1.1395])
xy=np.array([[.456,.190],[.609,.397],[.776,.15],[.521,.311],[.548,.106],[.704,.462],[.398,.399],[.824,.362]])
# Dimensions shared by mesh generation, collision and hydraulics
RECESS=.00275
SEAT=D-[0,0,RECESS]
ROLL=.00310
LIP_R=.0514
THROAT=.045
SCREEN=.0308
PITCH=.033/11.5
WIRE=.00054
HEEL=.088
DECK_STEP=HEEL/17.5
MAT_Z=-.02368
def contour(a):
    return .03158+.00038*cos(7*a)+.00024*sin(13*a)+.00042*sin(4*a+.74)+.00023*cos(29*a)
places=np.array([[-.047,-.042],[.026,.052],[-.068,.006],[.056,.002],[-.003,-.061],[-.017,.059],[.051,-.051],[-.011,.002]])
scales=[(.96,1.04,1.11),(1.04,.94,1.01),(.93,.95,.84),(1.08,1.02,.96),(.90,1.03,.99),(1,.98,1.08),(.96,.95,1.17),(1.06,1,.85)]
names=['M%d'%i for i in range(8)]
tissue=['Skin','Marrow','Veil','Stem','Joint','Base','Film']
# Linear albedo, roughness, metal fraction, opacity
mats=dict(Skin=(.84,.708,.515,.34,0,1),Marrow=(.78,.714,.583,.68,0,1),Veil=(.62,.472,.327,.57,0,1),
 Gills=(.352,.201,.128,.53,0,1),Stem=(.82,.731,.572,.48,0,1),Joint=(.69,.572,.408,.45,0,1),
 Base=(.61,.437,.263,.65,0,1),Film=(.71,.88,.96,.07,0,.36),Steel=(.565,.599,.625,.25,.94,1),
 Chrome=(.68,.70,.724,.145,1,1),Rubber=(.021,.036,.039,.71,0,1),Glaze=(.78,.8,.764,.23,0,1),
 Celadon=(.074,.24,.223,.22,0,1),Inside=(.54,.714,.597,.27,0,1),Leaf=(.065,.125,.014,.34,0,1),
 Vein=(.253,.287,.061,.37,0,1),Water=(.803,.91,.948,.054,0,.135),Jet=(.85,.938,.971,.066,0,.33),
 Copper=(.54,.238,.09,.28,.8,1),Ink=(.015,.03,.042,.8,0,1),Red=(.55,.015,.012,.3,0,1),
 Blue=(.022,.118,.4,.34,0,1))
@dataclass
class Part:
    body:str
    label:str
    mat:str
    p:np.ndarray
    f:np.ndarray
    n:np.ndarray
    tint:np.ndarray

def part(body,label,mat,p,f,tint=1,flat=False):
    p=np.array(p,float).reshape(-1,3)
    f=np.array(f,int).reshape(-1,3)
    mesh=trimesh.Trimesh(p,f,process=False)
    n=mesh.vertex_normals
    return Part(body,label,mat,p,f,n,np.broadcast_to(np.array(tint,float).reshape(-1,1), (len(p),1)).copy())
def grid(m,n,close=True):
    i=np.arange((m-1)*n)
    if not close:i=i[(i+1)%n!=0]
    j=i//n*n+(i+1)%n
    return np.stack([i,j,j+n,i,j+n,i+n],axis=1).reshape(-1,3)
def turn(prof,n=64,org=(0,0,0),angle=0):
    r,z=np.array(prof).T[:,:,None]
    a=np.arange(n)*2*pi/n+angle
    p=np.stack(np.broadcast_arrays(r*cos(a),r*sin(a),z),axis=-1)
    return p+org,grid(len(r),n)
def tube(points,r,n=10):
    pts=np.array(points)
    tangent=np.gradient(pts,axis=0)
    norm=lambda a:a/np.linalg.norm(a,axis=-1,keepdims=True)
    t=norm(tangent)
    a=np.eye(3)[np.argmin(abs(t[0]))]
    dirs=[]
    for v in t:
        a=norm(a-v*np.dot(a,v))
        dirs.append([a,np.cross(v,a)])
    ang=np.arange(n)*2*pi/n
    p=pts[:,None,:]+np.broadcast_to(r,(len(pts),))[:,None,None]*(np.array([cos(ang),sin(ang)]).T@np.array(dirs))
    return p,grid(len(pts),n)
def torus(R,r,z=0,n=64,org=(0,0,0)):
    a=np.arange(12)*pi/6
    p,_=turn(np.c_[R+r*cos(a),z+r*sin(a)],n,org)
    return p,grid(13,n)%(12*n)
def join(items):
    p=[]; f=[]; k=0
    for x,y in items:
        x=x.reshape(-1,3)
        p.append(x); f.append(y+k); k+=len(x)
    return np.vstack(p),np.vstack(f)
def rotate(p,axis,deg):
    return p@Rotation.from_euler(axis,deg,degrees=True).as_matrix().T

def shape(i):
    # Separate stem length, crown aspect and skew. Common interfaces meet at the collar.
    a,b,l=scales[i]
    return np.array([a,b,(a*b)**.5*(1+.067*sin(4*i))]),l
def mushroom(i):
    rng=np.random.default_rng(1701+i)
    body=names[i]
    s,l=shape(i)
    phase=rng.uniform(0,6.28,5)
    neck=[.91,1.13,.96,.85,1.10,1.07,.88,1.02][i]
    lean=np.array([3.4*sin(1+i),2.7*cos(4*i)])
    tilt=.13*cos(i*2+.2)
    def floor(r):
        return 11.75-.165*(r-9.3)+.3*np.cos((r-10)*.79)
    def warp(p,stem=False):
        x,y,z=p.T
        a=np.arctan2(y,x)
        r=np.hypot(x,y)
        k=1+.025*cos(3*a+phase[0])+.011*sin(5*a+phase[2])+.006*cos(9*a+phase[4])
        w=.31*sin(3*a+phase[1])+.13*sin(7*a+phase[2])+.07*sin(12*a+phase[3])
        h=np.clip((13-z)/13,0,1)
        # Compact field around stipe with offset collar and oblique, sawn end.
        taper=np.clip((17.5-r)/7,0,1)*np.clip((15-z)/3,0,1)
        k*=1+(neck-1)*taper
        if stem:
            k+=np.clip((11.62-z)*.8,0,1)*(.018*sin(18*a+.1*z+phase[2])+.014*cos(23*a))
        offset=taper*(.37+.78*h*h)
        cut=np.clip(1-z/5,0,1)*(tilt*x+.095*y*sin(3*i)+.19*sin(1.63*x+.46*y))
        return np.c_[x*k+offset*lean[0],y*k+offset*lean[1],
                    z+w*r/22+cut-np.maximum(10-z,0)*(l-1)]*s*.001
    def profile(label,mat,line,n=64,stem=False,grain=.02):
        p,f=turn(line,n)
        p=warp(p.reshape(-1,3),stem)
        tone=rng.normal(1,grain,len(p))
        a=np.arctan2(p[:,1],p[:,0])
        if stem:
            tone+=.05*sin(29*a+p[:,2]*120)+.03*sin(15*a+phase[2])
        if label=='Skin':
            tone+=.042*sin(p[:,0]*256+phase[0])*cos(p[:,1]*390)+.036*cos(5*a+phase[1])
            for j in range(24):
                b=p[rng.integers(len(p))]
                tone-=rng.uniform(.04,.32)*np.exp(-((p-b)**2).sum(axis=1)/rng.uniform(.2e-6,6e-6))
            tone*=.92+.065*cos(2*i)
        return part(body,label,mat,p,f,tone)
    def spline(pr,n):
        a=np.array(pr)
        return PchipInterpolator(np.arange(len(a)),a)(np.linspace(0,len(a)-1,n))
    top=[[18.7,10.5],[20.4,10.9],[21.4,12.6],[21.8,15.8],[21.3,20],[19.7,24],[16.3,28.7],[12.1,32],[6,34.2],[.001,34.85]]
    cap=profile('Skin','Skin',spline(top,26),80,grain=.041)
    yield cap
    flesh=[[.001,13],[8,13],[17.9,11.1],[19.9,11.55],[21,14.5],[20.8,19.8],[18.9,24],[15.6,28.3],[11.5,31.6],[5.8,33.65],[.001,34.3]]
    yield profile('Marrow','Marrow',spline(flesh,19),48,grain=.08)
    backing=profile('Veil','Veil',[[9.3,11.62]]+[[r,floor(r)] for r in np.linspace(10,18,11)]+[[18.7,10.5]],80,grain=.05)
    radius=np.linalg.norm(backing.p[:,:2],axis=1)
    backing.tint[:,0]*=1-.57*np.exp(-((radius-.0148)/.0035)**4)
    yield backing
    # Folds on underside and ragged partial veil.
    folds=[]
    for j in range(93+i*4):
        a=(j+rng.uniform(-.16,.16))*2*pi/(93+4*i)
        r=np.linspace(rng.uniform(10.25,14.4)+.57*sin(a*4+i),rng.uniform(16.6,17.95),8)
        q=a+np.array([[-.021],[0],[.021]])+.016*sin(r*.89+3*a+i)+.003*rng.normal(size=8)
        z=floor(r)+.058-np.array([[0],[rng.uniform(.72,1.62)],[0]])*sin(np.linspace(.04,3.08,8))
        p=warp(np.stack([r*cos(q),r*sin(q),z],-1).reshape(-1,3))
        folds.append((p,grid(3,8,False)[:,::-1]))
    layer=part(body,'Lamellae','Gills',*join(folds))
    layer.tint[:,0]*=np.tile(np.repeat([.56,1.43,.59],8),len(folds))
    yield layer
    # Joined collar and torn scalloped film. Extend irregular tongues over recessed gills.
    angle=np.arange(80)*pi/40
    reach=np.clip(.42+.31*cos(angle*3+phase[3])+.27*cos(angle*2+phase[1])+.13*sin(8*angle)+.08*rng.standard_normal(80),0,1)
    reach*=([.58,1,.34,.9,.7,1,.55,.28][i])
    u=np.array([0,.16,.53,.89,1])[:,None]
    r=9.3+u*(1.18+8.32*reach)
    z=11.62-2.34*np.sqrt(u)-u*(1.15*reach+.31*sin(14*angle)+.45*rng.random(80))
    cuff=warp(np.stack([r*cos(angle),r*sin(angle),z],-1).reshape(-1,3))
    yield part(body,'Cuff','Veil',cuff,grid(5,80),rng.normal(1,.081,len(cuff)))
    yield profile('Joint','Joint',[[8.45,9.7],[9.12,10.72],[9.3,11.62],[8,13],[.001,13]],80,True)
    yield profile('Stem','Stem',spline([[8.45,.7],[8.72+.38*sin(i),1.9],[8.2+.53*cos(2*i),4.6],[8.16+.37*sin(1+i),7.2],[8.45,9.7]],10),80,True,.056)
    yield profile('Base','Base',[[.001,.22],[3,.25],[5.7,.08],[7.55,0],[8.45,.7]],80,True,.104)
    # Raised refracting beads anchored to actual skin vertices.
    droplets=[]
    for k in rng.choice(np.arange(90,len(cap.p)-80),34,replace=False):
        r=rng.uniform(.00016,.00072)
        a=np.linspace(-.95,1.55,6)
        p,f=turn(np.c_[r*cos(a),r*sin(a)*.56],8)
        v=cap.n[k]; axis=np.cross([0,0,1],v)
        rot=Rotation.from_rotvec(axis*np.arccos(np.clip(v[2],-1,1))/(np.linalg.norm(axis)+1e-9))
        droplets.append((rot.apply(p.reshape(-1,3))+cap.p[k],f))
    yield part(body,'Film','Film',*join(droplets))
    # Enclosed air cells with inward-facing cavity walls. They do not open the skin.
    cavities=[]
    cells=[]
    for k in range(160):
        center=rng.uniform([-15,-15,14],[15,15,30])
        if (center[0]**2+center[1]**2)/17**2+((center[2]-19)/12)**2>.87:continue
        if any(np.linalg.norm(center-x)<1.63 for x in cells):continue
        cells.append(center)
        rr=rng.uniform(.25,.72)
        a=np.linspace(-1.57,1.57,5)
        q,f=turn(np.c_[rr*cos(a),rr*sin(a)*.74],7,center)
        cavities.append((warp(q.reshape(-1,3)),f[:,::-1]))
    yield part(body,'Pores','Marrow',*join(cavities))
    strands=[]
    for j in range(25):
        a=j*2.4;r=np.sqrt(j+1)*1.21
        z=np.linspace(1,12,6)
        curve=np.c_[r*cos(a+.014*z),r*sin(a+.014*z),z]
        strands.append(tube(warp(curve,True),rng.uniform(.00024,.00051),6))
    yield part(body,'Bundles','Stem',*join(strands))
    # Surface pores on the basal face.
    fibres=[]
    for k in range(32):
        a=rng.uniform(0,6.28); r=rng.uniform(1,7)
        fibres.append(tube(warp(np.array([[r*cos(a),r*sin(a),z] for z in [-.035,.33]]),True),rng.uniform(.00009,.0003),5))
    yield part(body,'Pith','Joint',*join(fibres))
def deck(R,r,z,segments=12,n=24,offset=(0,0,0)):
    # Orthogonal open weave with physically separated strands.
    rods=[]
    for i in range(-segments,segments+1):
        x=i*R/(segments+.5); y=(R*R-x*x)**.5
        rods.extend([tube([(x,-y,z),(x,y,z)],r,n),tube([(-y,x,z+2*r),(y,x,z+2*r)],r,n)])
    p,f=join(rods)
    return p+offset,f

def hardware():
    def m(b,l,mat,pair):
        return part(b,l,mat,*pair)
    def spin(b,l,mat,prof,n=80):
        return m(b,l,mat,turn(np.array(prof)*.001,n))
    arc=np.linspace(-pi/2,pi/2,15)
    roll=list(zip(1000*LIP_R+500*ROLL*cos(arc),500*ROLL*(1+sin(arc))))
    # Form lip and heel returns as closed indexed sections to avoid double surfaces.
    def section(body,label,mat,line,n=128):
        p,_=turn(np.array(line)*.001,n)
        return m(body,label,mat,(p,grid(len(line)+1,n)%(len(line)*n)))
    yield section('Basket','DrawnSkirt','Steel',[(33,-28),(35,-28),(38,-26),(40,-21),(42,-4),(43,0)]+roll+[(50.5,2.9),(49,2),(42,2),(40,0),(38,-20),(36,-24),(34,-25.8),(33,-25.8)])
    yield m('Basket','Screen','Steel',deck(.033,WIRE,-.0274,11,12))
    yield section('Basket','Bead','Chrome',[(30.8,-27.9),(33,-27.9),(34,-25.8),(35,-25),(34,-24.6),(33,-25.65),(32.7,-25.78),(30.8,-25.78)])
    yield section('Basin','Socket','Steel',[(44,-100),(45,-26),(45,-3.35),(46,-1000*RECESS),(53.25,-1000*RECESS),(54,-2.6),(56,-1.7),(58,-1.2),(58,-7),(47,-7),(46,-100)])
    yield m('Basin','Seal','Rubber',torus(.0447,.00042,-.0046))
    yield spin('Basin','Trap','Ink',[(.01,-122),(44,-122),(44,-100)])
    # Basin floor joins inner wall with a rolled radius, and annular throat.
    ns=192
    a=np.arange(ns)*2*pi/ns
    a=np.sort(np.r_[a,np.mod(np.arctan2([.267,.267,-.2775,-.2775],[.4105,-.4105,.4105,-.4105]),2*pi)])
    def corners(x,front,back):
        t=np.minimum(x/(abs(cos(a))+1e-15),np.where(sin(a)>0,back,front)/(abs(sin(a))+1e-15))
        return t*cos(a),t*sin(a)
    bends=[(.058,-.0012),(.062,-.0007),(.081,0),(-.012,0),(-.006,.0015),(-.0015,.006),(0,.012),(0,.177),(.001,.18),(.004,.181),(.014,.181),(.016,.18),(.016,.172),(.016,-.010),(.012,-.015),(-.01,-.019),(.058,-.019),(.058,-.0012)]
    p=[]
    for d,z in bends:
        x,y=(d*cos(a),d*sin(a)) if d>.05 else corners(.4105+d,.2775+d,.267+d)
        p.append(np.c_[x,y,np.full_like(x,z)])
    yield m('Basin','Enamel','Glaze',(np.array(p),grid(len(p),len(a))[:,::-1]))
    # Brushed wire basket on a rolled foot and a flared perforated wall.
    yield m('Colander','Foot','Steel',torus(.089,.003,.003,128))
    yield m('Colander','Weave','Steel',deck(HEEL,.00084,.00685,17,12))
    yield section('Colander','Heel','Steel',[(87.72,6),(89,5.45),(94,5.45),(97.5,6.5),(98.2,8.7),(97.6,10.1),(96,10.65),(92,9.6),(88.3,9.37),(87.72,9.37)])
    yield section('Colander','Roll','Chrome',[(109,53),(111,53),(114.4,59.9)]+list(zip(115+3*cos(arc),63+3*sin(arc)))+[(113.5,65.65),(112.25,64.6),(111.9,63.1),(111.93,60)])
    bars=[]
    for a in np.arange(108)*pi/54:
        bars.append(tube([(r*cos(a),r*sin(a),z) for r,z in [(.097,.008),(.101,.019),(.112,.055)]],.00093,7))
    yield m('Colander','Ribs','Steel',join(bars))
    yield m('Colander','Lacing','Steel',join([torus(.0967+.00142*j,.00077,.012+.00465*j,112) for j in range(10)]))
    for i,k in enumerate([-1,1]):
        a=np.linspace(0,pi,40)
        yield m('Colander','Loop%d'%i,'Chrome',tube(np.c_[.041*cos(a),k*(.107+.036*sin(a)),.059+.008*sin(a)],.0033))
        x=C[0]+.055*k
        yield m('Rails','Rail%d'%i,'Steel',tube([(x,-.006,.917),(x,.558,.917)],.007,20))
        for j,y in enumerate([-.006,.558]):
            yield m('Rails','Grip%d%d'%(i,j),'Rubber',tube([(x,y-.007,.917),(x,y+.007,.917)],.0071,20))
    yield spin('Cup','Stoneware','Celadon',[(.01,3),(52,3),(53,0),(59,0),(61,2),(63,5),(76,51),(80,62),(80,65),(79,66),(77,65),(74,61),(60,7),(.01,7)],112)
    yield spin('Cup','Slip','Inside',[(.01,7.1),(53,7.1),(58,8),(60,10),(73,60),(76.8,65),(79,66.1),(78,67),(76,67),(73,64),(69,53),(56,11),(52,9),(.01,9)],112)
    yield m('Cup','Trim','Copper',torus(.0798,.0012,.063,96))
    yield m('Cup','Throwing','Celadon',join([torus(.065+.001411*j,.00068,.012+.005*j,96)for j in range(8)]))
    # Cohesive soaked leaf mat, wrinkled, lobed edges and primary/secondary veins.
    # Matted lower fibres rest across the mesh. Free margins curl beyond the seal.
    def leaf(x,y):
        a=np.arctan2(y,x);r=np.hypot(x,y)
        curl=np.clip((r-.0295)/.003,0,1)**2
        return (.00045*sin(x*443+y*180)+.00057*cos(y*470-x*87)+.00026*cos(x*816-y*553)
                +.00198+.0019*curl*(1+.5*cos(a*5))+.0006*cos(x*153-y*115))
    a=np.arange(144)*pi/72
    rad=np.linspace(.000001,1,40)[:,None]
    rad=rad*contour(a)
    x,y=rad*cos(a),rad*sin(a)
    z=leaf(x,y)
    bottom=-.00198+.00007*(1+sin(x*380-y*293))+.00019*(1+cos(y*382))+.00094*np.clip((rad-.0305)/.0016,0,1)
    p=np.concatenate([np.stack([x,y,bottom],-1)[::-1],np.stack([x,y,z],-1)])
    tone=.91+.27*sin(p[:,:,0]*318)*cos(p[:,:,1]*226)+.22*sin(115*p[:,:,1]+65*p[:,:,0])
    yield part('Plug','Leaves','Leaf',p,grid(len(p),144),tone)
    veins=[]
    rng=np.random.default_rng(815)
    def mid(y):return .0015*sin(95*y)+.002*cos(132*y)
    for k in range(-7,8):
        u=np.linspace(0,1,68)
        if k:
            y0=(abs(k)-4.7)*.006+rng.uniform(-.0017,.0017)
            x=mid(y0)+np.sign(k)*u*rng.uniform(.018,.029)
            y=y0+u*rng.uniform(.005,.014)+.0013*sin(u*5)
        else:
            y=.060*(u-.5); x=mid(y)
        ok=np.hypot(x,y)<.0299
        x,y=x[ok],y[ok]
        veins.append(tube(np.c_[x,y,leaf(x,y)+.000015],(.00039 if k else .00072)*(1-.81*u[ok]),7))
    yield m('Plug','Ribs','Vein',join(veins))
    yield spin('Faucet','Base','Chrome',[(32,0),(32,4),(30,6),(24,7),(22,10),(21,16),(21,286),(22,289),(22,295),(14,297)])
    a=np.linspace(0,pi,56)
    yield m('Faucet','Spout','Chrome',tube(np.c_[.04945*(1-cos(a)),-.08921*(1-cos(a)),.295+.11*sin(a)],.014,32))
    yield m('Faucet','Head','Steel',turn(.001*np.array([(.1,0),(21,0),(23,2),(23,6),(22,8),(22,62),(21,67),(15,69)]),64,[.0989,-.17842,.2295]))
    for j,z in enumerate([.233,.237,.28,.292]):
        yield m('Faucet','Trim%d'%j,'Chrome',torus(.0224,.001,z,64,[.0989,-.17842,0]))
    yield m('Faucet','Pivot','Chrome',tube([(.016,0,.105),(.055,0,.105)],.018,32))
    yield m('Tap','Paddle','Steel',turn(.001*np.array([(10,0),(10,72),(9,85),(7,88),(.1,88)]),32))
    p,f=turn([(.019,-.003),(.019,.016),(.018,.019),(.000001,.019)],48)
    yield m('Tap','Hub','Chrome',(rotate(p,'y',90),f))
    for j,x in enumerate([-.006,.006]):
        yield m('Tap','Mix%d'%j,['Blue','Red'][j],tube([(.018,x,0),(.020,x,0)],.0025,10))
    yield m('Tap','Index','Copper',torus(.009,.00087,.083))
    # Precision knurl, aerator lip and strainer in the tap.
    a=np.arange(224)*pi/112
    radius=.02293+.00022*cos(a*112)
    z=np.array([.231,.234,.2365])[:,None]
    org=[.0989,-.17842,0]
    p=np.stack(np.broadcast_arrays(radius*cos(a),radius*sin(a),z),-1)+org
    yield m('Faucet','Knurl','Steel',(p,grid(3,len(a))))
    yield m('Faucet','Nozzle','Chrome',torus(.008,.0015,.2287,64,org))
    # Volume surface, dynamically displaced in sensor. Normal coordinates u,v hold physical span.
    # Polar rings at the real rolled lip, inner wall, throat and impact fan.
    # Continuous out to the rectangular basin. The very small axial vent opens
    # to a free bore when the moving basket leaves the socket.
    arc=np.arctan2(.19158,.1099)
    a=np.sort(np.r_[a,np.linspace(arc-.161,arc+.161,25)])
    x,y=corners(.4105,.2775,.267)
    rim=np.hypot(x,y)
    radii=np.r_[.000001,.004,.009,.015,.021,.025,.028,.030,.031,.032,.033,.034,
        .035,.036,.037,.038,.039,.040,.041,.042,.043,.044,.045,.046,.047,.049,
        .050,.0514,.052,.053,.055,.058,.062,.066,.073,.081,
        np.arange(.09,.19,.009),np.arange(.19,.25,.00275)]
    r=np.vstack([np.broadcast_to(radii[:,None],(len(radii),len(a))),
                 .251+np.linspace(0,1,23)[:,None]*(rim-.256),rim-.002,rim-.0005,rim])
    p=np.stack([r*cos(a),r*sin(a),r*0],-1)
    yield m('Water','Pool','Water',(p,grid(len(p),len(a))[:,::-1]))
    # Cached topology for parcels pinching off the aerator, and colander weeps.
    a=np.linspace(-1.569,1.569,7)
    for name,body,count in [('Spray','Jet',32),('Return','Water',16)]:
        p,f=join([turn(np.c_[.00042*cos(a),.00062*sin(a)],8) for j in range(count)])
        piece=m(body,name,body,(p,f))
        piece.tint[:]=np.repeat(1+np.arange(count)*.0001,56)[:,None]
        yield piece
    yield m('Jet','Stream' ,'Jet',turn(np.c_[np.full(144,.004),np.linspace(-1,0,144)],28))
