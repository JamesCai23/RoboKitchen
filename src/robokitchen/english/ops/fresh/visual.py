"""Session-only food surfaces and utensils. All lengths in metres, colours linear."""
import math
import numpy as np

IVORY = (.84,.824,.751)
SILVER = (.36,.404,.45)
INK = (.022,.038,.05)
TEAL = (.018,.222,.174)
TICKETS = ((.018,.24,.285),(.76,.235,.036),(.28,.104,.308))


def body(stage, name, p, kg=None):
    from ..services import bodies
    prim=bodies.body(stage,name,p,kg)
    if kg is not None:
        bodies.report(prim)
    return prim


def rect(stage, prim, name, p, dims, rgb, contact=True, yaw=0):
    from ..services import bodies
    return bodies.shape(stage,prim,name,p,dims,rgb,angle=yaw,contact=contact)


class Surface:
    """Batch many coloured ellipsoids into one mesh per body."""
    def __init__(self):
        self.pts=[]
        self.faces=[]
        self.colours=[]

    def lump(self, center, radii, colour, n=10, m=6, yaw=0., exponent=1., jitter=0., seed=0):
        i=len(self.pts)
        c,s=math.cos(yaw),math.sin(yaw)
        def signed(x):
            return math.copysign(abs(x)**exponent,x)
        for j in range(m+1):
            v=math.pi*(j/m-.5)
            h=math.cos(v)
            for k in range(n):
                u=math.tau*k/n
                d=1.+jitter*math.sin(7*u+seed)*math.cos(5*v+seed)*h
                x,y=signed(h*math.cos(u))*radii[0]*d,signed(h*math.sin(u))*radii[1]*d
                z=signed(math.sin(v))*radii[2]
                self.pts.append((center[0]+x*c-y*s,center[1]+x*s+y*c,center[2]+z))
                self.colours.append(tuple(colour))
                if j<m:
                    a=i+j*n+k
                    b=i+j*n+(k+1)%n
                    self.faces.append((a,b,b+n,a+n))

    def emit(self,stage,prim,name='Produce'):
        from pxr import UsdGeom as G, Vt
        dest=G.Mesh.Define(stage,prim.GetPath().AppendChild(name))
        pts=Vt.Vec3fArray.FromNumpy(np.asarray(self.pts,dtype='f'))
        dest.CreatePointsAttr(pts)
        dest.CreateExtentAttr().Set(G.Mesh.ComputeExtent(pts))
        dest.CreateFaceVertexCountsAttr([len(x) for x in self.faces])
        dest.CreateFaceVertexIndicesAttr([i for f in self.faces for i in f])
        dest.CreateSubdivisionSchemeAttr('none')
        dest.CreateDisplayColorPrimvar(G.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(np.asarray(self.colours,dtype='f')))
        return dest


def rice(stage, prim, seed):
    rng=np.random.default_rng(seed)
    net=Surface()
    net.lump((0.,0.,0.),(.0184,.0184,.0156),(.805,.736,.553),16,10,exponent=.51,jitter=.034,seed=seed)
    for j in range(9):
        for k in range(8):
            x,y=(j-4)*.0039,(k-3.5)*.0044
            f=max(.05,1-(x/.0185)**4-(y/.0185)**4)
            if f<.1: continue
            z=.0156*f**.25
            a=rng.uniform(-.55,.55)+j*.55
            tone=rng.uniform(.8,1.0)
            net.lump((x+rng.uniform(-.0006,.0006),y,z),(.00277,.00124,.00112),
                     (tone,tone*.949,tone*.796),n=7,m=4,yaw=a)
    net.emit(stage,prim)


def broccoli(stage,prim,seed,scale=1.):
    rng=np.random.default_rng(seed)
    net=Surface()
    net.lump((0.,0.,-.006),(.0077,.0073,.01125),(.295,.454,.116),12,8,exponent=.6)
    for i in range(9):
        t=i*math.pi/4+seed
        radius=.0102 if i<8 else 0.
        x,y=radius*math.cos(t),radius*math.sin(t)
        z=rng.uniform(.0042,.0075) if i<8 else .0098
        net.lump((x*.53,y*.53,-.0007),(.0064,.0056,.0072),(.169,.323,.062),yaw=t)
        net.lump((x,y,z),(.0071,.0069,.0075),(.043,.178,.02),yaw=t,jitter=.085,seed=seed)
        for j in range(10):
            a=math.tau*j/10
            f=rng.uniform(.7,1.45)
            net.lump((x+.0047*math.cos(a),y+.0047*math.sin(a),z+rng.uniform(.003,.006)),
                     (.0025,.0021,.0026),(.047*f,.183*f,.019*f),7,4,yaw=a)
    net.pts=(np.asarray(net.pts)*scale).tolist()
    net.emit(stage,prim)


def box(stage,prim,outer,height,colour,wall=.004,split=False,perforated=False):
    x,y=outer
    if perforated:
        pitch=x/21
        for i in range(21):
            rect(stage,prim,'grate'+str(i),((i-10)*pitch,0,wall*.7),(pitch-.0024,y,wall*.6),colour)
        # A single welded central support avoids duplicate kinematic contact
        # manifolds between the two separate rails and the load cell.
        rect(stage,prim,'foot',(0,0,wall*.2),(x,.38*y,wall*.4),SILVER)
    else:
        rect(stage,prim,'base',(0,0,wall/2),(x,y,wall),colour)
    for i,sign in enumerate((-1,1)):
        rect(stage,prim,'rail'+str(i),(0,sign*(y-wall)/2,(height+wall)/2),
             (x,wall,height-wall),colour)
        rect(stage,prim,'end'+str(i),(sign*(x-wall)/2,0,(height+wall)/2),
             (wall,y-2*wall,height-wall),colour)
        for j in range(2):
            rect(stage,prim,'trim%d%d'%(i,j),(0,sign*(y+.00025)/2,height-.004-j*.003),
                 (x-.003,.00025,.001),IVORY,False)
    if split:
        rect(stage,prim,'divider',(0,0,height*.5),(wall,y-2*wall,height-wall*2),colour)


def lid(stage,prim,outer,colour):
    """Shell with a square skirt locating on the outside of the box rim."""
    x,y=outer
    rect(stage,prim,'shell',(0,0,.003),(x+.013,y+.013,.006),colour)
    for i,s in enumerate((-1,1)):
        rect(stage,prim,'catchA'+str(i),(0,s*(y/2+.005),-.004),(x+.013,.003,.008),colour)
        rect(stage,prim,'catchB'+str(i),(s*(x/2+.005),0,-.004),(.003,y,.008),colour)
        rect(stage,prim,'release'+str(i),(s*(x/2+.006),0,.004),(.016,.034,.007),IVORY,False)


MASK=('abcedf','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')
SEGS=((0.,1.,1),( .5,.5,0),(.5,-.5,0),(0.,-1.,1),(-.5,-.5,0),(-.5,.5,0),(0.,0.,1))


def number(stage,root,prefix,pos,digit,w=0.013,colour=IVORY,off=None):
    result={}
    for i,(x,y,hor) in enumerate(SEGS):
        label=chr(i+97)
        bright=label in MASK[digit]
        if off is None and not bright: continue
        q=(pos[0]-w*x,pos[1]-w*y,pos[2])
        dim=(w*.86,w*.157,.00036) if hor else (w*.157,w*.90,.00036)
        seg=rect(stage,root,prefix+label,q,dim,colour,False)
        if not bright:seg.MakeInvisible()
        # Hydra can cache displayColor across subframes. Switch actual glyph
        # segments on the device; both camera and instance pass see the change.
        result[label]=seg
    return result


class Readout:
    def __init__(self,stage,root,offset,scale=.011):
        self.dark=(.03,.057,.063)
        self.bright=(.376,1.,.719)
        x,y,z=offset
        rect(stage,root,'lcd',(x,y,z),(.082,.036,.003),INK,False)
        self.digits=[number(stage,root,'led%d'%i,(x+scale*(1-i)*1.54,y,z+.0017),0,scale,
                            self.bright,self.dark) for i in range(3)]
        self.value=0

    def set(self,value):
        value=max(0,min(999,round(value)))
        if value==self.value: return
        for segments,d in zip(self.digits,f'{value:03d}'):
            for name,part in segments.items():
                if name in MASK[int(d)]:part.MakeVisible()
                else:part.MakeInvisible()
        self.value=value


def scale(stage,root,outer,solid_panel=True):
    x,y=outer
    rect(stage,root,'pad',(0,0,.009),(x,y,.018),SILVER)
    rect(stage,root,'panel',(0,y/2+.023,.007),(.13,.046,.014),INK,solid_panel)
    return Readout(stage,root,(0,y/2+.023,.015))
