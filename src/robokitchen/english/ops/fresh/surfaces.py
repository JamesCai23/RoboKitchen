"""Session mesh finishes. Every surface remains on its own measured body."""
import math
import numpy as np
from . import visual as v

STYLE={
    '02E':dict(wood=(.106,.166,.175),board=(.468,.559,.526),rim=.041,
               crock=((.274,.307,.321),(.311,.359,.396)),theme='alloy',waste=(.203,.168,.115)),
    '03E':dict(wood=(.214,.104,.047),board=(.396,.211,.107),rim=.028,
               crock=((.632,.716,.499),(.637,.737,.577)),theme='glaze',waste=(.305,.115,.041)),
    '04E':dict(wood=(.303,.365,.415),board=(.831,.777,.625),rim=.023,
               crock=((.702,.744,.788),(.779,.767,.660)),theme='glaze',waste=(.035,.109,.159)),
}


def sweep(stage,node,name,x,y,profile,colour,finish='glaze'):
    from ..finishes import profile as plan,skin
    loops=[]
    for inset,z in profile:
        edge=plan(x*.5-inset,y*.5-inset,max(.002,.017-inset),12)
        loops.append(np.column_stack([edge,np.full(len(edge),z)]))
    return skin(stage,node,name,loops,colour,finish,False)


def receiver(stage,node,outer,height,shade,theme,perforated=False):
    from pxr import UsdGeom as G
    from ..finishes import bevel
    x,y=outer
    for o in node.GetChildren():
        n=o.GetName()
        if n.startswith(('rail','end','trim','base')):
            G.Imageable(o).MakeInvisible()
        if n=='divider':
            G.Imageable(o).MakeInvisible()
            bevel(stage,node,'CeramicFin',(0.,0.,height/2),(.004,y-.008,height-.004),
                  .0019,.0007,shade,'glaze')
    if not perforated:
        bevel(stage,node,'Foot',(0.,0.,.002),(x-.002,y-.002,.004),.016,.001,shade,theme)
    rim=[(.004,.0005),(.001,.0018),(0.,.005),(0.,height-.004),(-.001,height-.002),(-.001,height),
         (.0007,height+.001),(.0024,height+.001),(.004,height),(.0045,height-.003),(.0045,.006),(.006,.0035)]
    sweep(stage,node,'RolledRim',x,y,rim,shade,theme)
    if theme=='glaze':
        sweep(stage,node,'Inlay',x,y,[(-.00015,height-.0075),(-.00015,height-.0062)],
              (.041,.107,.094),'rubber')
    elif theme=='alloy':
        for i,s in enumerate((-1,1)):
            from .peninsula import brick
            brick(stage,node,'Ear'+str(i),(s*(x*.5+.004),0.,height-.009),(.019,.073,.004),
                  .007,(.307,.344,.359),'alloy')


def interior(stage,key,base):
    """Calibrated session-only key and bounce for preparation detail cameras."""
    from pxr import UsdLux,UsdGeom as G,Gf
    if key not in STYLE:return
    gain={'02E':1.,'03E':.245,'04E':.38}[key]
    for i,(offset,size,colour,level) in enumerate([
            ((-.254,.347,.62),(.644,.43),(1.,.935,.811),2820),
            ((.364,-.226,.41),(.51,.11),(.79,.904,1.),2190)]):
        node=UsdLux.RectLight.Define(stage,'/World/PrepLight'+str(i))
        node.CreateWidthAttr(size[0])
        node.CreateHeightAttr(size[1])
        api=UsdLux.LightAPI(node.GetPrim())
        api.CreateIntensityAttr(level*gain)
        api.CreateColorAttr(Gf.Vec3f(*colour))
        api.CreateDiffuseAttr(.465)
        api.CreateSpecularAttr(.9)
        eye=Gf.Vec3d(*(base+offset).tolist())
        aim=Gf.Vec3d(*(base+[0,0,.034]).tolist())
        G.Xformable(node.GetPrim()).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye,aim,Gf.Vec3d(0,0,1)).GetInverse())


def board(stage,node,wood,key):
    from ..finishes import bevel
    from pxr import UsdGeom as G
    for obj in node.GetChildren():
        G.Imageable(obj).MakeInvisible()
    deck=node.GetName()=='PrepStation'
    x,y,h=(1.25,.8,.044) if deck else (.518,.343,.016)
    z=-.022 if deck else .008
    if deck:
        # Hide the slab only. Its supporting posts and shelf remain exposed.
        for obj in node.GetChildren():
            if obj.GetName().startswith(('shelf','leg','foot')):G.Imageable(obj).MakeVisible()
    bevel(stage,node,'Counter' if deck else 'ChoppingSurface',(0,0,z),(x,y,h),.018,.0014,wood,
          'rubber' if key!='03E' else None)
    top=.0001 if deck else .0161
    if not deck:
        for sign in (-1,1):
            bevel(stage,node,'Grip'+str(sign+1),(sign*(x*.5-.007),0.,.0082),(.014,y-.027,.0164),
                  .006,.0005,(.013,.102,.114) if key!='03E' else (.106,.043,.017),'rubber')
    if key=='03E':
        # Nonrepeating narrow grain strips, longitudinally warped.
        m=v.Surface()
        count=130 if deck else 93
        for j in range(count):
            for i in range(41):
                px=(i/40-.5)*(x-.039)
                py=(j/(count-1)-.5)*(y-.023)+.0015*math.cos(j*.6+px*10.)
                tone=1.04+.095*math.sin(j*4.13)+.037*math.sin(j*9.415+px*21.)
                m.pts.append([px,py,top])
                m.colours.append(tuple(q*tone for q in wood))
                if i and j:
                    idx=41*j+i
                    m.faces.append((idx-42,idx-41,idx,idx-1))
        m.emit(stage,node,'OakGrain')
    if key=='04E' and deck:
        m=v.Surface()
        rng=np.random.default_rng(405)
        for j in range(600):
            x0,y0=rng.uniform([-.599,-.38],[.599,.38])
            r=rng.uniform(.0005,.0022)
            m.lump((x0,y0,top),(r,1.35*r,.00016),
                   tuple(q*rng.uniform(.65,1.45) for q in wood),5,3)
        m.emit(stage,node,'Mineral')


def grips(stage,obj,u):
    from pxr import UsdGeom as G
    from ..finishes import bevel,lathe
    for ch in list(obj.GetChildren()):
        name=ch.GetName()
        if not name.startswith(('grip','handle','spine','bar','blade','loop','razor','cross')) or not ch.IsA(G.Cube):
            continue
        if name.startswith(('blade','loop','razor')):
            from ..shape import material
            material(stage,G.Cube(ch),'HonedSteel',(.632,.67,.715),.26,.83)
            continue
        G.Imageable(ch).MakeInvisible()
        scale=tuple(ch.GetAttribute('xformOp:scale').Get())
        center=tuple(ch.GetAttribute('xformOp:translate').Get())
        h=name.startswith(('grip','handle'))
        shade=(.038,.119,.122) if u.mode in ('scoop','radial') else (.055,.038,.031)
        bevel(stage,obj,'Rounded_'+name,center,scale,min(.007,min(scale[0:2])*.43),.0016,
              shade if h else (.418,.462,.497),'rubber' if h else 'alloy')
    if u.mode=='radial':
        radius=u.shape[2]
        lathe(stage,obj,'RetainingRing',0.,0.,[
            (radius-.001,.018),(radius+.004,.018),(radius+.0045,.021),
            (radius+.004,.023),(radius-.001,.023),(radius-.001,.018)],(.393,.434,.469),'alloy',caps=False)


def pepper(stage,prim,part):
    """Curved lobes, rounded blossom end, inward cut wall and fluted shoulders."""
    rin,ro,arc=part.shape
    angle=part.angle
    zheight=part.size[2]
    rho=(ro+rin)*.5
    red=part.kind=='red'
    skin=(.693,.012,.003) if red else (.998,.538,.003)
    flesh=(.869,.092,.027) if red else (1.,.786,.135)
    meshes=v.Surface()
    count=25
    layers=29
    contact=[]
    for j,a in enumerate(np.linspace(angle-arc*.5,angle+arc*.5,count)):
        bulge=.5+.5*math.cos((4 if red else 3)*a+.31)
        shoulder=.916+.077*bulge+.013*math.sin(7*a)
        profile=[]
        for i in range(layers):
            u=i/(layers-1)
            # A shallow shoulder joins the independent 53 mm stem plug.
            z=zheight*(-.499+.996*u)+.0011*(1.-bulge)*(1.-u)**4-.0017*(1.-bulge)*u**3
            base=.974+.054*u+.032*math.sin(math.pi*u)
            edge=.067*(1.-u)**9+.136*u**11
            r=ro*(.889+.115*math.tanh((base*shoulder-edge-.897)*8.))
            inner=rin+.00040+.00064*bulge+.00026*math.sin(math.pi*u)
            r=max(inner+.00482+.00056*bulge,r)
            c=.91+.067*math.sin(11*a+u*2)+.034*math.cos(43*a+u*3.)
            profile.append((r,z,tuple(max(.002,q*c) for q in skin)))
        for i in reversed(range(layers)):
            r,z,_=profile[i]
            wall=min(.00643,r-rin-.00040)
            profile.append((r-wall,z*.971,flesh))
        for i,(r,z,c) in enumerate(profile):
            meshes.pts.append((r*math.cos(a)-rho*math.cos(angle),r*math.sin(a)-rho*math.sin(angle),z))
            if j%3==0 and i%(layers) in (0,2,6,14,22,26,28):
                u=angle+(a-angle)*.976
                contact.append((r*math.cos(u)-rho*math.cos(angle),r*math.sin(u)-rho*math.sin(angle),z))
            meshes.colours.append(c)
            if j:
                length=len(profile)
                idx=j*length+i
                nxt=j*length+(i+1)%length
                meshes.faces.append((idx-length,idx,nxt,nxt-length))
    for start in (0,(count-1)*2*layers):
        for i in range(layers-1):
            x=start+i
            y=start+2*layers-1-i
            meshes.faces.append((x,x+1,y-1,y))
    from .solid import hull
    hull(stage,prim,'cutCell',contact)
    mesh=meshes.emit(stage,prim,'Lobe')
    mesh.CreateDoubleSidedAttr(True)


def pith(stage,prim,part):
    h=part.size[2]
    red=part.kind=='red'
    skin=(.624,.014,.004) if red else (.971,.58,.007)
    rng=np.random.default_rng(283 if red else 296)
    m=v.Surface()
    m.lump((0.,0.,-.43*h),(.0257,.0257,.0041),skin,24,9,exponent=.72,jitter=.048)
    m.lump((0.,0.,.31*h),(.012,.012,.0072),(.939,.721,.404),18,8,jitter=.11)
    for j in range(4 if red else 3):
        t=math.tau*(j+.5)/(4 if red else 3)
        m.lump((.023*math.cos(t),.023*math.sin(t),.004),(.0039,.0014,.023),
               (.968,.746,.482),14,10,yaw=t)
        m.lump((.011*math.cos(t),.011*math.sin(t),.414*h),(.0157,.0157,.0058),skin,20,9,yaw=t)
    for i in range(35):
        t=math.tau*i/35
        r=rng.uniform(.009,.0185)
        m.lump((r*math.cos(t),r*math.sin(t),rng.uniform(.009,.021)),(.00155,.00115,.00068),
               (.98,.81,.486),9,5,yaw=t)
    m.lump((0,0,.411*h),(.016,.016,.004),(.077,.171,.015),17,9,jitter=.154)
    for i in range(7):
        a=i*math.tau/7
        m.lump((.012*math.cos(a),.012*math.sin(a),.443*h),(.0072,.0027,.002),
               (.049,.134,.006),12,8,yaw=a)
    # Keep the natural denser stem visible without exceeding the corer face.
    m.lump((0,0,.477*h),(.006,.006,.0031),(.104,.207,.034),16,9,exponent=.48)
    m.emit(stage,prim,'Placenta')


def carrot_end(stage,obj,part):
    """Tapered tail or the crown with residual clipped stalks, on the actual offcut."""
    x,y,z=part.size
    crown=part.shape[0]<0
    sign=-1. if crown else 1.
    r=y*.5
    net=v.Surface()
    n=44
    for j in range(21):
        frac=j/20
        shrink=(1.-.656*frac**2.35) if crown else max(.045,(1.-frac)**.727)
        for i in range(n):
            angle=math.tau*i/n
            f=1.+(.048 if crown else .027)*math.cos(7*angle+.39*j)
            rad=r*shrink*f
            s=.86+.059*math.cos(6.4*j+angle)+.048*math.sin(i*4+j)
            yy=rad*math.cos(angle)+(.0008 if crown else .0028)*frac**2
            zz=rad*math.sin(angle)-r*(1.-shrink)*.743
            net.pts.append(((frac-.5)*x*sign,yy,zz))
            net.colours.append((.846*s,.143*s,.014*s))
            if j:
                p=j*n+i
                q=j*n+(i+1)%n
                net.faces.append((p-n,q-n,q,p))
    net.faces.extend((list(reversed(range(n))),list(range(20*n,21*n))))
    net.lump((-sign*x*.5,0.,0.),(.0003,.93*r,.93*r),(.997,.295,.024),20,9)
    if crown:
        net.lump((-.45*x,0.,-.47*r),(.003,.008,.006),(.23,.169,.019),13,6)
        for i in range(8):
            a=math.tau*i/8.
            yy=.0049*math.cos(a)
            zz=.0044*math.sin(a)-.47*r
            net.lump((-.50*x-.0027,yy,zz),(.0067-.00049*i,.00135,.00121),
                     (.112+.009*i,.225+.011*i,.022),10,6,yaw=-.164*math.sin(a))
    else:
        for i in range(7):
            net.lump(((.2+.05*i)*x,.003,.0008*i-r*.79),(.0047,.0006,.0006),(.694,.136,.022),8,4)
    net.emit(stage,obj,'Taper').CreateDoubleSidedAttr(True)


def carrot_peel(stage,obj,p):
    """A thin, arch-shaped peel shaving over the contact strip, retaining its curvature after removal."""
    x,y,z=p.size
    net=v.Surface()
    count=26
    for i in range(70):
        u=i/69
        for j in range(count):
            s=j/(count-1)*2.-1.
            angle=s*.44
            taper=min(1.,.57+7*min(u,1-u))
            dy=.49*y*s*taper
            dz=.00038+.00071*(1.-s**2)+.00081*math.sin(12*u+s)*s**2
            tone=.86+.069*math.sin(86*u+angle*6.)+.041*math.sin(74*angle+2*u)
            if (i+int(1.36*math.sin(angle*2.67)))%13==0:tone*=.81
            net.pts.append(((u-.5)*x,dy,dz))
            net.colours.append((.921*tone,.168*tone,.013*tone))
            if i and j:
                q=i*count+j
                net.faces.append((q-count-1,q-count,q,q-1))
    net.emit(stage,obj,'CarrotPeel').CreateDoubleSidedAttr(True)


def flatten_shavings(stage,action,row):
    """Deform only the flexible ribbon mesh in response to release and waste support."""
    from pxr import UsdGeom as G,Vt
    if not hasattr(action,'ribbon_points'):action.ribbon_points={}
    for i in range(2):
        n='Ribbon'+str(i)
        if 'Peeler'+str(i) not in action.released:continue
        film=G.Mesh.Get(stage,'/World/'+n+'/CarrotPeel')
        if not film:continue
        if n not in action.ribbon_points:
            action.ribbon_points[n]=np.asarray(film.GetPointsAttr().Get()).copy()
        lo=row['xyz_m']['Trimmings'][2]+.0045
        q=np.array(row['xyz_m'][n])
        R=np.array(row['rot'][n])
        pts=action.ribbon_points[n]
        world=pts@R.T+q
        in_bin=(abs(world[:,1]-row['xyz_m']['Trimmings'][1])<.083)&(abs(world[:,0]-row['xyz_m']['Trimmings'][0])<.257)
        pressed=in_bin&(world[:,2]<lo)
        world[pressed,2]=lo+.00023*np.cos(435.*world[pressed,0])
        local=np.ascontiguousarray((world-q)@R,dtype='f')
        film.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local))


def packed_lunch(stage,cell,supply,parcel,cover,bay,dim,height,i):
    """Rounded scale chassis, coloured locking lip, debossed tab and separate label."""
    from pxr import UsdGeom as G
    from ..finishes import bevel,lathe
    shade=v.TICKETS[i]
    x,y=dim
    # Skirts and click tabs are attached to the same free lid as its four colliders.
    for node in cover.GetChildren():
        if node.GetName().startswith(('catch','release','shell','ticket')):
            G.Imageable(node).MakeInvisible()
    bevel(stage,cover,'Lacquer',(0.,0.,.003),(x+.013,y+.013,.006),.017,.0014,shade,'rubber')
    sweep(stage,cover,'Skirt',x+.013,y+.013,
          [(.0035,.003),(.0035,-.007),(.002,-.008),(.0002,-.008),(0.,-.007),
           (0.,.003),(.00035,.005),(.002,.006),(.004,.006)],shade,'rubber')
    sweep(stage,cover,'PressFit',x+.001,y+.001,
          [(.008,.0057),(.008,.0062),(.006,.0072),(.004,.0076),(.003,.0075),
           (.001,.0062),(.001,.0057)],tuple(.06+.93*q for q in shade),'rubber')
    for j,s in enumerate((-1,1)):
        from .peninsula import brick
        brick(stage,cover,'Latch'+str(j),(s*(.5*x+.006),0.,.004),(.016,.034,.007),.005,v.IVORY,'rubber')
        for k in range(4):
            bevel(stage,cover,'Tab%d%d'%(j,k),(s*(.5*x+.006),(k-1.5)*.0054,.00745),(.011,.002,.0011),.0008,.0004,
                  (.615,.613,.538),'rubber')
    bevel(stage,cover,'OrderCard',(0.,0.,.0062),(.083,.067,.0004),.007,.00016,v.IVORY,'rubber')
    receiver(stage,supply,(.194,.194),.013,(.773,.755,.654),'glaze')
    receiver(stage,parcel,dim,height,tuple(.54+.36*c for c in shade),'rubber')
    for obj in cell.GetChildren():
        if obj.GetName() in ('pad','panel','lcd'):G.Imageable(obj).MakeInvisible()
    bevel(stage,cell,'Base',(0.,0.,.007),(.195,.184,.014),.012,.0023,(.073,.086,.098),'rubber')
    bevel(stage,cell,'Stainless',(0.,0.,.0155),(.194,.183,.005),.013,.0013,v.SILVER,'alloy')
    brick(stage,cell,'Console',(0.,.115,.007),(.13,.046,.014),.009,(.059,.086,.102),'rubber')
    bevel(stage,cell,'Display',(0.,.115,.015),(.082,.036,.003),.005,.00065,v.INK,'glaze')
    for j,s in enumerate((-1,1)):
        lathe(stage,cell,'Key'+str(j),s*.053,.115,[(.007,.014),(.007,.015),(.0055,.016)],shade if j else v.IVORY,'rubber')
    for obj in bay.GetChildren():
        if obj.GetName() in ('receiver','ticket'):G.Imageable(obj).MakeInvisible()
    bevel(stage,bay,'AntiSlip',(0.,0.,.0035),(.222,.225,.007),.015,.001,v.INK,'rubber')
    bevel(stage,bay,'Nameplate',(0.,.138,.0025),(.084,.05,.005),.009,.001,shade,'rubber')
    sweep(stage,bay,'Border',.215,.218,[(.001,.00692),(.001,.00712),(.003,.00712),(.003,.00692)],shade,'rubber')
