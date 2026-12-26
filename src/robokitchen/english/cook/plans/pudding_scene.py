"""04C1 reset and deposition geometry. All lengths in metres."""
from __future__ import annotations
import math
from functools import lru_cache
import numpy as np

from ..bodies import Part,ring,vectors
from ..wet.geometry import configure
from ..surface import upload
from . import meter as m
from .roasting import dish,rounded

PREP=np.array([1.770,-.520,.933])
SERVE=np.array([1.770,-.219,.933])
PARK={m.BOWL:[1.680,.150,.933],m.JUG:[1.884,.042,.933],m.OIL:[1.502,.069,.933],
      m.MILK:[1.818,.236,.933],m.PICK:[1.461,.252,.933],m.WHISK:[1.534,.313,.941]}
# shell mass, radius, height, colour
GEOM={m.BOWL:(.41,.083,.078,[.72,.54,.29]),m.JUG:(.29,.056,.107,[.18,.30,.33]),
      m.MILK:(.137,.039,.094,[.84,.87,.90]),m.OIL:(.078,.027,.090,[.54,.50,.14]),
      m.WHISK:(.092,.019,.15,[.32,.39,.45]),m.PICK:(.080,.016,.15,[.13,.32,.23])}
INITIAL={m.BOWL:.340,m.OIL:.0184,m.MILK:.2012}


def circle(r,z,n=48):
    return np.c_[ring(n,r),np.full(n,z)]


def parts():
    return [Part(n,165.,.068,.028,(.17,.20,.24),'pudding_tin') for n in m.TINS]


def _obj(stage,name,xyz,kg,clouds,v,f,c,com,inertia,usd_only):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body
    root=body(stage,name,xyz,np.eye(3),kg,clouds,(v,f))
    configure(root,kg,com,inertia,usd_only)
    UsdGeom.Mesh(root.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(c))
    return root


def tin(stage,p,i,usd_only):
    from robokitchen.english.cook.bridge.mesh import _surface
    base=np.array([rounded(.0675,.0675,.005,z,5) for z in (-.003,0.)])
    v,f=_surface(base)
    c=np.tile([.056,.064,.078],(len(v),1))
    hulls=[base.reshape(-1,3)]
    for xy in m.WELLS:
        profile=[(.0279,.00001),(.0282,.00001),(.0325,.023),(.0325,.0245),(.0307,.025),(.0279,.00011)]
        surface=np.array([circle(r,z)+xy for r,z in profile])
        for j in range(0,48,4):
            hulls.append(surface[:,np.arange(j,j+5)%48].reshape(-1,3))
        add,faces=_surface(surface)
        dye=np.tile([.073,.079,.091],(len(add),1))
        dye[add[:,2]>.023]=[.169,.165,.149]
        f=np.vstack([f,faces+len(v)])
        v=np.vstack([v,add])
        c=np.vstack([c,dye])
        # The pressed-metal flange spans between the four annular wells.
        # The four quadrants meet at the central ribs. Convex segments
        # preserve the full circular openings in the dynamic contact model.
        theta=np.arange(48)*math.tau/48
        x,y=np.cos(theta),np.sin(theta)
        r=.0335/np.maximum(abs(x),abs(y))
        flange=np.array([np.c_[x*rad,y*rad,np.full(48,z)] for rad,z in
             [(.0318,.0229),(r,.0229),(r,.0246),(.0318,.0246)]])+xy
        for j in range(0,48,3):
            idx=np.arange(j,j+4)%48
            hulls.append(flange[:,idx].reshape(-1,3))
            # No fan caps across the open centre of the annulus.
            cells=np.concatenate([flange,flange[:1]],axis=0)[:,idx]
            from scipy.spatial import ConvexHull
            verts=cells.reshape(-1,3)
            hull=ConvexHull(verts)
            faces=hull.simplices.copy()
            a0,a1,a2=verts[faces].transpose(1,0,2)
            wrong=(np.einsum('ij,ij->i',np.cross(a1-a0,a2-a0),hull.equations[:,:3])<0)
            faces[wrong]=faces[wrong,::-1]
            f=np.vstack([f,faces+len(v)])
            v=np.vstack([v,verts])
            c=np.vstack([c,np.tile([.058,.062,.072],(len(verts),1))])
    pos=PREP+[.071*(2*i-1),0.,.0038]
    p.xyz=v
    _obj(stage,p.name,pos,.165,hulls,v,f,c,[0.,0.,.008],[.00026,.00026,.00051],usd_only)


def tool(stage,name,usd_only):
    from robokitchen.english.cook.bridge.mesh import _surface
    kg,r,h,rgb=GEOM[name]
    kg+=INITIAL.get(name,0.)
    if name==m.WHISK:
        # Closed wire loops and a turning handle. Contact at the foot is
        # measured independently from the finite-volume batter.
        v,f=_surface(np.array([circle(a,b) for a,b in ((.006,.039),(.008,.065),(.011,.069),(.01,.146),(.007,.15))]))
        c=np.tile([.037,.092,.093],(len(v),1))
        for angle in np.arange(5)*math.pi/5:
            ax=np.array([math.cos(angle),math.sin(angle),0.])
            perp=np.array([-math.sin(angle),math.cos(angle),0.])
            loops=[]
            for t in np.arange(48)*math.tau/48:
                normal=ax*math.cos(t)+[0.,0.,math.sin(t)]
                center=.018*ax*math.cos(t)+[0.,0.,.018+.029*math.sin(t)]
                loops.append([center+.001*(math.cos(u)*normal+math.sin(u)*perp) for u in np.arange(8)*math.tau/8])
            a,b=_surface(np.array(loops))
            f=np.vstack([f,b+len(v)])
            v=np.vstack([v,a])
            c=np.vstack([c,np.tile([.57,.58,.57],(len(a),1))])
        hulls=[np.vstack((circle(.019,-.012),circle(.019,.030))),
               np.vstack((circle(.009,.030),circle(.010,.151)))]
    elif name==m.PICK:
        profile=[(.016,0.),(.016,.003),(.009,.008),(.007,.035),(.011,.05),(.011,.143),(.009,.15)]
        a=np.array([circle(*p) for p in profile])
        v,f=_surface(a)
        hulls=[a[:3].reshape(-1,3),a[2:].reshape(-1,3)]
        c=np.where((v[:,2]<.008)[:,None],[.041,.137,.118],[.29,.127,.036])
    else:
        profile=[(r-.008,-.005),(r-.005,-.005),(r,0.),(r,h-.003),(r-.002,h),
                 (r-.005,h),(r-.005,.001),(r-.007,0.)]
        rings=np.array([circle(a,b) for a,b in profile])
        v,f=_surface(rings)
        hulls=[np.vstack((circle(r-.005,-.005),circle(r-.005,0.)))]
        hulls.extend(rings[1:7,np.arange(j,j+4)%48].reshape(-1,3) for j in range(0,48,3))
        c=np.tile(np.array(rgb)**2.2,(len(v),1))
        c[v[:,2]>h-.004]=[.64,.61,.55]
        if name in (m.MILK,m.OIL):
            # Metering cap with a physical central outlet.
            bore=m.SPOUT_RADIUS[name]
            lid=np.array([circle(r-.004,h-.006),circle(r-.005,h),circle(bore,h),circle(bore,h-.006)])
            a,b=_surface(np.concatenate((lid,lid[:1])))
            b=b[:2*4*48]  # keep the bore open, remove fan caps
            f=np.vstack([f,b+len(v)])
            v=np.vstack([v,a])
            c=np.vstack([c,np.tile([.13,.15,.18],(len(a),1))])
            hulls.extend(lid[:,np.arange(j,j+5)%48].reshape(-1,3) for j in range(0,48,4))
    if name==m.JUG:
        # Raised, red graduations indicate eight equal volumes in the dosing
        # jug. They move on the actual container with no image-space labels.
        for j in range(1,9):
            z=j*m.DOSE*1.e-6/(math.pi*(r-.006)**2)
            width=.012 if j%2 else .019
            strip=np.array([np.c_[width*np.cos(a),.00048*np.sin(a)-.00012-np.sqrt(r*r-(width*np.cos(a))**2),np.full(24,t)]
                            for a,t in [(np.arange(24)*math.tau/24,z-.00065),
                                        (np.arange(24)*math.tau/24,z+.00065)]])
            a,b=_surface(strip)
            f=np.vstack([f,b+len(v)])
            v=np.vstack([v,a])
            c=np.vstack([c,np.tile([.41,.029,.019],(len(a),1))])
    cm=[0.,0.,h*.5]
    inertia=kg*(r*r*.25+h*h/12.)
    return _obj(stage,name,PARK[name],kg,hulls,v,f,c,cm,[inertia,inertia,kg*r*r*.5],usd_only)


def attach(stage,plan,usd_only):
    from pxr import UsdGeom,UsdPhysics
    if stage.GetEditTarget().GetLayer()!=stage.GetSessionLayer():
        raise RuntimeError('04C1 needs an isolated session layer')
    dish(stage,m.CARRIER,PREP,.156,.087,.015,.390,usd_only)
    dish(stage,m.PLATE,SERVE,.158,.094,.008,.49,usd_only)
    plan.oven.install(stage,usd_only=usd_only)
    plan.visuals={}
    plan.masses={}
    def extra(key,path):
        mesh=UsdGeom.Mesh.Define(stage,path)
        mesh.CreateSubdivisionSchemeAttr().Set('none')
        mesh.CreateDoubleSidedAttr().Set(True)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
        mesh.MakeInvisible()
        plan.visuals[key]=mesh
    for i,p in enumerate(plan.parts):
        tin(stage,p,i,usd_only)
        plan.masses[p.name]=UsdPhysics.MassAPI(stage.GetPrimAtPath('/World/'+p.name)).GetMassAttr()
        for j in range(4):
            extra(4*i+j,'/World/'+p.name+'/Oil%d'%j)
    for name in PARK:
        obj=tool(stage,name,usd_only)
        plan.masses[name]=UsdPhysics.MassAPI(obj).GetMassAttr()
        if name in m.LIP:
            extra(name,'/World/'+name+'/Reservoir')
    extra('flight','/World/ENMeterDrop')
    plan.last_skin=-1


@lru_cache(maxsize=8)
def _rim(i):
    from robokitchen.english.cook.bridge.mesh import _surface
    n=88
    a=np.arange(n)*math.tau/n
    q=np.r_[.05,.70,.97,1.,1.,.997,np.linspace(.985,.01,38)][:,None]
    level=np.r_[0.,0.,0.,.11,.67,.97,np.ones(38)][:,None]
    lip=.38*np.cos(5*a+i)+.32*np.sin(8*a-2.*i)+.16*np.cos(13*a+i*.3)
    rim=np.exp(-((q-.814)/.205)**2)*level*np.ones(n)
    top=level*(1.+np.zeros(n))
    x=q*np.cos(a)
    y=q*np.sin(a)
    pore=np.sin(47*x+16*y)*np.cos(41*y-18*x)+.4*np.cos(80*x+31*y)
    v,f=_surface(np.stack([x,y,top],axis=-1))
    return v,f,rim.ravel(),np.tile(lip,len(q)),pore.ravel()


def puff(i,node):
    base,f,edge,lip,pore=_rim(i)
    v=base.copy()
    h=v[:,2].copy()
    g=node.puff
    side=.026+g*(.002+.001*lip)*h
    v[:,:2]*=side[:,None]
    v[:,2]=-.015+.030*h+g*(edge*(.027+.011*lip)+.0007*pore*h-.005*h)
    v[:,2]+=g*.001*np.sin(v[:,0]*302+i)*h
    temp=node.core+(node.C-node.core)*np.clip(.32+.55*edge+.12*h,0.,1.)
    brown=np.clip(node.brown*(.45+edge*1.22+.14*pore),0.,1.)
    raw=np.array([.975,.842,.53])+.05*node.set_frac
    c=(1.-brown[:,None])*raw+brown[:,None]*[.421,.151,.032]
    c*=1.+(.04*g*pore+.018*lip)[:,None]
    return v,f,np.clip(c,0.,1.)**2.2,temp


def deposit(stage,plan,i,center,R,usd_only=False):
    from pxr import UsdGeom
    food=plan.process.food[i]
    p=Part(m.name(i),float(food.grams),.026,.030,(.98,.87,.57),'yorkshire_pudding')
    v,f,c,temps=puff(i,food)
    # The liquid levels within the measured mould after crossing its open
    # mouth. The first actor pose is derived from the moving mould.
    origin=center+R[:,2]*.0157
    from robokitchen.english.cook.bridge.native import body
    hull=np.vstack((circle(.0256,-.015),circle(.0259,.015)))
    root=body(stage,p.name,origin,R,p.grams*.001,[hull],(v,f))
    configure(root,p.grams*.001,[0.,0.,0.],[.000017,.000017,.000023],usd_only)
    p.mesh=UsdGeom.Mesh(root.GetChild('surface'))
    p.mesh.CreateDisplayColorPrimvar('vertex').Set(vectors(c))
    p.xyz=v
    p.field=temps
    p.patch=None
    plan.parts.append(p)
    return origin


def update_loads(plan):
    b=plan.process.batch
    for n in m.LIP:
        liquid=float(b.cells.sum() if n==m.BOWL else b.stock[n].sum())
        kg=GEOM[n][0]+liquid*.001
        if abs(plan.masses[n].Get()-kg)>1.e-6:
            plan.masses[n].Set(float(kg))
    for i,n in enumerate(m.TINS):
        kg=(165.+float(plan.process.oil[i]))*.001
        if abs(plan.masses[n].Get()-kg)>1.e-6:
            plan.masses[n].Set(kg)


def jets(packets,now):
    """Loft each measured 50 ms section, conserving its volume under gravity."""
    from robokitchen.english.cook.bridge.mesh import _surface
    vertices=[]
    faces=[]
    colours=[]
    base=0
    for p in packets:
        dt=now-p['t']
        spans=np.linspace(dt+.05,dt,9)
        centers=np.array([m.parcel(p['xyz'],p['v'],age) for age in spans])
        speeds=np.maximum(1.e-3,np.abs(p['v'][2]-9.81*spans))
        radii=np.sqrt(p['rate']/(math.pi*speeds))
        rings=np.array([circle(r,0.,24)+center for center,r in zip(centers,radii)])
        v,f=_surface(rings)
        tri=(v-v.mean(0))[f]
        cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        measured=float((cross*tri[:,0]).sum()/6.)
        if measured<=0.:
            raise ValueError('metered section has no volume')
        scale=math.sqrt(.05*p['rate']/measured)
        rings[:,:,:2]=centers[:,None,:2]+(rings[:,:,:2]-centers[:,None,:2])*scale
        dye={m.OIL:[.69,.42,.09],m.MILK:[.95,.92,.84]}.get(p['sender'],[.85,.69,.32])
        vertices.append(rings.reshape(-1,3))
        faces.append(f+base)
        colours.append(np.tile(dye,(len(v),1)))
        base+=len(v)
    return np.vstack(vertices),np.vstack(faces),np.vstack(colours)


def draw(plan,row):
    from robokitchen.english.cook.bridge.mesh import _surface
    a=plan.process
    b=a.batch
    if plan.last_skin!=b.signature:
        for key in [*m.LIP,*range(8)]:
            mesh=plan.visuals[key]
            if isinstance(key,int):
                if b.wells[key,3]<.001 or key in b.filled:
                    mesh.MakeInvisible()
                    continue
                r=.0257
                mass=b.wells[key]
                batter=mass.sum()-mass[3]
                z=(mass[3]/.92+batter)*1.e-6/(math.pi*r*r)
                pos=m.WELLS[key%4]
                colour=np.tile([.61,.405,.066] if batter<.001 else [.85,.69,.32],(192,1))
            else:
                lot=b.cells.sum(0) if key==m.BOWL else b.stock[key]
                if lot.sum()<.001:
                    mesh.MakeInvisible()
                    continue
                r=GEOM[key][1]-.006
                z=lot.sum()*1.e-6/((.92 if key==m.OIL else 1.)*math.pi*r*r)
                pos=np.zeros(3)
                palette=np.array([[.88,.77,.62],[.95,.43,.05],[.98,.951,.85],[.63,.421,.085],[.9,.9,.9],[.14,.06,.03]])
                if key==m.BOWL:
                    mesh.MakeVisible()
                    meshdata=mixture_surface(b)
                    if 'tools' in row and m.point(row,key)[1][2,2]<-.92:
                        meshdata[0][:,2]+=m.LIP[key]-np.max(meshdata[0][:,2])
                    upload(mesh,*meshdata)
                    continue
                colour=np.tile(lot@palette/lot.sum(),(192,1))
            v,f=_surface(np.array([circle(.04*r,.00005),circle(r,.00005),circle(r,z),circle(.02*r,z)]))
            if isinstance(key,str) and 'tools' in row and m.point(row,key)[1][2,2]<-.92:
                v[:,2]+=m.LIP[key]-z-(.006 if key in (m.MILK,m.OIL) else 0.)
            mesh.MakeVisible()
            upload(mesh,v+pos,f,colour)
        plan.last_skin=b.signature
    mesh=plan.visuals['flight']
    if not b.in_air:
        mesh.MakeInvisible()
    else:
        v,f,c=jets(b.in_air,row['t'])
        mesh.MakeVisible()
        upload(mesh,v,f,c)
    for i,p in zip(b.filled,plan.parts[2:],strict=True):
        food=a.food[i]
        v,f,c,T=puff(i,food)
        state=(round(food.puff,4),round(food.brown,4),round(food.set_frac,4))
        if p.patch!=state:
            upload(p.mesh,v,f,c)
            p.patch=state
            p.xyz=v
        p.field=T


@lru_cache(maxsize=1)
def _bowl_surface():
    from robokitchen.english.cook.bridge.mesh import _surface
    n=192
    a=np.arange(n)*math.tau/n
    r=np.r_[.001,.076,.076,np.linspace(.075,.0002,81)][:,None]
    u=r*np.cos(a)
    v=r*np.sin(a)
    z=np.ones_like(u)
    z[:2]=0.
    vertices,faces=_surface(np.stack([u,v,z],axis=-1))
    x,y,_=vertices.T
    angle=np.arctan2(y,x)
    surface_noise=np.cos(483*x+84*y)*np.sin(377*y-219*x)+.6*np.cos(509*y-638*x)
    wobble=.13*np.sin(x*53.+y*28.)+.071*np.cos(x*127.-y*35.)
    phi=angle+wobble
    weights=np.exp((np.cos(phi[:,None]-np.arange(12)*math.tau/12)-1.)*13.)
    weights/=weights.sum(1)[:,None]
    yolks=np.zeros_like(x)
    for j,deg in enumerate([169.,218.,270.,326.]):
        a=math.radians(deg)
        tx=x-.047*math.cos(a)
        ty=y-.047*math.sin(a)
        rr=(tx/(.0148+.0005*j))**2+(ty/(.0158-.0005*j))**2
        yolks=np.maximum(yolks,np.sqrt(np.clip(1.-rr,0.,1.)))
    return vertices,faces,weights,yolks,surface_noise


def mixture_surface(batch):
    """The same local egg/flour sectors drive the measured mixing and surface.
    Visible liquid uses nominal 1 g/mL. Unmixed flour has lower bulk density.
    """
    v,f,w,yolk,noise=_bowl_surface()
    points=v.copy()
    x,y,top=v.T
    local=batch.cells[:,:3]
    grams=float(batch.cells.sum())
    if grams<=1.e-8:
        raise ValueError('empty mixing bowl')
    frac=w@(local/np.maximum(1.e-8,local.sum(1)[:,None]))
    flour,egg,milk=frac.T
    clump=batch.lump_fraction
    unbroken=math.exp(-2.6*batch.travel)
    rough=clump*flour*(.010*np.cos(28.*x-13.*y)+.0016*noise+.012)
    ridge=.00065*np.exp(-(np.hypot(x,y)-.073)**2/.000009)
    mean=(grams+float(batch.lumps.sum())*.68)*1.e-6
    h=mean/(math.pi*.076**2)+rough+ridge+unbroken*yolk*.012
    h+=.00031*np.sin(102*x+11*y)*np.cos(46*y-35*x)
    points[:,2]=h*top
    tri=points[f]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    volume=float((normals*tri[:,0]).sum()/6.)
    points[:,2]*=mean/volume
    palette=np.array([[.942,.859,.705],[.917,.557,.153],[.983,.95,.84]])
    rgb=frac@palette
    granular=.066*noise*flour*clump
    rgb*=np.maximum(.71,1.+granular)[:,None]
    white=np.clip(unbroken*egg,0.,1.)[:,None]
    rgb=rgb*(1.-white)+white*np.array([.865,.72,.422])
    yellow=np.clip(8.*yolk,0.,1.)[:,None]*unbroken
    rgb=rgb*(1.-yellow)+yellow*np.array([1.,.338,.024])
    return points,f,np.clip(rgb,0.,1.)
