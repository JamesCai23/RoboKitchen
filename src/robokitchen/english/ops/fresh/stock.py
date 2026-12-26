"""Stock topology. All children are present and fixed to their own lot until fracture."""
from dataclasses import dataclass,replace
import math
import numpy as np
from . import visual as v, room


@dataclass(frozen=True)
class Part:
    name:str
    lot:str
    kind:str
    g:float
    size:tuple
    p:tuple
    dest:int
    angle:float=0.
    form:str='sector'
    shape:tuple=()

    def data(self):
        return dict(id=self.name,source=self.lot,mass_g=self.g,dimensions_m=self.size,
                    family=self.kind,cut=self.form,edible=self.dest>=0)


@dataclass(frozen=True)
class Press:
    name:str
    lot:str
    center:tuple
    home:tuple
    mode:str
    shape:tuple
    targets:tuple
    depth:float
    reuse:str=''

    @property
    def actor(self):
        if self.reuse:return self.reuse
        if self.lot in ('red0','yellow1'):
            return 'Scoop0' if self.mode=='scoop' else 'WedgeKnife0'
        return self.name


COLOUR={
    'squash':((.063,.112,.018),(.967,.393,.033)),
    'red':((.554,.013,.006),(.923,.069,.021)),
    'yellow':((.968,.542,.009),(1.,.793,.113)),
    'apple':((.607,.026,.009),(.937,.783,.437)),
    'pear':((.442,.514,.074),(.858,.818,.493)),
    'carrot':((.772,.145,.009),(.958,.227,.006)),
    'courgette':((.023,.142,.015),(.792,.824,.392)),
    'cucumber':((.03,.18,.048),(.605,.776,.382)),
    'tomato':((.552,.021,.008),(.834,.065,.038)),
    'asparagus':((.108,.327,.042),(.434,.646,.13)),
    'aubergine':((.072,.014,.046),(.799,.766,.518)),
    'broccoli':((.058,.171,.016),(.139,.299,.066)),
    'chicken':((.679,.339,.239),(.802,.497,.354)),
}


def radial(key,parts,tools,kind,k,center,n,rin,rout,h,mass,core,sep):
    """Cored ring. Edible pieces share their arc, end faces and longitudinal profile."""
    x,y=center
    base=room.BOARD+.0005+h*.5
    lot=f'{kind}{k}'
    angle=math.tau/n
    if n%4:
        theta=.0
    else:
        theta=angle*.5
    names=[]
    for i in range(n):
        a=angle*i+theta
        rho=(rin+rout)/2
        name=f'Slice{k}_{i:02}'
        p=(x+rho*math.cos(a),y+rho*math.sin(a),base)
        d=0 if math.cos(a)>0 else 1
        parts.append(Part(name,lot,kind,mass/n,(rout-rin,2*rout*math.sin(angle*.5),h),p,d,
                          a,'sector',(rin,rout,angle)))
        names.append(name)
    middle=f'Core{k}'
    parts.append(Part(middle,lot,kind,core,(rin*1.82,rin*1.82,h),(x,y,base),-1,0.,'core'))
    if sep:
        home=((-1 if k==0 else 1)*.213,.203 if key=='10P' else .24) if key in ('05P','10P') else ((-.409 if k==0 else .409) if key=='04E' else .409,.231)
        if key=='04E':home=(-.337,.242)
        tools.append(Press(f'Scoop{k}',lot,center,home,'scoop',
                           (rin,n,rout,theta), (middle,),h))
    else:
        names.append(middle)
    tools.append(Press(f'WedgeKnife{k}',lot,center,(.0 if key=='04E' else x,.203 if key=='10P' else .246),'radial',
                       (rin,n,rout,theta), tuple(names),h))


def catalog(key):
    parts=[]
    tools=[]
    if key=='03E':
        radial(key,parts,tools,'squash',0,(0.,-.018),12,.033,.076,.046,540,60,True)
    elif key=='04E':
        for i,kind in enumerate(['red','yellow']):
            radial(key,parts,tools,kind,i,((i-.5)*.230,-.018),8,.029,.0385,.068,96,24,True)
    elif key=='05P':
        for i,kind in enumerate(['apple','pear']):
            radial(key,parts,tools,kind,i,((i-.5)*.230,-.018),8,.012,.036,.058,156+12*i,17,True)
    elif key=='10P':
        for i in range(2):
            radial(key,parts,tools,'pear',i,((i-.5)*.23,.075),6,.011,.034,.059,138,16,True)
    if key not in ('03E','04E','05P'):
        from . import linear,kits
        linear.catalog(key,parts,tools)
        if key=='04P':
            from . import sample
            sample.catalog(parts,tools)
        if key=='06P':
            from . import carry
            carry.add(parts,tools)
        if key=='07P':kits.asparagus(parts,tools)
        if key=='08P':kits.tomatoes(parts,tools)
    if key in ('06P','07P','08P','10P'):
        # Repeat a stroke with one physical implement of each size and shape.
        # Source IDs and force histories remain distinct for each seam group.
        existing={}
        for i,u in enumerate(tools):
            ref=existing.setdefault((u.mode,u.shape),u)
            if u is not ref:tools[i]=replace(u,reuse=ref.name,home=ref.home)
    return parts,tools


def other_mesh(stage,prim,part):
    from . import linear,kits
    if part.form=='fillet':
        from . import sample
        return sample.fillet(stage,prim,part)
    if part.form=='floret':
        v.rect(stage,prim,'support',(0.,0.,0.),part.size,None)
        from .cargo import sprig
        return sprig(stage,prim,int(part.lot[-1])*10+part.shape[0],dims=part.size)
    if part.form in ('spear','root','half'):
        return kits.food(stage,prim,part)
    linear.food(stage,prim,part)


def squash_radius(ri,ro,phi,z):
    r=ro*(.985+.030*math.cos(phi*11+.24*z))
    r=ri+(r-ri)*(1.-.125*(.5-z)**3-.075*abs(z*2.)**3)
    return r*(1.-.068*math.exp(-((z+.36)/.124)**2))


def point_surface(stage,prim,part):
    """Visible continuous rind with a lighter flesh annulus and facet faces."""
    if part.kind in ('apple','pear'):
        from .orchard import wedge
        return wedge(stage,prim,part)
    if part.kind in ('red','yellow'):
        from .surfaces import pepper
        return pepper(stage,prim,part)
    rin,rout,arc=part.shape
    angle=part.angle
    height=part.size[2]
    rho=(rin+rout)/2
    skin,flesh=COLOUR[part.kind]
    def coord(u,r,z):
        return [r*math.cos(angle+u)-rho*math.cos(angle),r*math.sin(angle+u)-rho*math.sin(angle),z]
    mesh=v.Surface()
    count=22
    # End cap edge and side surface form a closed profile around the cut axis.
    sites=[]
    for u in np.linspace(-arc*.501,arc*.501,count):
        ring=[]
        for z in np.linspace(-.5,.5,16):
            rv=rout
            phi=angle+u
            if part.kind in ('red','yellow'):
                rv*=.919+.061*math.cos(4*phi)+.047*math.sin(z*3.4)
            elif part.kind=='pear':
                rv*=.891-.184*math.sin(z*3.2)+.056*math.cos(z*3.42)
            elif part.kind=='apple':
                rv*=1.-.045*math.cos(5*phi+z*1.3)
            else:
                rv*=.985+.030*math.cos(phi*11+.24*z)
            rv=max(rv,rin+.005)
            if part.kind=='squash':
                rv=squash_radius(rin,rout,phi,z)
            else:
                rv=rin+(rv-rin)*(1.-.454*abs(z*2.)**4)
            ring.append((*coord(u,rv,z*height),tuple(t*(.90+.095*math.sin(17*phi+5*z)**2) for t in skin)))
        if part.kind=='squash':
            ring += [(*coord(u,(rv-.002),height*.5),(.892,.398,.046)),
                     (*coord(u,(rv+rin)*.5,height*.5),(.949,.458,.028)),
                     (*coord(u,rin,height*.5),(.905,.29,.019)),
                     (*coord(u,rin,-height*.5),flesh)]
        else:
            for z in (.5,-.5):
                ring.append((*coord(u,rin,z*height),flesh))
        sites.append(ring)
    for i,ring in enumerate(sites):
        for j,pt in enumerate(ring):
            mesh.pts.append(pt[:3])
            mesh.colours.append(pt[3])
            if i:
                idx=len(ring)*i+j
                nxt=len(ring)*i+(j+1)%len(ring)
                mesh.faces.append((idx-len(ring),idx,nxt,nxt-len(ring)))
    for i in (0,-1):
        base=len(mesh.pts)
        for x,y,z,_ in sites[i]:
            mesh.pts.append((x,y,z))
            mesh.colours.append(flesh)
        ids=list(range(base,len(mesh.pts)))
        mesh.faces.append(ids if i==0 else ids[::-1])
    surface=mesh.emit(stage,prim,'Rind')
    surface.CreateDoubleSidedAttr(True)


def sector_collision(stage,prim,part):
    """Convex contact sectors follow the rind and leave the physical corer free."""
    from .solid import hull
    from .orchard import fruit_shape
    if part.kind in ('red','yellow'):
        # Lobe contact is constructed beside its generated surface in pepper().
        return
    ri,ro,arc=part.shape
    rho=(ri+ro)/2
    a=part.angle
    delta=arc*.5-.009
    # The innermost chord must clear the plug across its full height.
    low=max(ri+.00038,(ri*.91+.00045)/math.cos(delta))
    pts=[]
    for theta in np.linspace(a-delta,a+delta,9):
        def add(r,z):
            pts.append((r*math.cos(theta)-rho*math.cos(a),r*math.sin(theta)-rho*math.sin(a),part.size[2]*z))
        if part.kind in ('apple','pear'):
            # Retain the foot and shoulder, unlike a prism spanning the full height.
            for u in (0.,.035,.1,.22,.32,.43,.59,.73,.86,.95,.985,1.):
                r,z=fruit_shape(part.kind,u,theta)
                if u<.09:r=max(r,.742 if part.kind=='pear' else .682)
                add(max(low+.00016,ro*r-.00028),z)
            add(low,-.5)
            add(low,.454 if part.kind=='apple' else .49)
        else:
            for z in (-.5,.5):
                add(low,z)
            for z in np.linspace(-.5,.5,12):
                add(squash_radius(ri,ro,theta,z)-.00024,z)
    hull(stage,prim,'cutCell',pts)


def core_mesh(stage,prim,part):
    r,h=.5*part.size[0],part.size[2]
    v.rect(stage,prim,'core',(0,0,0),(r,h),None)
    m=v.Surface()
    if part.kind in ('apple','pear'):
        from .orchard import core
        return core(stage,prim,part)
    if part.kind in ('red','yellow'):
        from .surfaces import pith
        return pith(stage,prim,part)
    if part.kind=='squash':
        from .rind import pulp
        return pulp(stage,prim,r,h)
    else:
        m.lump((0.,0.,0.),(r,r,h*.49),(.735,.591,.245),12,8,exponent=.46)
    m.lump((0,0,.257*h),(.0067,.0067,.252*h),(.107,.136,.029),12,8,exponent=.56)
    m.emit(stage,prim,'Seeds')


def tool_shape(stage,root,tool):
    if tool.mode not in ('scoop','radial'):
        from . import linear,kits
        if tool.mode=='chicken':
            from . import sample
            return sample.cutter(stage,root,int(tool.name[-1]))
        if tool.mode=='branch':
            from . import carry
            return carry.knife(stage,root)
        if tool.mode in ('trim','cherry'):
            return kits.knife(stage,root,tool)
        return linear.knife(stage,root,tool)
    if tool.lot in ('squash0','red0','yellow1') or (tool.lot.startswith('pear') and tool.shape[1]==6):
        from .rind import cutter
        return cutter(stage,root,tool)
    ri,n,ro,theta=tool.shape
    reach=ro+.009
    if tool.mode=='radial':
        for i in range(n):
            u=theta+(i+.5)*math.tau/n
            q=(.5*(ro+ri)*math.cos(u),.5*(ro+ri)*math.sin(u),.012)
            v.rect(stage,root,f'blade{i}',q,(ro-ri+.008,.003,.024),v.SILVER,yaw=u)
    # The physical corer lands inside the plug, clear of the surrounding crop.
    cutter_radius=ri*(.69 if tool.mode=='scoop' else .93)
    for i in range(20):
        u=math.tau*i/20
        q=(cutter_radius*math.cos(u),cutter_radius*math.sin(u),.011)
        v.rect(stage,root,f'loop{i}',q,(.0032,ri*.31,.022),v.SILVER,yaw=u)
    if tool.mode=='scoop':
        reach=ri+.014
        cup=v.Surface()
        cup.lump((0,0,.026),(ri,ri,.012),(.315,.368,.407),22,10)
        cup.emit(stage,root,'cup')
        v.rect(stage,root,'plug',(0,0,.002),(ri*1.10,ri*1.10,.004),v.SILVER)
    v.rect(stage,root,'spine',(0,0,.026),(2*reach,.016,.009),v.SILVER)
    for i,sign in enumerate((-1,1)):
        v.rect(stage,root,f'handle{i}',(sign*reach,0,.036),(.021,.078,.022),v.TEAL)
        for j in (-1,1):
            v.rect(stage,root,f'rivet{i}_{j+1}',(sign*reach,j*.024,.047),(.003,.001),v.SILVER,False)
