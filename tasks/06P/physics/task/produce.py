"""Cohesive parent inventory with a separate random stream for fine anatomy."""
import math
import numpy as np
from .geometry import Surface, TAU, BOARD, Z
from .contact import cover, sprig_planes, X
from .cucumber import cucumbers,cut_sheet
from .tissues import section_uv,tube_uv
from .occupancy import FLORET


def unit(v):
    return v/np.linalg.norm(v)


def frame(axis):
    u=unit(np.cross(axis,[0.,1.,0.] if abs(axis[1])<.94 else [1.,0.,0.]))
    return u,np.cross(axis,u)


def stem_rings(pts,radii,n,phase,straight=False):
    pts=np.asarray(pts)
    angles=np.arange(n)*TAU/n
    rings=[]
    for i,(center,r) in enumerate(zip(pts,radii)):
        axis=unit(pts[min(i+1,len(pts)-1)]-pts[max(i-1,0)])
        if i==0 or not straight:
            u,v=frame(axis)
        else:
            v=unit(np.cross(axis,u))
            u=np.cross(v,axis)
        ribs=1.+(.048*np.sin(5*angles+phase)+.027*np.cos(3*angles-phase))*(min(1.,i*.58) if straight else 1.)
        rings.append(center+r*ribs[:,None]*(np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v))
    return rings


def bud(s,center,axis,r,phi):
    # Constricted calyx and folded, slightly lobed unopened corolla.
    u,v=frame(axis)
    a=phi+np.arange(7)*TAU/7
    direction=np.cos(a)[:,None]*u+np.sin(a)[:,None]*v
    s.rings([center+z*r*axis+(r*w*(1+.07*np.sin(3*a+phi)))[:,None]*direction
             for z,w in ((-1.36,.32),(-.43,.91),(.31,1.),(.90,.65),(1.07,.21))])


def section(k,path,root,neck,radius,tile,sign,edge):
    # Merge green skin into pith through an uneven fibrous vascular ring.
    # Each pedicel and its parent share the same cambium and bundle pattern.
    a=np.arange(16)*TAU/16
    u,v=frame(neck)
    rim=edge-root
    cut=Surface()
    inset=lambda r,d:root+rim*np.asarray(r)[:,None]-d[:,None]*neck*sign
    teeth=.5+.5*np.cos(5*a+tile)
    bark=inset(.87+.04*np.sin(3*a+tile),.000041+.000037*teeth)
    vascular=inset(.67+.045*np.cos(4*a+tile),.000124+.000084*teeth)
    pith=inset(.52+.032*np.cos(5*a+tile),.000078+.000030*teeth)
    heart=inset(.13+.04*np.sin(3*a+tile),.000125+.000031*teeth)
    cut_sheet(cut,[edge,bark,vascular,pith,heart],sign)
    section_uv(cut,0,root,u,v,radius,tile,.431)
    k.mesh(path,cut,'medulla')


def crown_mesh(k,p,root,neck,radius,rng,detail,tile):
    phase=rng.uniform(0,TAU)
    stem=Surface()
    # Ring 2 is the outside elbow, including Pedicels point 40. Both
    # convex stalk parts own the entire ring, so their support overlaps.
    elbow=root+neck*.006
    end=np.array([0.,0.,-.0049])
    pts=[root,root+.003*neck,elbow,
         elbow+.29*(end-elbow)-Z*.0008,elbow+.67*(end-elbow)-Z*.0007,end]
    rings=stem_rings(pts,[radius,radius*.978,.00378,.00362,.00334,.00365],16,phase,True)
    stem.rings(rings,False)
    tube_uv(stem,np.linspace(0.,1.,len(rings)),16)
    stem.uv[:,1]+=tile*.177
    # The terminal cap is inside the branchlets. The exposed end is layered.
    stem.faces.append(16)
    stem.indices.extend(range(80,96))
    stem.uv=np.vstack([stem.uv,stem.uv[-64:].reshape(16,4,2)[:,3]])
    section(k,p+'/Medulla',root,neck,radius,tile,-1,rings[0])
    if p.endswith('/'+FLORET):k.p40=stem.points[40].copy()
    k.mesh(p+'/Pedicels',stem,'stem')
    cover(k,p+'/NeckContact',stem.points[:48],sprig_planes(neck),.00036,.00012)
    cover(k,p+'/ElbowContact',stem.points[32:],sprig_planes(end-elbow),.00036,.00012)
    limbs=Surface()
    calyx=Surface()
    buds=[Surface() for _ in range(4)]
    forks=[]
    for j in range(4):
        angle=phase+j*TAU/4+detail.uniform(-.31,.31)
        v=np.array([math.cos(angle),math.sin(angle),0.])
        origin=end-.0023*unit(end-elbow)
        fork=end+v*detail.uniform(.0031,.0048)+Z*detail.uniform(.0021,.0038)
        forks.append(fork)
        limbs.rings(stem_rings([origin,.5*(origin+fork)-Z*.00072,fork],
                               [.00259,.00212,.00160],11,angle))
    forks=np.array(forks)
    spread=detail.uniform(.908,1.015)
    squash=detail.uniform(.84,1.01)
    lift=detail.uniform(.0075,.0090)
    for l in range(11):
        # Keep the lot RNG draw order unchanged. Secondary branching and
        # variations within a spray use an independent, per-floret seed.
        an=l*2.39996+phase+rng.uniform(-.10,.10)
        rad=.01032*math.sqrt(l/10)*spread*detail.uniform(.95,1.02)
        side=np.array([math.cos(an),math.sin(an)*squash,0.])
        top=rad*side+Z*(lift*(1.-.72*(rad/.0107)**2)+rng.uniform(-.001,.001))
        shade=int(rng.integers(3))
        base=forks[np.argmin(np.linalg.norm(forks-top,axis=1))]
        axis=unit(Z+side*(rad/.015)+detail.uniform(-.09,.09,3))
        u,v=frame(axis)
        pivot=top-.00248*axis
        limbs.rings(stem_rings([base,(base+pivot)*.5-.00063*Z,pivot,top],
                               [.00154,.00138,.00112,.00085],10,an))
        # Three or four secondary branches hold an irregular terminal spray.
        rw=detail.uniform(.00346,.00428)
        ry=rw*detail.uniform(.79,1.08)
        m=int(detail.integers(3,5))
        for beta in an+np.arange(m)*TAU/m:
            reach=(rw*math.cos(beta)*u+ry*math.sin(beta)*v)
            tip=top+.75*reach+.00052*axis
            limbs.rings(stem_rings([pivot,.5*(pivot+tip)-.00045*axis,tip],
                                   [.00092,.00079,.00054],7,beta))
        a=np.arange(15)*TAU/15
        outline=(rw*np.cos(a)[:,None]*u+ry*np.sin(a)[:,None]*v)*(1+.09*np.sin(m*a+an))[:,None]
        calyx.rings([top+w*outline+h*axis for w,h in ((.26,-.00250),(.81,-.00084),
                    (1.,.00029),(.89,.00152),(.60,.00244),(.18,.00299))])
        count=int(detail.integers(35,49))
        for h in range(count):
            stream=rng if h<32 else detail
            beta=h*2.39996+an+stream.uniform(-.16,.16)
            rr=np.sqrt((h+.45)/count)*1.026
            radial=math.cos(beta)*u+math.sin(beta)*v
            pos=top+rr*(math.cos(beta)*rw*u+math.sin(beta)*ry*v)
            pos+=axis*(.00037+.00269*math.sqrt(max(0.,1-rr**2))+detail.uniform(-.00028,.00031))
            size=stream.uniform(.000575,.000912)*(rw/.00388)
            hue=int(stream.choice(3,p=(.42,.37,.21)))
            if shade==0 and hue==2:hue=3
            if shade==2 and hue==0:hue=1
            bud(buds[hue],pos,unit(axis+rr*radial*.85),size,beta)
    k.mesh(p+'/Branchlets',limbs,'shoot')
    k.mesh(p+'/Calyces',calyx,'calyx')
    for l,mesh in enumerate(buds):
        if mesh.points:k.mesh(p+'/Buds'+str(l),mesh,'bud'+str(l))
    cloud=np.vstack([s.points for s in (limbs,calyx,*buds) if s.points])
    cover(k,p+'/CurdContact',cloud,sprig_planes(Z),.00036,.00012)


def broccoli(k,index):
    lot='head'+str(index+1)
    base=BOARD+[.014+.131*index,.004+.008*index,.0162]
    path=k.body(lot,base,.055,[.00003]*3,17.2+.25*index)
    stalk=Surface()
    stalk.twig([0,0,0],[-.004,0,.031],.014,.010,24)
    stalk.twig([-.004,0,.029],[-.013,0,.075],.009,.0043,16)
    k.joint(lot)
    k.box(path+'/Foot',[0,0,.019],[.019,.019,.0378],coll=True)
    rng=k.rng
    for j in range(9):
        # Opposite lateral sprays. A straight stretch at each neck gives the
        # paring edge a free vertical approach after removing the apical shoot.
        side=1 if j<4 or j==8 else -1
        y=(j%4-1.5)*.034+rng.uniform(-.001,.001)
        height=.056-.013*abs(y)/.051+rng.uniform(-.002,.002)
        root=base+[side*.023,y,height]
        crown=root+[side*rng.uniform(.020,.023),rng.uniform(-.0016,.0016),rng.uniform(.012,.017)]
        joint=base+[-.003,.16*y,.021+.004*(j%2)]
        if j==8:
            root=base+[.001,0,.075]
            crown=base+[.022,.002,.094]
            joint=base+[-.013,0,.075]
        neck=side*X
        radius=rng.uniform(.0037,.0046)
        if j!=8:
            stalk.twig(joint-base,root-base-neck*.008,.006,.0048,16)
        stalk.twig(root-base-neck*(.014 if j==8 else .008),root-base,.0048,radius,16)
        del stalk.indices[-stalk.faces.pop():]
        section(k,path+'/Scar'+str(j),root-base,neck,radius,index*9+j,1,np.array(stalk.points[-16:]))
        name=f'{lot}_floret{j+1:02d}'
        mass=float(rng.uniform(.006,.0094))
        p=k.body(name,crown,mass,[mass*.00019]*3,17.2+.25*index)
        detail=np.random.default_rng(130600+index*9+j)
        crown_mesh(k,p,root-crown,neck,radius,rng,detail,index*9+j)
        k.joint(name,lot)
        k.pieces[name]=dict(lot=lot,kind='floret',seam=root,radius=radius,ordinal=j+1,angle=0.,side=side)
    k.mesh(path+'/Rachis',stalk,'cutstem')

def grow(k):
    for i in range(2):cucumbers(k,i)
    for i in range(2):broccoli(k,i)
