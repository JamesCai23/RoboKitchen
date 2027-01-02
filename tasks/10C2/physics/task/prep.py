"""Turned dough, floured hands, butter chips and powder deposition."""
from .mechanics import *
from .handling import bend
from .pastry import field
from .spreads import scoop_depth,footprint
from .crumb import xyz,tint,mix
from math import tau
from functools import lru_cache
flour=(.958,.893,.782)
dough=(.839,.666,.381)
def butter_chip(mesh,name,point,radius,t,i,rot=None,crumb=0.):
    # Irregular broken facets with broad knife cuts on two sides.
    gen=np.random.default_rng(37+i)
    n=23
    a=np.arange(n)[None,:]*tau/n
    zz=np.array([-.98,-.96,-.79,-.09,.65,.92,.98])[:,None]
    s=np.array([.02,.77,.99,1.,.96,.78,.02])[:,None]
    profile=(abs(np.cos(a))**6+abs(np.sin(a))**6)**(-1/6)
    edge=(.99+.073*np.sin(3*a+i)+.041*gen.normal(size=(len(s),n)))
    c,sn=cos(4.12*i),sin(4.12*i)
    x=s*profile*np.cos(a)*edge*(.86+.19*sin(i+1))
    y=s*profile*np.sin(a)*edge*(1.03+.11*cos(i))
    z=(zz+.11*x-.08*y+.04*gen.normal(size=x.shape))*(1-.52*crumb)
    patch=xyz(x*c-y*sn,x*sn+y*c,z)*radius
    if rot is not None:patch=patch@rot
    mesh.add(name,point+patch,tint(mix((1.,.749,.232),flour,crumb*.9),edge),t,'fat')

def butter(mesh,b,q,lev,rot):
    amt=q.lot[unit(B)]
    if amt<.001 or q.key not in ('bowl',B):return
    in_bowl=q.key=='bowl'
    # The rubbing work disperses fat into small irregular shavings into
    # the same dry bed. Butter never remains as evenly spaced spheres.
    count=18
    for i in range(count):
        frac=clamp(amt*count/85-i)
        if frac==0:break
        gen=np.random.default_rng(721+i)
        if in_bowl:
            pos=b.chips[i]
            x,y=pos[:2]
            damage=pos[2]
            r=(frac**(1/3))*9.1*(1-.91*damage)
            point=V(x,y,lev+1.2-2.1*damage+gen.uniform(-2.5,2.5))
        else:
            phase=i*2.4
            offset=sqrt((i+.5)/count)*(q.r-9)
            x,y=offset*cos(phase),offset*sin(phase)
            r=9.15*frac**(1/3)
            damage=0
            point=V(x,y,3.5+r+gen.uniform(-.3,1.4))
        if r>.48:butter_chip(mesh,'butter%d_'%i+q.key,q.p+point@rot,r,q.t,i,rot,damage)

def paste(mesh,b,faces):
    q=b.ball
    radius,height=b.radius,b.height
    x,y,z,h,fleck,n,a=sheet(radius,height,b.fold,b.pat>0)
    if b.bend_state:
        s=b.bend_state
        X,Zed=bend(x*s.dir,z,radius,height,s.phi)
        # Collapse the interlayer gap and spread the supported stack
        # laterally under the sealing load.
        X=(X-.42*radius*s.press)*(1+.71*s.press)
        z=Zed/(1+s.press)
        x=s.dir*X
        y=y*(1+.13*s.press)
    p=xyz(x,y,z)
    tris=faces(*p.shape[:2])
    if b.holes:center=(q.p+p.reshape(-1,3)[tris].mean(1))
    for i,pt in enumerate(b.holes):
        rad=25*(1-b.gather)
        if rad<.01:continue
        good=np.linalg.norm(center[:,:2]-pt[:2],axis=1)>rad
        tris,center=tris[good],center[good]
        wall=xyz((rad+.26*np.cos(7*a))*np.cos(a),(rad+.26*np.cos(7*a))*np.sin(a),np.linspace(0,height,8)[:,None])
        mesh.add('cavity'+str(i),pt+wall,tint(dough,.83+.06*np.sin(11*a)),q.t)
    dust=clamp(b.dough_flour/2.95)*np.clip(.33+.34*fleck+.22*n,0,1)*h
    col=tint(mix(dough,flour,dust),.974+.057*fleck+.034*n)
    mesh.add('paste',q.p+p,col,q.t,'dry',tris)

def pads(mesh,b,k,q,rot):
    palm=k=='palm'
    flour_g=mass(q.lot)
    qty=clamp(flour_g/(.82 if palm else .47))
    for j in range(4):
        rad=9.1 if palm else 7.7
        # Broad pads run across the grip. The four fingertip contacts
        # face them while the same pinch is rubbed into both surfaces.
        offset=(j-1.5)*2.02*rad
        a=np.arange(36)[None,:]*tau/36
        z=np.array([0,.16,.56,1.45,3.3,6,10,19,29,37,42,44,46])[:,None]
        r=rad*np.array([.01,.31,.58,.81,.94,.997,1.,.925,.97,.978,.817,.51,.035])[:,None]
        x=r*np.cos(a)
        y=r*np.sin(a)
        local=xyz(x*1.38,y+offset,z) if palm else xyz(x+offset,y,z)
        if not palm and b.state=='flour hands':local=xyz(x,y+offset,z)
        n=field(40+j,x+y*.12,y+.4*z,.98)
        coat=np.clip(1.15-z/15+.37*n,.0,1)*qty
        shade=mix((.173,.314,.267),flour,coat)
        mesh.add(k+str(j),q.p+local@rot,shade,22.,'fat')
    mesh.lathe(k+'grip',q.p+V(0,0,36)@rot,[(1,.2),(13,1),(17,6),(18,14),(15,21),(1,24)],(.16,.28,.26),22.,'fat',rot=rot,n=40,sy=2.13 if palm else 1.)
    if not palm:
        mesh.lathe(k+'bridge',q.p+V(0,0,36)@rot,[(1,0),(30,2),(33,9),(29,17),(1,18)],(.16,.28,.26),22.,'fat',rot=rot,n=40,sy=.38)

def dusting(mesh,b,faces):
    if not b.grains:return
    rng=np.random.default_rng(109)
    # Clustered deposition from actual impact sites, unaligned rounded
    # powder residue with wide and fine grains on the work surface.
    centers=[];radius=[]
    for point,g in b.grains:
        n=max(4,round(490*g))
        samples=point+rng.normal(size=(n,3))*[24,34,0]
        samples[:,2]=board[2]+.08
        samples[:,0]=np.clip(samples[:,0],board[0]-166,board[0]+166)
        samples[:,1]=np.clip(samples[:,1],board[1]-132,board[1]+132)
        centers.extend(samples)
        radius.extend(np.clip(rng.lognormal(-.065,.72,n),.21,4.4))
    r=np.asarray(radius)[:,None,None]
    a=np.arange(8)[None,None,:]*tau/8
    h=np.array([.0,.15,.23])[None,:,None]
    size=np.array([1,.79,.05])[None,:,None]*r
    size=size*(1+rng.uniform(-.24,.24,(len(r),1,8)))
    pts=xyz(size*np.cos(a),size*np.sin(a),h*r)+np.array(centers)[:,None,None,:]
    f=faces(3,8)[None,:,:]+24*np.arange(len(r))[:,None,None]
    mesh.add('powder',pts,flour,21,'dry',f.reshape(-1,3).astype('i'))

def spatula(mesh,b,q):
    flex=getattr(q,'flex',0.)
    o=q.p+flex*Z
    steel=(.442,.467,.51)
    mesh.lathe('spreader',o,[(.01,0),(11,0),(13,.31),(13.12,.98),(11,1.5),(.01,1.5)],steel,21,'steel',56,sy=15/13)
    mesh.lathe('neck',o+V(0,10,1),[(3.5,0),(3,3),(2.9,12),(2.5,47-flex),(4,59-flex)],steel,21,'steel',28,sy=.51)
    mesh.lathe('handle_spreader',q.p+V(0,10,1),[(3,48),(6,53),(7,81),(6,120),(4,124),(.1,125)],(.103,.043,.016),21,'wood',26,sy=.78)
    if mass(q.lot)<.0001:return
    j=int(q.lot[unit(C)]>0)
    a=np.arange(55)[None,:]*tau/55
    r=np.linspace(.0001,1,20)[:,None]
    x=13*r*np.cos(a);y=15*r*np.sin(a)
    z=-scoop_depth(mass(q.lot),j)*footprint(x,y,j)
    k=C if j else J
    pot=b.b[k]
    if dist(o[:2],pot.p[:2])<pot.r:z=np.maximum(z,pot.p[2]+3-o[2])
    col=(.98,.867,.558) if j else (.135,.003,.017)
    mesh.add('loaded_spreader',o+xyz(x,y,z),tint(col,1+.037*field(702,x,y,2.3)),q.t,'fat' if j else 'wet')

# Material coordinates before bending, independent of the current tool angle.
@lru_cache(2)
def sheet(radius,height,fold,pressed):
    a=np.arange(152)[None,:]*tau/152
    u=np.linspace(.0001,1,58)[:,None]
    # Returned underside remains visible throughout a turn.
    r=np.concatenate((u*.93,.93+.07*np.sin(np.linspace(.11,pi-.11,22))[:,None],u[::-1]*.93))
    h=np.concatenate((1-.078*u**6,.5+.422*np.cos(np.linspace(.11,pi-.11,22))[:,None],.078*u[::-1]**6))
    rough=(1.11-.25*fold)*(.54 if pressed else 1.)
    x=radius*r*np.cos(a);y=radius*r*np.sin(a)
    n=field(707,x,y,5.4)
    fleck=field(708,x,y,1.67)
    skin=(1.27*n+.46*fleck+1.89*np.cos(5*a+.8)+1.91*np.sin(3*a-2*h))*rough*r**3
    x+=skin*np.cos(a)
    y+=skin*np.sin(a)
    # Fold scars remain in the contacted material after plastic recovery.
    indent=0.
    for i in range(int(fold)):
        scar=x*(-1)**i-.26*radius-.16*y-2*n
        indent+=np.exp(-(scar/3.4)**2)*2.48
    z=np.maximum(0,height*h+(.4+1.9*rough)*n*h+.67*fleck*h-indent*h)
    z+=np.sin(pi*h)*1.9*field(709,x+z,y,4.8)
    z=np.maximum(0,z)
    return x,y,z,h,fleck,n,a
