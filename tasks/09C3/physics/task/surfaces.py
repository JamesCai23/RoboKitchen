"""Metric surface builder shared between native Hydra and the contact/thermal raster."""
from .kitchen import *
from .fork import PITCH,WIRE
from functools import lru_cache
from collections import defaultdict
from typing import NamedTuple
class Surface(NamedTuple):
    points:np.ndarray
    tri:np.ndarray
    rgb:np.ndarray
    degrees:np.ndarray
    ids:np.ndarray
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def mix(x,y,t):return np.asarray(x)+(np.asarray(y)-np.asarray(x))*np.asarray(t)[...,None]
def rotation(a):
    return np.array([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0.,0.,1.]])
def tilt(a):
    return np.array([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
def grid(*args):return np.stack(np.broadcast_arrays(*args),-1)
def circle(n):return np.arange(n)*2*pi/n
@lru_cache(None)
def faces(m,n,cap):
    k=np.arange((m-1)*n);j=k-k%n+(k+1)%n
    f=np.vstack((grid(k,j,k+n),grid(j,j+n,k+n)))
    if cap:
        k=np.arange(1,n-1)
        f=np.vstack((f,grid(0,k+1,k),grid(0,k,k+1)+(m-1)*n))
    return f.astype('i')
def ring(p,profile,n=64):
    r,z=np.array(profile).T
    return grid(r[:,None]*np.cos(circle(n)),r[:,None]*np.sin(circle(n)),z[:,None])+p
def tube(path,r,n=10):
    path=np.asarray(path)
    t=unit(np.gradient(path,axis=0))
    ref=[0.,0.,1.] if np.max(abs(t[:,2]))<.975 else [0.,1.,0.]
    a=unit(np.cross(t,ref));b=np.cross(t,a)
    phi=circle(n)
    return path[:,None,:]+np.asarray(r)[...,None,None]*(a[:,None,:]*np.cos(phi)[:,None]+b[:,None,:]*np.sin(phi)[:,None])
def ball(p,r,n=12):
    t=np.linspace(.012,pi-.012,n//2+1)[:,None];a=circle(n)
    return p+grid(np.sin(t)*np.cos(a),np.sin(t)*np.sin(a),-np.cos(t))*r
def rod(x,y,r,n=12):
    return tube(np.linspace(x,y,4),np.array([.82,1.,1.,.82])*r,n)
def random(shape,i):return np.random.default_rng(1960+i).uniform(-1,1,shape)
def beveled(p,d,h,r):
    edge=[]
    for i in range(4):
        t=(i+np.linspace(0,1,7))*pi/2
        corner=np.sign([cos(i*pi/2+.5),sin(i*pi/2+.5)])*(np.array(d)/2-r)
        edge.extend(corner+r*grid(np.cos(t),np.sin(t)))
    return np.array([grid(*(np.array(edge)*k).T,z) for k,z in ((.973,0),(1,.002),(1,h-.002),(.973,h))])+p
class Batch:
 def __init__(self):self.groups=defaultdict(list)
 def add(self,mat,id,xyz,c,T=21.,cap=True):
    pts=np.asarray(xyz)
    m,n,_=pts.shape
    f=faces(m,n,cap)
    col=np.broadcast_to(c,pts.shape);temp=np.broadcast_to(T,pts.shape[:2])
    self.groups[mat].append(Surface(pts.reshape(-1,3),f,col.reshape(-1,3),temp.ravel(),np.full(len(f),id,'i')))
 def merge(self):
    out={}
    for name,g in self.groups.items():
        if len(g)==1 and name in ('lacquer','crust','dust','muscle'):
            part=g[0]
            if part.points.dtype==part.rgb.dtype==part.degrees.dtype==np.dtype('f') and isinstance(part,Surface):
                out[name]=part
                continue
        v,f,c,t,i=zip(*g)
        offs=np.cumsum([0]+list(map(len,v)),dtype="i")[:-1]
        out[name]=Surface(np.vstack(v,dtype="f"),np.vstack([a+b for a,b in zip(f,offs)]),np.vstack(c,dtype='f').clip(0,1),np.concatenate(t,dtype='f'),np.concatenate(i))
    return out

@lru_cache(None)
def vessel(j):
    p=STATIONS[j];r,flat,h=SPECS[j]
    w=j==0;thick=.005 if w else .0045
    R=np.linspace(r,flat,17)
    z=h*((R-flat)/(r-flat))**2
    prof=[(.002,-.007),(.75*flat,-.008),(.96*flat,-.007)]+list(zip(R[::-1]+thick,z[::-1]-thick))+[(r+.004,h+.0008),(r+.002,h+.0025),(r,h+.001)]+list(zip(R,z))+[(.001,0)]
    pts=ring(p,prof,100)
    c=([.038,.045,.054] if w else [.82,.85,.84] if j!=9 else [.038,.103,.13])
    col=np.ones_like(pts)*c
    col*=1+random(pts.shape[:2],420+j)[...,None]*(.49 if w else .028)
    if j in (1,4,5,6,7,9):col[20:22]=[.02,.109,.154]
    if j==2:col[20:22]=[.26,.46,.56]
    return pts,col

@lru_cache(None)
def board():
    return beveled(BOARD-[0,0,.02],[.280,.276],.02,.019)

@lru_cache(None)
def powder_wrappers():
    # The lettering is cut into the paper triangles. Both colours occupy
    # one level, 120 micrometres outside each actual tapered cup facet.
    import json
    from pathlib import Path
    data=json.loads(Path(__file__).with_name('cup_print.json').read_text())
    labels=[]
    for i,name in enumerate(('Cornflour','Five Spice')):
        item=data[i]
        if (item['name'],item['contents'],item['radius'])!=(name,LIQ[i],RADS[i]):
            raise ValueError('Paper marking must follow the measured ingredient')
        f=np.asarray(item['tri'],dtype='i')
        color=np.array([[.92,.855,.69],[.005,.012,.019]],dtype='f')
        labels.append(Surface(np.asarray(item['points']),f,
                      color[np.asarray(item['ink'])],np.full(len(item['points']),21.,'f'),
                      np.full(len(f),3200+i,'i')))
    return labels

def station(s,b):
    for j in range(len(STATIONS)):
        w=j==0
        pts,col=vessel(j)
        def pivot(x):
            o=pour.pivot(W)
            return (x-o)@tilt(s.tilt).T+o
        if w:
            pts=pivot(pts)
            for pad in (-.023,.023):
                b.add('steel',3001,pivot(rod(W+[pad,-.149,.049],W+[pad*.34,-.194,.081],.006)),[.37,.37,.36],s.wok*.54+9)
            b.add('black',3001,pivot(tube(W+np.array([[0,-.184,.078],[0,-.198,.083],[0,-.212,.088],[0,-.333,.11],[0,-.346,.11]]),np.array([.012,.017,.018,.016,.012]),18)),[.026,.016,.01],s.wok*.16+18)
        b.add('iron' if w else ('glass' if j==2 else 'china'),3000+j*10,pts,col,s.wok if w else 21.,False)
    b.add('board',3100,board(),[.53,.26,.092])
    # Wrinkled cellulose pad conforms to the draining plate.
    x,y=np.meshgrid(np.linspace(-.103,.103,95),np.linspace(-.099,.099,94))
    p=grid(x,y,.00125+.00025*np.sin(x*300)*np.cos(y*615)+.016*(np.maximum(0,np.hypot(x,y)-.136)/.017)**2)
    d=np.clip((1.02-80*(x*x+y*y)+.2*np.sin(143*x)*np.cos(63*y))*s.towel/7,0,1)
    # Closed narrow folds at the sheet boundary
    b.add('paper',3101,np.concatenate([p,p[:,::-1]-[0,0,.00045]],1)+PAPER,np.concatenate([mix([.84,.86,.83],[.38,.23,.085],d)]*2,1),21+s.towel*1.6)
    def cup(p,r,h,i,mat,rot):
        prof=[(.0001,-.006),(r*.87,-.006),(r,-.001),(r+.001,h-.002),(r,h),(r-.002,h+.001),(r-.003,h-.002),(r-.003,.001),(.0001,.001)]
        b.add(mat,3200+i,ring(np.zeros(3),prof,54)@rot.T+p,[.59,.74,.76] if mat=='glass' else [.62,.7,.63])
        if i==8:
            t=np.linspace(-pi/2,pi/2,22);x=grid(r-.001+.032*np.cos(t),0,.045+.031*np.sin(t))
            b.add('glass',3208,tube(x,.0048)@rot.T+p,[.6,.75,.8])
    cl=[[.91,.86,.75],[.21,.076,.02],[.58,.345,.043],[.65,.42,.17],[.057,.012,.003],[.55,.054,.009],[.41,.018,.005],[.58,.71,.79]]
    for i,p in enumerate([*CUPS,JUG,REC]):
        r=RADS[i] if i<8 else (.052 if i==8 else .043)
        a=0.
        if i<9:p=s.cpos[i];a=-s.pitch[i]
        rot=tilt(a)
        cup(p,r,.053 if i<8 else .084,i,'glass' if i in (2,8,9) else 'china',rot)
        if i<2:
            # Like the exterior ceramic, the label remains at room temperature.
            # Attach before checking remaining contents so empty returns keep it.
            label=powder_wrappers()[i]
            b.groups['paper'].append(label._replace(points=label.points@rot.T+p))
        v=s.rem[i] if i<8 else s.jugmass.sum() if i==8 else s.waste
        if v<1e-5:continue
        if i<8:
            c=cl[i];mL=v*s.lots[LIQ[i]]['issued']*({'tbsp':15,'tsp':5,'ml':1}[s.lots[LIQ[i]]['unit']])/s.stock[i]
        elif i==8:
            c=np.average(cl[3:],axis=0,weights=s.jugmass)
            c=mix(c,[.30,.034,.003],1-np.exp(-s.mixwork*28));mL=v*.93
        else:c=[.32,.18,.022];mL=v/.92
        rp=r-.0034;h=mL*1e-6/(pi*rp*rp)
        pts=ring(np.zeros(3),[(rp,.001),(rp,.0018+h)]+[(rr,.001+h+(.004*(1-rr/rp) if i<2 else .0003*sin(rr*300+s.clock*14)*min(s.whisk*10,1))) for rr in np.linspace(rp-.0008,.0002,20)])
        if i<2:pts[:,:,2]+=random(pts.shape[:2],i)*.00055
        if abs(a)>.1:
            x,y,z=pour.cross_section(rp,.053 if i<8 else .084,-a,mL*1e-6)
            if len(x)>=2:
                f=np.linspace(-1,1,16)[None,:]
                roof=grid(x[:,None],y[:,None]*f,.001+z[:,None])
                floor=roof[:,::-1].copy();floor[:,:,2]=.001
                pts=np.concatenate((roof,floor),axis=1)
        # 3309 is the coating bed even after oil is decanted.
        b.add('powder' if i<2 else 'wet',3300+i if i<9 else 3310,pts@rot.T+p,c,s.jug if i<9 else s.wok-6)
def coating_bed(s,b):
    if s.powder.sum()>.001:
        # The same loose layer is the compressive pad in contact.cpp.
        t=circle(80)
        rim=np.stack((np.cos(t),np.sin(t)),1)
        rim=tumble.PAD*rim/np.max(np.abs(rim),axis=1,keepdims=True)
        z=tumble.bed(s)
        f=np.r_[1.,np.linspace(1,.001,30)][:,None]
        top=z*(1+.085*random((len(f),len(t)),3601));top[0]=0
        pts=grid(rim[:,0]*f,rim[:,1]*f,top)+MIX
        colour=mix([.89,.83,.75],[.16,.05,.012],min(.87,1.5*s.powder[1]/s.powder.sum()))
        b.add('powder',3309,pts,colour*(1+.19*random(top.shape,685)[...,None]))

@lru_cache(None)
def nest(j):
    # Short, individually wound egg noodles. Each has its own open ends,
    # undulations, bend radius, eccentricity and depth within the portion.
    ts=[];co=[];rng=np.random.default_rng(9137+j);rnd=rng.uniform
    # Smaller meanders curl back across the nest. Randomized centre,
    # phase and tightness break up the large perimeter loops.
    for k in range(141):
        f=np.linspace(0,1,102)
        phase=rnd(0,2*pi,8)
        drift=rnd(.022,.060)
        u=phase[0]+f*rnd(4.4,8.8)
        twist=phase[1]+u*rnd(2.25,4.7)
        curl=rnd(.004,.014)*(1+.39*np.sin(2*u+phase[4]))
        x=drift*np.cos(u)+curl*np.cos(twist)+.003*np.sin(6*u+phase[7])
        y=drift*rnd(.35,.91)*np.sin(u)+curl*np.sin(twist)+.002*np.cos(5*u+phase[3])
        x+=rnd(.016,.064)
        spin=phase[5]
        x,y=x*cos(spin)-y*sin(spin),x*sin(spin)+y*cos(spin)
        radius=np.hypot(x,y)
        edge=.090+.0014*np.cos(5*np.arctan2(y,x)+j)
        scale=1-.94*np.logaddexp(0,(radius-edge)*330)/(330*np.maximum(.006,radius))
        x*=scale;y*=scale
        rho=np.minimum(1,np.hypot(x,y)/.093)
        layer=np.clip((k+.5)/141+.104*np.cos(1.8*u+phase[6])+.067*np.sin(twist+phase[7]),0,1)
        # Local contact height matches the loaded noodle crown.
        z=-.01591+(.03182-.016*rho**3)*layer
        z+=.00115*layer*np.sin(twist*1.22+phase[2])
        rad=rnd(.00097,.00117)*(1+.052*np.cos(4*u+phase[1]))
        ts.append(tube(grid(x,y,z),rad,8))
        co.append(np.array([.97,.704,.217])*rnd(.83,1.09)*(1+.045*np.sin(2*u+phase[3]))[:,None,None])
    return ts,co

def curl(b,s,i,uid,base,ra,tc,r,h):
    # A released scallion hoop springs open from its slit. Swept skin
    # and pith have separate inner/outer faces and two bevelled cut ends.
    open_=1-s.roll[i]
    u=np.linspace(0,1,38)
    span=2*pi-open_*(.45+3.42*(.5+.5*sin(i*7.2)))
    a=span*u
    radius=r*(1+.09*np.sin(3*a+i)+open_*(.33*u+.19*np.cos(a+i)+.27*np.sin(i)))
    width=r*(.108+.032*np.sin(2*a+i))
    thin=h*(1-open_*(.22+.105*sin(i)))
    strip=np.array([[-.86,-1],[.86,-1],[1,-.83],[1,.83],[.86,1],[-.86,1],[-1,.83],[-1,-.83]])
    dz=open_*(h-thin)*np.sin(a*(1.19+.15*cos(i))+i)
    rad=radius[:,None]+width[:,None]*strip[:,0]
    xyz=grid(rad*np.cos(a[:,None]),rad*np.sin(a[:,None]),dz[:,None]+thin*strip[:,1])
    outer=[.028+.029*(i%4),.26+.065*(i%5),.012+.012*(i%3)]
    tint=mix(outer,[.296,.537,.061],[.62,.54,.025,.015,.71,.9,.42,.36])
    col=tint[None,:,:]*(.97+.095*np.sin(a*3+i))[:,None,None]
    # The green blade flattens and buckles toward its cut edges.
    xyz[:,:,0]*=1+open_*.29*cos(1.51*i)
    xyz[:,:,1]*=1-open_*.26*cos(1.51*i)
    xyz[:,:,0]+=.0013*open_*strip[:,1]*np.sin(1.6*a[:,None]+i)
    xyz[:,:,1]+=.0014*open_*strip[:,1]*np.cos(1.6*a[:,None]+i)
    b.add('leaf',uid,xyz@ra.T+base,col,tc)

def edibles(s,b,selection):
    for i in selection:
        a=s.A[i];n=s.nodes[i]
        kind=s.kind[i];r,h=a[7:9];psi=a[2];sc=a[12]
        z=n[:,2];base=np.r_[a[:2],z.mean()]
        ra=rotation(psi)
        uid=10*(i+1)
        T=s.T[i];tc=T.mean()
        if kind==NEST:
            curves,colors=nest(i)
            for pts,c in zip(curves,colors):
                b.add('noodle',uid,pts@ra.T+base,c,tc)
            continue
        if kind==CRACK:
            v=np.linspace(.005,1,22)[:,None];t=circle(62)
            rad=v*(1+.079*np.sin(5*t+i)+.048*np.cos(t*3-i)+.026*np.sin(t*9+i))
            Z=-.00325+.009*v**2+.0035*np.cos(t*2+i)*v+.0019*np.sin(6*t+i)*v**2+random(rad.shape,i)*.00047
            pts=grid(.030*rad*np.cos(t),.023*rad*np.sin(t),Z)
            pts=np.concatenate([pts-[0,0,.0013],pts[::-1]+[0,0,.0017]])
            b.add('cracker',uid,pts@ra.T+base,np.array([.88,.76,.57])*(1+random(pts.shape[:2],i+405)[...,None]*.126),tc)
            continue
        roll=s.roll[i]*pi/2
        if kind in (HOT,WHITE,GREEN):
            r=r*sc
            if kind==GREEN and s.free[i]:
                base[2]+=(r-h)*sin(roll)
                curl(b,s,i,uid,base,ra@tilt(roll),tc,r,h)
                continue
            f=.52 if kind==WHITE else (.836 if kind==GREEN else .733)
            profile=[(r*f,-h*.94),(r*.94,-h),(r,-h*.91),(r,.83*h),(r*.955,h),(r*f,h*.96),(r*f*.93,h*.84),(r*f*.92,-h*.87),(r*f,-h*.94)]
            pts=ring(np.zeros(3),profile,26)
            t=circle(26)
            pts[:,:,:2]*=(1+.052*np.sin(3*t+i*.8)+.031*np.cos(5*t+i))[None,:,None]
            pts[:,:,2]+=.11*(1-s.roll[i])*pts[:,:,1]
            if kind==HOT:outer=[.69,.013,.004];inner=[1.,.19,.038]
            elif kind==WHITE:outer=[.64,.78,.29];inner=[.86,.89,.60]
            else:outer=[.027+.033*(i%4),.24+.064*(i%5),.012];inner=[.34,.62,.083]
            col=np.tile(outer,(*pts.shape[:2],1)).astype(float);col[[0,1,4,5,6,7,8]]=inner
            if kind==WHITE:
                cfilm=min(.86,s.glaze[i].sum()/(.14*s.m0[i]))
                col=mix(col,[.417,.158,.036],cfilm)
            if not s.free[i]:base[2]=BOARD[2]+r
            else:base[2]+=(r-h)*sin(roll)
            rot=ra@tilt(roll)
            b.add('skin',uid,pts@rot.T+base,col*(1-.19*s.soft[i].mean()),tc,False)
            if kind==HOT and i%3!=0:
                b.add('flesh',uid+1,ball([r*f*.83,0,0],[.00145,.0019,.00087],10)@rot.T+base,[.94,.72,.31],tc)
            continue
        if kind==GAR:
            pts=ball([0,0,0],[.014+.004*s.crush,.009,h],20)
            pts[:,:,1]*=1+20*pts[:,:,0];pts[:,:,2]*=1+random(pts.shape[:2],i)*s.crush*.29
            if not s.free[i]:base[2]=BOARD[2]+h
            b.add('flesh',uid,pts@ra.T+base,[.84,.685,.32],tc)
            continue
        # The same nodes supply bend, contact footprint, local skin heat and coating.
        u=np.linspace(-1,1,73 if kind==BEEF else 31);m=len(u)
        phi=circle(24 if kind==BEEF else 14)
        x,y,Z=[np.interp(u,U,n[:,k]) for k in (0,1,2)]
        def field(v):return np.interp(u,[-1,0,1],v)[:,None]
        def sp(x,e):return np.sign(x)*np.abs(x)**e
        P=phi[None,:];t=u[:,None]
        if kind==PEP:
            Y=.98*r*sc*sp(np.cos(P),.6)*(1+.06*np.sin(5*t+i))
            H=h*sp(np.sin(P),.6)*(.965+.031*np.sin(t*12))
            c=mix([.63,.019,.003],[.93,.133,.011],.48+.46*np.sin(P)+.04*np.sin(t*8+i))
            c=c*(1-.2*s.soft[i].mean())
            wet=np.clip(s.glaze[i].sum()/(.2*s.m0[i]),0,1)
            c=mix(c,[.39,.044,.002],wet*(.46+.31*np.cos(12*t+i+P)))
            Y*=1+.08*wet*np.sin(t*21+P+i)
            mat='skin'
        else:
            Y=r*.91*sp(np.cos(P),.43)*(1+.04*np.sin(t*15+i))
            H=h*.95*sp(np.sin(P),.43)
            mat='flesh';c=mix([.77,.51,.107],[.4,.123,.024],min(.84,s.glaze[i].sum()/(.12*s.m0[i])))
        curve=grid(x*sc,y*sc,Z)
        d=unit(np.gradient(curve[:,:2],axis=0))
        cross=grid(-d[:,1],d[:,0],0)
        if kind==PEP and roll:
            # Material coordinates roll with the crescent cut from the shell.
            center=.0433
            if not s.free[i]:Z=np.zeros_like(Z)+BOARD[2]+h
            else:Z=Z.copy()
            Y,H=(y[:,None]*sc+Y)*cos(roll)-H*sin(roll),(y[:,None]*sc+Y)*sin(roll)+H*cos(roll)+sin(roll)*(center-h)
            pts=grid(x[:,None]*sc,Y,Z[:,None]+H)
        else:
            pts=curve[:,None,:]+cross[:,None,:]*Y[...,None]+grid(0,0,H)
        pts=pts@ra.T+np.r_[a[:2],0]
        b.add(mat,uid,pts,c,field(T))

@lru_cache(None)
def cloud():
    return np.random.default_rng(110).uniform([.17,0,2.],[.96,2*pi,8.],(155,3))
@lru_cache(None)
def shell(n):return ball([0,0,0],1.,n)

@lru_cache(None)
def pore_sites(shape):
    # Fixed sites on both banks of each ribbon. This generator never
    # advances a controller, solver, steam-packet or audio RNG.
    return np.random.default_rng(9031).uniform(size=(*shape,2,4))

def fringe(s,b,c,T,rad,level):
    from .arrays import bundle
    # Lifetime and cap size vary with the vapour actually emitted at
    # this oil contact. Dry stations cannot nucleate a bubble.
    data=pore_sites(s.edge_vapour.shape)
    strength=np.minimum(1.,np.sqrt(s.edge_vapour*7600))
    i,j,side=np.nonzero(data[:,:,:,0]<strength[:,:,None])
    if not len(i):return
    ids,m=np.unique(i,return_inverse=True)
    line=s.world(ids)
    tangent=line[m,np.minimum(j+1,12)]-line[m,np.maximum(j-1,0)]
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normal=(side*2-1)[:,None]*tangent[:,::-1]*[-1,1]
    phase,along,size=data[i,j,side,1:].T
    age=(phase+s.clock*(3.1+3.7*size))%1.
    rr=(.00029+.00093*age)*(.67+.33*size)
    off=s.A[i,7]*s.A[i,12]+.00025+rr*.79
    xy=line[m,j]+normal*off[:,None]+tangent*((along-.5)*.004)[:,None]
    inside=np.linalg.norm(xy-W[:2],axis=1)+rr<rad
    if not inside.any():return
    rr=rr[inside]
    q=np.column_stack([xy[inside],W[2]+level+rr*.14])
    v=q[:,None,None,:]+grid(rr,rr,rr*.81)[:,None,None,:]*shell(7)
    bundle(b,'bubble',[3410]*len(q),v,c*2.6,np.full(len(q),T))

@lru_cache(1)
def mist_samples():
    # Local quadrature of the optical density of each gas packet. This
    # stream is private to the surface builder, unrelated to evaporation.
    rng=np.random.default_rng(903111)
    return rng.uniform(size=(251,24,5))

def steam(s,b):
    # Kernel centres, lifetime and cooling are the physical gas state.
    # One packet is a cloud, not a large drop with a specular boundary.
    p,age,temp=map(np.asarray,zip(*s.gas))
    birth=s.tick-np.rint(20*age).astype(int)
    order=np.arange(len(birth))
    seq=order-np.maximum.accumulate(np.where(np.r_[True,birth[1:]!=birth[:-1]],order,0))
    table=mist_samples()
    radial,az,z,orient,size=np.moveaxis(table[(birth*7+seq)%len(table)],-1,0)
    t=age[:,None]
    radius=(.0019+.007*t)*np.sqrt(radial)
    angle=2*pi*az+t*(1.6+az)
    # The same scatterers drift with their parent for its entire life.
    centre=p[:,None,:]+grid(radius*np.cos(angle),radius*np.sin(angle),
                             (z-.5)*(.006+.018*t))
    # Open diffuse flecks, at most 0.28 mm wide and 0.66 mm long.
    # Condensation fades as the measured packet cools and disperses.
    fade=np.sqrt(np.clip((temp[:,None]-22.)/44.,0.,1.)*(1.-.96*np.clip(t,0.,1.)))
    r=(.000065+.000075*size)*fade
    a=2*pi*orient+.45*t
    side=grid(r*np.cos(a),r*np.sin(a),0)
    bias=grid(-.55*r*np.sin(a),.55*r*np.cos(a),2.2*r)
    pts=np.stack((centre-side-bias,centre+side-bias,centre+bias),axis=2).reshape(-1,3)
    index=np.arange(len(pts),dtype='i').reshape(-1,3)
    rgb=np.broadcast_to([.77,.79,.79],pts.shape)
    b.groups['steam'].append(Surface(pts,index,rgb,np.repeat(temp,3*table.shape[1]),
                                       np.full(len(index),3600,'i')))

def fluid(s,b):
    from .arrays import bundle
    v=s.oil/.92+s.panmass.sum()*.92
    if v>.02:
        frac=s.panmass.sum()/(s.panmass.sum()+s.oil)
        T=s.wok*(1-frac)+s.sauceT*frac
        rad,level=s.bath
        # Centred free surface retreats towards the low lip under tilt.
        alpha=sin(s.tilt);cap=rad*(1-.66*alpha)
        r=np.linspace(.0002,cap,27)[:,None];a=circle(92)
        x=r*np.cos(a)+.138*alpha;y=r*np.sin(a)
        z=level*(1+.012*np.sin(a*6+r*180+s.clock*21))+np.maximum(0,np.hypot(x,y)-.131)**2*64.01
        z[-1]+=.00067
        p=W+grid(x,y,z)
        o=pour.pivot(W)
        p=(p-o)@tilt(s.tilt).T+o
        c=mix([.19,.109,.019],[.282,.026,.003],frac)
        b.add('oil' if frac<.3 else 'wet',3400,p,c,T+(r/rad-.5)*2.3,False)
        if frac<.3 and s.tilt<.05 and s.edge_vapour.any():
            fringe(s,b,c,T,rad,level)
        elif s.acousticSteam>.002 and s.tilt<.05:
            n=min(155,int(24+s.acousticSteam*250))
            u,phi,rate=cloud()[:n].T
            t=(s.clock*rate+np.arange(n)*.87)%1
            q=W+grid(rad*u*np.cos(phi),rad*u*np.sin(phi),level+.0003)
            rr=(.00048+.002*t)*min(1,s.acousticSteam*12)
            v=q[:,None,None,:]+grid(rr,rr,rr*1.4)[:,None,None,:]*shell(8)
            bundle(b,'bubble',[3410]*n,v,c*2.6,np.full(n,T))
    # Join consecutive material parcels, from the same substep emission
    # positions as the balance. Co-flowing jug constituents share one jet.
    streams=defaultdict(dict)
    for i,p,vel,m,T,t,end,seq,target,rad in s.flow:
        key=min(10,i)
        if t not in streams[key]:streams[key][t]=[p,vel,0.,T,seq]
        streams[key][t][2]+=m
    for i,packets in streams.items():
        c=[[.92,.83,.68],[.17,.068,.012],[.59,.323,.03],[.48,.26,.045],[.046,.009,.001],[.61,.04,.005],[.34,.019,.001],[.73,.82,.84],[.4,.036,.001],[.22,.11,.01],[.31,.033,.005]][i]
        path=[];radii=[]
        for age,(p,v,m,T,seq) in sorted(packets.items()):
            if i<2:
                rng=np.random.default_rng(438+seq)
                for delta in rng.normal(0,.0007+age*.037,(6,3)):
                    r=(m*1.e-6/(6*4.19))**(1/3)
                    b.add('powder',3500+i,ball(p+delta,[r,r,r*1.24],8),c,T)
            else:
                rho=.92 if i in (2,9) else 1.07
                path.append(p);radii.append(np.sqrt(240*m*1.e-6/(rho*pi*max(.19,np.linalg.norm(v)))))
        if len(path)>1:
            b.add('wet',3500+i,tube(path,np.array(radii),14),c,T)
        elif path:b.add('wet',3500+i,ball(path[0],radii[0]),c,T)
    if s.gas:steam(s,b)

def tubes(path,r,n):
    t=unit(np.gradient(path,axis=1))
    ref=np.where((np.max(abs(t[:,:,2]),axis=1)<.975)[:,None,None],[0.,0.,1.],[0.,1.,0.])
    a=unit(np.cross(t,ref));b=np.cross(t,a)
    phi=circle(n)
    return path[:,:,None,:]+np.asarray(r)[...,None,None]*(a[:,:,None,:]*np.cos(phi)[:,None]+b[:,:,None,:]*np.sin(phi)[:,None])

def tools(s,b):
    from .arrays import bundle
    if not s.tool:return
    kind,p,w=s.tool
    metal=[.55,.54,.51];wood=[.19,.062,.016]
    code=3700+['knife','flat','chopsticks','whisk','tongs','spoon','serve','nest','paddle'].index(kind)
    T=s.fork_T if s.fork else 21.
    def add(mat,v,c):b.add(mat,code,v,c,T)
    def bank(v):bundle(b,'steel',[code]*len(v),v,metal,np.full(len(v),T))
    if s.folding is not None:
        rows=s.folding[0]
        if s.A[rows,18].any():
            # Bounded, distributed folding fixture. Each prong is
            # seated directly under the corresponding contact section.
            roots=s.world(rows)[:,6]
            hub=np.r_[roots.mean(0),s.nodes[rows,:,2].max()+.125]
            tip=np.column_stack((roots,s.nodes[rows,6,2]-s.A[rows,8]-.00065))
            paths=np.stack((tip,tip+[.006,0,0],tip+[.008,0,.045],np.broadcast_to(hub,tip.shape)),1)
            bank(tubes(paths,.00065,6))
            add('black',rod(hub,hub+[.12,.02,.118],.01),[.04,.025,.02])
    if s.jaws is not None:
        rows,grip=s.jaws
        hub=p+[0,0,.138]
        tips=np.column_stack((s.world(rows)[:,6],s.nodes[rows,6,2]))
        half=s.A[rows,7]+(.0005 if grip else .002)
        pads=(tips[:,None,:]+grid(half[:,None]*[-1,1],0.,0. if grip else .021)).reshape(-1,3)
        links=tubes(np.stack((pads,pads+[0,0,.036],np.broadcast_to(hub,pads.shape)),1),
                    np.array([.00072,.00097,.0016]),8)
        jaws=tubes(np.linspace(pads-[0,.005,0],pads+[0,.005,0],4,axis=1),
                   .001*np.array([.82,1.,1.,.82]),12)
        for link,jaw in zip(links,jaws,strict=True):
            add('steel',link,metal)
            add('steel',jaw,metal)
        add('black',rod(hub,hub+[.094,-.076,.081],.012),[.024,.014,.009])
        return
    if kind in ('knife','flat'):
        prof=np.array([[-.00019,0],[.00019,0],[.0014,.013],[.0016,.045],[-.0016,.045],[-.0014,.013]])
        y=np.linspace(-.120,.119,24)[:,None]
        x,z=prof.T
        blade=grid(x,y,z)
        if kind=='flat':blade=blade@tilt(pi/2).T+[-.022,0,.0017]
        add('steel',blade+p,metal)
        add('black',tube(p+np.array([[0,-.105,.034],[0,-.118,.035],[0,-.186,.038],[0,-.233,.036]]),np.array([.008,.014,.013,.009])),[.015,.015,.013])
        for y0 in (-.135,-.192):add('steel',ball(p+[0,y0,.036],[.014,.0026,.0026]),metal)
    elif kind=='chopsticks':
        for side in [-1,1]:
            add('wood',tube(p+np.array([[0,side*.007,0],[.017,side*.0076,.014],[.142,side*.018,.125],[.188,side*.023,.163]]),np.array([.0019,.0022,.0034,.0036])),wood)
    elif kind=='whisk':
        for k in range(6):
            t=np.linspace(-pi,pi,36)
            curve=grid(.021*np.sin(t)*cos(k*pi/6)+.017*(1-np.cos(t)),.021*np.sin(t)*sin(k*pi/6),.048*(1-np.cos(t)))
            add('steel',tube(p+curve,.00083,7),metal)
        add('steel',rod(p+[.033,0,.095],p+[.083,0,.237],.012),metal)
    elif kind=='tongs':
        for side in (-1,1):
            d=np.array([w*side,0,0]);end=p+[.11,-.12,.204]
            add('steel',tube([p+d,p+d+[0,-.008,.026],p+d+[.028,-.038,.073],end],np.array([.004,.009,.006,.007])),metal)
            add('steel',ball(p+d,[.005,.021,.015]),metal)
        add('black',ball(end,[.014,.014,.014]),[.019,.018,.017])
    elif kind=='paddle':
        add('silicone',tube([p+np.array(v) for v in ([0,0,-.003],[.01,-.006,.009],[.043,-.016,.067],[.052,-.018,.078])],np.array([.018,.025,.019,.009]))*[.38,1,1]+p*[.62,0,0],[.222,.028,.256])
        add('silicone',rod(p+[.019,-.017,.059],p+[.15,-.063,.26],.009),[.153,.012,.188])
    else:
        # Same tine extent, tip plane, insertion and pitch as contact.cpp.
        fork=s.fork
        d=fork.direction
        y=d*fork.half_y
        a=fork.half_x
        root=p+[0,y,.0023]
        if fork.open>.0001:
            xs=np.unique(np.clip(np.arange(-np.ceil(a/PITCH),np.ceil(a/PITCH)+1)*PITCH,-a,a))
            reach=2*y*fork.open
            line=grid(xs[:,None],[y,y-reach*.19,y-reach*.92,y-reach],-WIRE)
            bank(tubes(p+line,WIRE*np.array([1.,1.,1.,.6]),8))
        add('steel',rod(root+[-a,0,0],root+[a,0,0],.003),metal)
        bent=root+np.array([[0,0,0],[0,.003*d,.019],[.002,.021*d,.075],[.021,.065*d,.122],[.072,.129*d,.19]])
        add('steel',tube(bent,np.array([.006,.005,.005,.006,.009])),metal)
        add('black',rod(bent[-2],bent[-1]+[.013,.019*d,.022],.011),[.033,.028,.023])
def meat(s,worker=None):
    b=Batch()
    from .ribbon import add
    add(s,b,worker)
    return b.merge()

def nests(s):
    from .arrays import noodles
    ids=np.flatnonzero(s.noodle)
    key=(s.A[ids,:3].tobytes(),s.nodes[ids,:,2].tobytes(),s.T[ids].tobytes())
    if getattr(s,'nest_key',None)!=key:
        s.nest_parts=noodles(s,ids)
        s.nest_key=key
    return s.nest_parts

def make(s,parallel=None):
    b=Batch()
    from .arrays import veg
    # Reuse fixed dishes and vessels only with identical state. Wok and
    # discarded oil are separate thermal fields even with a stationary pan.
    key=(s.tilt,s.towel,s.cpos.tobytes(),s.pitch.tobytes(),s.rem.tobytes(),
         s.jugmass.tobytes(),s.jug,s.mixwork,s.waste,s.whisk,s.clock if s.whisk else 0)
    if getattr(s,'station_key',None)!=key:
        temp=Batch()
        station(s,temp)
        s.station_parts=temp.merge()
        s.station_key=key
    fixed=s.station_parts.copy()
    # Contact with the powder changes the pad, not the other vessels.
    pad_key=s.powder.tobytes()
    if getattr(s,'pad_key',None)!=pad_key:
        bed=Batch()
        coating_bed(s,bed)
        s.bed_parts=bed.merge()
        s.pad_key=pad_key
    for name,part in s.bed_parts.items():
        if name in fixed:
            chunk=Batch()
            chunk.groups[name]=[fixed[name],part]
            part=chunk.merge()[name]
        fixed[name]=part
    for name,T in [('iron',s.wok),('black',s.wok*.16+18),('steel',s.wok*.54+9)]:
        part=fixed[name]
        fixed[name]=part._replace(degrees=np.full_like(part.degrees,T))
    if 'wet' in fixed and s.waste>=1e-5:
        part=fixed['wet']
        # The catch vessel is always the last fluid in station().
        fields=part.degrees.copy()
        fields[-22*64:]=s.wok-6
        fixed['wet']=part._replace(degrees=fields)
    if not hasattr(s,'mesh_cache'):s.mesh_cache={}
    # Cache only exact geometric and material inputs. Motion, thermal or
    # material changes invalidate the corresponding edible collection.
    groups={}
    for kind,mask in enumerate((s.veg,s.noodle,s.cracker)):
        if kind==1:continue
        ids=np.flatnonzero(mask)
        key=(s.A[ids,:3].tobytes(),s.A[ids,7:9].tobytes(),s.A[ids,12].tobytes(),
             s.nodes[ids,:,:3].tobytes(),s.roll[ids].tobytes(),s.T[ids].tobytes(),s.free[ids].tobytes(),
             s.glaze[ids].tobytes(),s.soft[ids].tobytes(),s.crush if kind==0 else 0.)
        if kind not in s.mesh_cache or s.mesh_cache[kind][0]!=key:
            if kind==0:data=veg(s)
            else:
                extra=Batch()
                edibles(s,extra,ids)
                data=extra.merge()
            s.mesh_cache[kind]=(key,data)
    fluid(s,b);tools(s,b)
    # Station and tool classes have distinct material groups from the food.
    other=b.merge()
    if parallel is None:
        dynamic=meat(s)
        pasta=nests(s)
    else:
        dynamic,pasta=(job.result()[0] for job in parallel)
    dynamic.update(other)
    groups.update(s.mesh_cache[0][1])
    groups.update(pasta)
    groups.update(s.mesh_cache[2][1])
    merged=dict(fixed)
    for mat,g in dynamic.items():
        if mat in merged:
            chunk=Batch()
            chunk.groups[mat]=[merged[mat],g]
            g=chunk.merge()[mat]
        merged[mat]=g
    for mat,g in groups.items():
        if mat in merged:
            chunk=Batch()
            chunk.groups[mat]=[g,merged[mat]]
            g=chunk.merge()[mat]
        merged[mat]=g
    return merged
