"""Original metric props and edible accompaniments for 03C4, no source textures."""
import numpy as np
from .anatomy import Mesh,join,triangles
TAU=2*np.pi

def loft(points,col,rough=.32,flip=False):
    p=np.asarray(points)
    return Mesh(p.reshape(-1,3),triangles(*p.shape[:2],flip),np.broadcast_to(col,p.shape).reshape(-1,3),rough)

def tube(path,radius,col,n=9,squash=1,rough=.38,wobble=0):
    path=np.array(path,float)
    tangent=np.gradient(path,axis=0)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    side=np.cross(tangent,[0,0,1] if abs(tangent[0][2])<.88 else [1,0,0])
    side/=np.maximum(np.linalg.norm(side,axis=1)[:,None],1e-9)
    top=np.cross(tangent,side)
    th=np.linspace(0,TAU,n+1)[None,:,None]
    r=np.broadcast_to(radius,len(path))[:,None,None]*(1+wobble*np.sin(5*th+path[:,None,1:2]*320))
    P=path[:,None]+r*(np.cos(th)*side[:,None]+squash*np.sin(th)*top[:,None])
    return loft(P,col,rough,True)

def vessel(kind):
    plate=kind=='plate'
    dish=kind=='dish'
    if dish:
        prof=[(.00003,.00003,0),(.133,.098,0),(.138,.103,.0008),(.142,.107,.0035),(.144,.109,.012),
              (.147,.112,.030),(.149,.114,.033),(.1495,.1145,.035),(.147,.112,.037),(.144,.109,.035),
              (.142,.107,.029),(.137,.102,.009),(.134,.099,.0068),(.129,.094,.006),(.00003,.00003,.006)]
    elif plate:
        prof=[(.00003,.003),(.061,.003),(.067,0),(.072,0),(.075,.003),(.099,.004),(.121,.011),(.13,.016),
              (.131,.018),(.13,.019),(.125,.0175),(.112,.013),(.098,.009),(.086,.007),(.00003,.007)]
    else:
        prof=[(.00002,0),(.025,0),(.03,.003),(.036,.014),(.041,.026),(.041,.029),(.039,.030),(.037,.029),
              (.034,.021),(.027,.012),(.024,.004),(.00002,.004)]
    P=[]
    C=[]
    s=np.linspace(0,TAU,385 if plate else 145)
    for i,row in enumerate(prof):
        x,y,z=row if dish else (row[0],row[0],row[1])
        if dish:
            # Rounded rectangle with tangent flats and distinct curved corners.
            r=min(.017,x*.92,y*.92)
            X=(x-r)*np.clip(6*np.cos(s),-1,1)+r*np.cos(s)
            Y=(y-r)*np.clip(6*np.sin(s),-1,1)+r*np.sin(s)
        else:X=x*np.cos(s);Y=y*np.sin(s)
        flute=(.5+.5*np.cos(88*s)) if plate and 8<i<13 else np.zeros_like(s)
        P.append(np.stack([X,Y,z+flute*.00031],1))
        base=[.91,.89,.84] if dish or plate else [.71,.558,.368]
        if (dish and i==7) or (plate and i==8):base=[.477,.407,.319]
        C.append(np.array(base)*(1-.065*flute[:,None]+.009*np.sin(s[:,None]*29)))
    return loft(P,C,.19,True)

def lemon(i,weight):
    """Wedge swept around its axis. Pulp, membranes, pith and peel meet at common cuts."""
    rng=np.random.default_rng(730+i)
    length=.034+rng.uniform(-.002,.003)
    aperture=1.065+.189*rng.random()
    x=np.linspace(-.9999,.9999,73)
    r=.031*(1-x*x)**.47*(1+.045*np.sin(x*6+2*i))
    # Traverse both exposed radial faces, then rind. Winding about x.
    v=np.linspace(0,1,32)
    a=np.r_[np.zeros(32),np.linspace(.03,aperture-.03,29),np.ones(32)*aperture]
    radii=np.r_[v,np.ones(29),v[::-1]]
    t=a[None,:]
    R=r[:,None]*radii[None,:]
    peel=(radii>=.98)[None,:]
    cells=np.cos(x[:,None]*181+radii[None,:]*17)+np.sin(101*radii[None,:]+x[:,None]*8)
    R+=peel*(.000093*cells)*r[:,None]/.03
    X=x[:,None]*length+np.zeros_like(R)
    # One side rests on flat cut. Internal partitions visible at both angular faces.
    # Sacs radiate from the pith. Membranes fan and divide toward the
    # rind. Relief is zero on the spatially registered bottom support.
    rho=radii[None,:]
    q=x[:,None]
    arc=np.arctan2(q,rho+.37)
    twist=arc+.055*np.sin(6*q+4*rho+i*1.23)+.017*np.sin(13*rho+1.7*i)
    ribs=np.abs(np.sin((6.87+.34*i)*twist+i*.63))
    partition=np.exp(-(ribs/.157)**2)
    cells_across=88*twist+.95*np.sin(22*q+6.2*rho)
    sacs=(.5+.5*np.cos(cells_across))**.78
    sacs*=.68+.32*np.cos(22*rho+6*q+3*np.sin(8*twist))
    inner=.115+.017*np.cos(9*q+i)
    outer=.818+.019*np.cos(8.3*q+.8*i)
    pith=np.minimum(1.,np.maximum(inner-rho,rho-outer)*41+.46)
    pith=np.maximum(0.,pith)
    flesh=(1.-pith)*(1.-partition)
    # Use the measured rest and volume geometry of the original wedge.
    # Optical cell thickness changes over the existing pulp relief.
    pressure=(.000134*cells+rng.normal(0,.000049,R.shape))*((radii[None,:]>.08)&(radii[None,:]<.86))*(t>.98*aperture)
    P=np.stack([X,R*np.cos(t)-.011-pressure*np.sin(t),R*np.sin(t)+pressure*np.cos(t)],2)
    # Approximate wavelength-dependent transmission to the pale pith
    # through juice in the near-surface sacs.
    path=.53+.63*sacs+.147*np.cos(11*q-9*rho)
    transmitted=np.array([.977,.871,.572])*np.exp(-path[:,:,None]*[.044,.325,2.48])
    color=transmitted*flesh[:,:,None]+np.array([.970,.864,.592])*(1-flesh[:,:,None])
    color=np.where(peel[:,:,None],np.array([.962,.449,.014]),color)
    pigment=1+.045*cells[:,:,None]+rng.normal(0,.044,(*X.shape,1))
    rough=np.where(peel,.28,np.where(flesh>.43,.137-.058*sacs,.339))
    m=loft(P,np.clip(color*pigment,.003,1),rough.ravel(),True)
    m.xyz*=(weight/(970*abs(m.volume)))**(1/3)
    return m

def broccoli(i):
    rng=np.random.default_rng(61048+i)
    pieces=[]
    for stem in range(4):
        # A fan of unequal lengths. One inner spear crosses above an adjacent
        # spear in the pile. Alternate axils diverge from different stem nodes.
        a=(stem-1.5)
        elevated=stem==(i%2+1)
        start_x=a*.0115+rng.uniform(-.003,.003)
        end_x=a*.0152+rng.uniform(-.003,.003)
        start_y=-.052+rng.uniform(-.024,.014)
        end_y=.026+rng.uniform(-.016,.016)
        t=np.linspace(0,1,29)
        arch=np.sin(np.pi*t)
        bend=(.005+.003*np.cos(3*i+stem))*np.sign(np.cos(stem*2.6+i))
        x=start_x+(end_x-start_x)*(t*t*(3.-2.*t))+bend*arch+(.0033*np.sin(5.*t+stem+i))*arch
        y=start_y+(end_y-start_y)*t+.0042*np.sin(3.12*t+.4*stem)
        z=.0053+.0019*(a+.32)**2*arch+.007*t**2+.0016*np.cos(5.2*t+stem+i)
        if elevated:z+=.0108+.0031*arch
        path=np.stack([x,y,z],1)
        radius=rng.uniform(.00394,.00512)*(1-.49*t+.08*np.sin(13*t+stem)-.049*np.sin(9*t))
        col=np.array([.048,.236,.022])*rng.uniform(.77,1.16)
        theta=np.linspace(0,TAU,19)
        pigment=col*(1+.19*(1-t[:,None,None])+.13*np.sin(6*theta[None,:,None]+3.5*t[:,None,None]))
        pieces.append(tube(path,radius,pigment,18,.93,.174,.075))
        # Medulla, cortex and thin cut perimeter meet at the basal sawn face.
        e=path[1]-path[0]
        e/=np.linalg.norm(e)
        right=np.cross(e,[0.,0.,1.])
        right/=np.linalg.norm(right)
        up=np.cross(e,right)
        raw=np.array([.001,.41,.72,.94,1.])[:,None,None]
        rad=radius[0]*(1+.075*np.sin(5*theta+path[0,1]*320))
        base=path[0]+raw*rad[None,:,None]*(np.cos(theta)[:,None]*right+.93*np.sin(theta)[:,None]*up)
        rind=np.array([[.275,.433,.069],[.197,.39,.053],[.131,.314,.021],[.065,.226,.017],col])[:,None,:]
        pieces.append(loft(base,rind,.278))
        # Splayed alternate axillary branches, with tapered buds continuous from the pedicels.
        for k in range(6):
            node=(16,20,22,24,26,28)[k]
            origin=path[node]
            azim=2.39996*k+stem*.76+i
            radial=rng.uniform(.0098,.0162)
            lateral=radial*np.cos(azim)
            rise=.0065*np.sin(azim)+rng.uniform(.002,.006)
            # The side shoots turn outward early and the terminal curd rises.
            delta=rng.uniform(.014,.025)+.003*k
            dest=origin+[lateral,delta,rise]
            if k>=4:dest[0]-=.22*lateral
            q=np.linspace(0,1,13)
            branch=origin+(dest-origin)*q[:,None]
            branch[:,0]+=.0028*np.sin(q*np.pi)*np.cos(azim)
            branch[:,2]+=.0021*np.sin(q*np.pi)
            pieces.append(tube(branch,.0025-.0012*q,col*[.86,.87,.91],11,rough=.211,wobble=.11))
            # Alternating side leaves with a central pale vein hugging the joint.
            if k%2==0:
                blade=np.linspace(-1,1,9)[None]
                w=np.sin(np.pi*q[:,None])**.86
                dr=.0031*w*blade*(1+.15*np.sin(q[:,None]*17+blade))
                leaf=np.stack([branch[:,None,0]+np.sign(lateral)*q[:,None]*.003+dr,
                    branch[:,None,1]+.0006*w*blade,branch[:,None,2]+.0021*w*(1-blade**2)+.0016*q[:,None]],2)
                tint=col[None,None,:]*np.array([.65,.73,.56])*(1+.42*np.exp(-blade[:,:,None]**2*12))
                pieces.append(loft(leaf,tint,.206,True))
            # A swollen inflorescence under the buds stops the stalk showing through.
            axis=branch[-1]-branch[-3]
            axis[2]+=.0024
            axis/=np.linalg.norm(axis)
            globe=dest+np.array([-.4,.03,.23,.49,.72,.9,1.04])[:,None]*(.0094*axis)
            hue=col*np.array([.53,.63,.58])*rng.uniform(.73,1.17)
            dome=tube(globe,[.0015,.0044,.0068,.0073,.0067,.0042,.00025],hue,14,.93,.213,.17)
            pieces.append(dome)
            # Dense closed lobes on a shared green head. A ridged, dark base
            # grades to fine pin tips on a slightly paler sun-facing shoulder.
            lateral=np.cross(axis,[0.,0.,1.])
            lateral/=np.linalg.norm(lateral)
            elevation=np.cross(lateral,axis)
            for bud in range(31):
                b=2.39996*bud+azim
                cosine=(bud+.39)/31
                radial=np.sqrt(1-cosine**2)
                ray=cosine*axis+radial*(lateral*np.cos(b)+elevation*np.sin(b))
                width=rng.uniform(.00106,.00186)
                center=dest+axis*.0033+ray*rng.uniform(.0057,.0077)
                t2=np.array([-1.54,-.61,.02,.45,.76,.94])
                stemlet=center+width*t2[:,None]*ray
                bud_radius=width*np.array([.54,.88,1.,.82,.52,.032])
                dark=hue*np.array([.86,.92,.92])*rng.uniform(.62,1.37)
                bud_col=np.array([hue*.82,dark*.84,dark,dark*1.16,dark*1.42,dark*1.58])[:,None,:]
                pieces.append(tube(stemlet,bud_radius,bud_col,7,.82,rng.uniform(.14,.289),.152))
        for leaf in range(1+int(rng.integers(2))):
            h=int(rng.integers(7,19))
            rr=np.linspace(0,1,17)[:,None]
            zz=np.linspace(-1,1,9)[None,:]
            fan=rng.choice([-1,1])*rng.uniform(.003,.011)
            width=rng.uniform(.003,.0085)*np.sin(rr*np.pi)**.73
            side=width*zz*(1+.142*np.sin(24*rr+zz*4+stem))
            X=path[h,0]+rr*fan+side
            Y=path[h,1]+rr*rng.uniform(.024,.056)+.0021*zz*np.sin(rr*np.pi)
            Z=path[h,2]+rr*.008+width*(1-zz**2)*.44+.0014*np.sin(rr*7+zz*3)
            coli=np.array([.022,.111,.009])*(1+.35*np.exp(-zz[:,:,None]**2*32)+.18*np.sin(17*rr[:,:,None]+zz[:,:,None]))
            pieces.append(loft(np.stack([X,Y,Z],2),coli,.223,True))
    return join(pieces)

def herbs(i):
    rng=np.random.default_rng(9127+i)
    pieces=[]
    for j in range(5):
        q=np.linspace(0,1,14)
        end=rng.uniform(.021,.037)
        path=np.stack([(.0103*(j-2)+rng.uniform(-.004,.004))*q+.0036*np.sin(4.7*q+1.35*j+i),
                       (end+.022)*q-.022,
                       .00095+.0024*q+.0036*np.sin(q*3.6+j*.92+i*.45)+j*.0018],1)
        pieces.append(tube(path,.00079-.00048*q,[.087,.278,.019],7,rough=.31))
        for branch in range(3,13):
            t=rng.uniform(.006,.015)
            angle=(branch*.76+i*.35)
            vec=np.array([(-1)**branch*t,.009+.006*np.cos(angle),.002+.004*np.sin(angle)])
            base=path[branch]
            pieces.append(tube([base,base+.52*vec+[0.,0.,.0008],base+vec],[.00039,.00026,.00011],[.048,.205,.014],6))
            for h in range(6):
                origin=base+vec*(h+1)/6
                tip=origin+np.array([(-1)**branch*rng.uniform(-.002,.006),rng.uniform(.002,.008),rng.uniform(-.003,.004)])
                t1=np.linspace(0,1,5)
                P=origin+t1[:,None]*(tip-origin)
                P[:,0]+=.0011*np.sin(t1*3.14)*np.cos(angle)
                P[:,2]+=.0013*np.sin(t1*3.14)
                # A narrow tapering leaflet has a lighter edge and a
                # darker midrib. Leave its separate stem connection intact.
                tint=np.array([.032,.174,.007])*rng.uniform(.72,1.55)
                leaf=tube(P,[.00016,.00027,.00029,.00018,.000012],tint,5,.56,.245)
                light=.72+.45*t1[:,None]+.145*np.sin(np.linspace(0,TAU,6)+angle)
                leaf.rgb=tint*light.reshape(-1,1)
                pieces.append(leaf)
    frond=join(pieces)
    # A gathered sprig bends under its own mass. The supple tips spread down
    # both shoulders of the stalk. Each separate garnish has a distinct arc.
    xx,yy=frond.xyz[:,:2].T
    arc=(.0036+.0007*np.cos(1.334*i))*(1-np.exp(-.82*(xx/.017)**2))
    frond.xyz[:,2]-=arc*(1+.23*np.sin(86*yy+2*i))
    frond.xyz[:,0]*=.787+.037*np.cos(1.51*i)
    return frond

def brush():
    s=np.linspace(0,1,48)
    p=np.stack([s*0,-.096+.142*s,.008+.001*np.sin(5*s)],1)
    r=.0061+.0014*np.cos(s*10)+.008*np.clip((s-.72)*3.7,0,1)
    r[0]=.00012
    wood=np.array([.725,.448,.212])*(1+.062*np.sin(44*s[:,None,None]+3*np.cos(np.linspace(0,7,25))[None,:,None]))
    handle=tube(p,r,wood,24,.65,.407)
    # Sanded flat on the underside of both the paddle and tail grip. A bristle-only
    # contact plane is unstable because the wooden handle carries most of the mass.
    handle.xyz[:,2]=np.maximum(.00212,handle.xyz[:,2]+.024*handle.xyz[:,1])
    tufts=[]
    rng=np.random.default_rng(1238)
    for x in np.linspace(-.013,.013,23):
        for row in range(5):
            z=.0042+.00148*row
            ys=np.linspace(.044,.082+rng.uniform(-.0014,.002),7)
            tuft=np.stack([x*(1+(ys-.044)*2.48)+.00045*np.sin(ys*150+row),ys,z-.0013*((ys-.044)/.038)**2],1)
            tufts.append(tube(tuft,np.linspace(.000725,.00034,7),np.array([.758,.473,.177])*rng.uniform(.8,1.16),6))
    return {'handle':handle,'bristles':join(tufts)}

def steel(knife=False):
    s=np.linspace(0,1,47)
    t=np.interp(s,[0,.024,.057,.135,.53,.72,.866,1],[.00008,.005,.008,.0082,.0056,.004,.008,.0118])
    z=.003+.008*s**3
    color=[.655,.631,.584]
    neck=tube(np.stack([s*0,-.106+.154*s,z],1),t,color,20,.232,.208)
    pieces={'handle':neck}
    if knife:
        blade=tube(np.stack([.003*s,.046+.069*s,.011+.001*s],1),.010*(1-s**7)**.35,color,20,.119,.222)
        pieces['blade']=blade
    else:
        for i in range(4):
            x=(i-1.5)*.006
            y=.046+.046*s
            pieces[f'tine_{i}']=tube(np.stack([x*(1+.037*s),y,.011-.004*np.sin(3*s)],1),.00275*(1-s)**1.18+.00022,color,13,.57,.178)
    return pieces

def cloth():
    x,y=np.meshgrid(np.linspace(-.122,.122,75),np.linspace(-.056,.056,71),indexing='ij')
    z=.004+.0018*np.sin(76*x)+.0014*np.cos(66*y+19*x)+.0027*np.exp(-((y+.043)/.006)**2)
    stripe=(abs(abs(y)-.038)<.0019)|(abs(abs(y)-.046)<.0012)
    rgb=np.where(stripe[:,:,None],[.116,.155,.208],[.816,.792,.716])*(1+.035*np.cos(1451*x[:,:,None]))
    return loft(np.stack([x+.001*np.sin(y*64),y+.0018*np.sin(x*56),z],2),rgb,.817)

def fill_height(kg):
    taper=.375
    h=kg/(910*np.pi*.024**2)
    for _ in range(5):
        h=kg/(910*np.pi*(.024**2+.024*taper*h+(taper*h)**2/3))
    return h

def oil(kg):
    depth=fill_height(kg)
    edge=.024+.375*depth
    r=np.linspace(.000001,edge+.00008,29)[:,None]
    a=np.linspace(0,TAU,105)[None,:]
    z=.004+depth+.00024*(r/edge)**31+.000009*np.sin(a*3+r*240)
    # Meniscus and transmitted light from the real bowl glaze. The two-way
    # optical path shortens as the inner wall slopes up under the liquid.
    path=np.minimum(depth,np.maximum(.00005,depth-(r-.024)/.375))
    tint=np.array([.71,.558,.368])*np.exp(-2*path[:,:,None]*[19.,31.,188.])
    tint=tint*(1+.016*np.sin(5*a+148*r)[:,:,None])
    return loft(np.stack([r*np.cos(a),r*np.sin(a),z],2),tint,.081)

def dry(lot,kg):
    from .granary import supply
    return supply(lot,kg)
