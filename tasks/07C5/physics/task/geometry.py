"""Metric surface meshes from the coupled state, also used for sensor calibration."""
from workflow import *
from vessels import *
from contacts import PAD
from functools import lru_cache

# Split the circumference between the original contact samples. The first
# and last ring of each cut still share their positions with its starch wall.
REFINE=4
SKIN_W=112*REFINE
def refine(field):
    p=field.reshape(-1,112,*field.shape[1:])
    a=np.arange(REFINE).reshape(1,1,REFINE,*([1]*(field.ndim-1)))/REFINE
    return (p[:,:,None]+(np.roll(p,-1,axis=1)-p)[:,:,None]*a).reshape(-1,*field.shape[1:])

@lru_cache(None)
def grid(h,w,wrap=True):
    a=np.arange(h*w).reshape(h,w)[:-1]
    k=np.roll(a,-1,axis=1)
    if not wrap:a,k=a[:,:-1],k[:,:-1]
    return np.stack((a,k,k+w,a+w),axis=-1).reshape(-1,4).astype('i')
def circle(n):
    return np.arange(n)*2*pi/n
def flat(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1).reshape(-1,3)
def rot(z=0,y=0):
    return A([[cos(z)*cos(y),sin(z)*cos(y),-sin(y)],[-sin(z),cos(z),0],[cos(z)*sin(y),sin(z)*sin(y),cos(y)]])
def lathe(rings,rad=(1,1),n=48,power=1):
    q=circle(n)
    c,s=np.cos(q),np.sin(q)
    r,z=A(rings).T[:, :,None]
    return flat(rad[0]*r*np.sign(c)*abs(c)**power,rad[1]*r*np.sign(s)*abs(s)**power,z),grid(len(r),n)
def pod(rad,n=18,m=11):
    t=np.linspace(-pi/2,pi/2,m)
    return lathe(list(zip(np.cos(t),rad[2]*np.sin(t))),rad[:2],n)
def join(parts):
    points=[]; faces=[]; n=0
    for p,f in parts:
        points.append(p);faces.append(f+n);n+=len(p)
    return np.vstack(points),np.vstack(faces)
def beads(c,r,n=9,m=6):
    p,q=pod([1,1,1],n,m)
    return (p[None]*np.asarray(r).reshape(-1,1,3)+c[:,None]).reshape(-1,3),(q[None]+len(p)*np.arange(len(c))[:,None,None]).reshape(-1,4)
def group(p,q,col,T,mat):
    return (np.ascontiguousarray(p,'f'),q,np.broadcast_to(np.asarray(col,'f'),p.shape),
            np.broadcast_to(np.asarray(T,'f'),(len(p),)),mat)

class Peel:
    def __init__(self,f):
        self.f=f
        ends=np.r_[-f.a,f.sites,f.a]
        idx=[];xx=[];ff=[];k=0
        w=112
        for i,(l,r) in enumerate(zip(ends,ends[1:])):
            n=max(9,int((r-l)*2200))
            xx.append(np.linspace(l,r,n));idx.extend([i]*n*w)
            ff.append(grid(n,w)+k);k+=n*w
        self.ids=A(idx)
        self.faces=np.vstack(ff)
        x=np.hstack(xx)[:,None]
        t=circle(w)
        y,z=f.ring(x/f.a,t)
        self.original=flat(x,y,z)
        rng=np.random.default_rng(4470+f.i)
        x,y,z=self.original.T
        a,b,c,d,e=f.p
        self.u=z/f.height
        m=np.sin(346*x+np.cos(y*264+a)*1.4+b)*np.sin(242*z+334*y+c)
        l=np.sin(103*x+85*z+np.sin(155*y+e))
        pepper=np.sin(2060*x+1134*y+np.sin(2178*z+c)*3)
        speck=rng.standard_normal(len(x))
        pits=np.zeros_like(x)
        for j in rng.integers(0,len(x),24):
            rr=((x-x[j])/.00165)**2+((z-z[j])/.00114)**2+((y-y[j])/.00152)**2
            pits+=np.exp(-rr*1.65)+.3*np.exp(-rr*.22)
        # preserve registered field at every bonded interface
        both=A([np.arange(w)+off for off in np.flatnonzero(np.diff(self.ids))+1])
        speck[both]=speck[both-w]
        self.noise=m*.09+l*.052+pepper*.048+speck*.059
        self.pits=pits
        # Steam lifts small domes in the periderm. The heterogeneity is
        # permanent in material coordinates, even across a newly divided face.
        nodule=np.zeros_like(x)
        for j in rng.choice(np.where(self.u>.38)[0],160):
            radius=rng.uniform(.00062,.00174)
            dist=((x-x[j])/(radius*.64))**2+((y-y[j])/radius)**2+((z-z[j])/radius)**2
            nodule+=rng.uniform(.45,1.12)*np.exp(-dist*1.4)
        self.domes=np.minimum(1.4,nodule)
        self.cork=np.clip(.29*pepper+.31*speck+.51*m,-1,1)
        self.folds=np.sin(y*1564+z*1745+np.cos(x*594+e)*1.4)
        self.sites=np.flatnonzero(np.diff(self.ids))+1
        self.order=np.roll(np.arange(w),w//4)
        self.blush=np.clip((x/f.a*(1 if f.i%3 else -1)-.40)*1.5+.2*np.sin(y*142+e)+.17*m,0,1)
        self.stain=(1+self.noise)*np.exp(-pits*1.9-.7*np.maximum(0,speck-1.7))
        self.raw=(A([.56,.354,.128])+A([.052,.044,.021])*sin(c))*(1-self.blush[:,None]*[.16,.58,.42])
        self.edge=np.min(abs(x[:,None]-f.sites),axis=1)
        self.ridge=np.exp(-self.edge/.00065)
        self.sample=rng.choice(np.where(self.u>.87)[0],size=90,replace=False)
        self.rings=self.original[self.sites[:,None]+self.order]
        self.normal=self.original-[0,0,f.z0]
        self.normal/=np.maximum(np.linalg.norm(self.normal,axis=1,keepdims=True),1.e-8)
        faces=grid(len(x)//112,SKIN_W)
        self.fine_faces=faces[~np.isin(faces[:,2]//SKIN_W,self.sites//112)]
        # Material-space lenticels, flakes and thin longitudinal checks.
        # Keep the noise fixed to each band, including across uncut seams.
        X,Y,Z=refine(self.original).T
        grit=rng.standard_normal(len(X))
        loc=self.sites[:,None]*REFINE+np.arange(SKIN_W)
        grit[loc]=grit[loc-SKIN_W]
        vein=np.sin(3590*X+1.27*np.sin(788*Y+971*Z+a)+.76*np.sin(1467*Y+d))
        patch=np.cos(1121*X+1522*Z+665*Y+1.57*np.sin(1486*Y+e))
        flake=np.maximum(0,.65*vein+.4*patch+.38*grit-.30)
        self.crumb=np.clip(.34*grit+.27*patch+.26*vein+.55*flake,-1.2,1.65)
        self.grain=np.clip(.21*grit+.31*flake-.29*np.maximum(0,-grit-1.26),-.85,.92)
        self.bead=np.sin(567*X+251*Y+c)+.63*patch-.56*vein-.71*self.crumb
        self.relief=refine(self.normal)*(1-refine(self.ridge))[:,None]
        # The opposed pads act before any roasting. Their y centre is zero
        # in material coordinates and slit bending is purely longitudinal
        # while dry==brown==0. Exclude only vertices which cannot enter either
        # pad's elliptical contact patch, retaining original order for ties.
        amp=(.00069*self.noise-.00058*self.pits)*np.clip(self.u*5,0,1)
        relief=self.normal*amp[:,None]
        raw=self.original+relief
        raw[:,2]-=raw[:,2].min()
        self.pad_mask=np.flatnonzero(abs(raw[:,1])<=PAD[1]+1.e-9)
        self.pad_origin=raw[self.pad_mask]
        self.pad_x=self.original[self.pad_mask,0]
        self.pad_z=self.original[self.pad_mask,2]
        self.pad_dx=relief[self.pad_mask,0]
        self.pad_idx=self.ids[self.pad_mask]

    def contact_band(self,b):
        i=self.f.i
        if b.h.dry[i]!=0 or b.h.brown[i]!=0 or b.opening is not None:
            return self.outer(b)
        dx=self.f.shift(self.pad_x,self.pad_z,self.pad_idx,b.h)
        p=self.pad_origin.copy()
        p[:,0]=(self.pad_x+dx)+self.pad_dx
        return p@rot(b.yaw[i])+b.p[i]

    def outer(self,b,details=False):
        i=self.f.i; f=self.f; h=b.h; R=rot(b.yaw[i]); org=b.p[i]
        d=h.dry[i]; cr=h.brown[i]
        # Crust development is local to hot, dehydrated and exposed tissue.
        crust=min(1.,cr*1.95)*d*np.clip((self.u-.18)*1.5,0,1)
        edge=crust*self.ridge
        key='Tuber%02d'%i
        scale=A([1-.044*d,1-.09*d,1-.118*d])
        openj=b.opening[1] if b.opening and b.opening[0]==i else None
        def project(P,idx):
            x,y,z=P.T
            dx=f.shift(x,z,idx,h)
            if openj is not None:
                # compress the already cut stack to the left of the current blade
                j=openj
                fmid=len(f.sites)//2
                if j<fmid:dx-=f.shift(x,z,np.full(len(z),j+1),h)
                else:dx-=f.shift(x,z,np.full(len(z),j),h)
                dx+=np.where(idx>j,1,-1)*np.clip(z-(b.p[BLADE,2]-org[2]),0,.04)*.020
            lift=np.clip((z-.0115)/.042,0,1)
            # Wet shoulders restrain the sides. Bow both matching lips
            # together so strain narrows continuously towards the base.
            dx*=1-.67*d*np.minimum(1,(y/f.width)**2)
            dz=-.00124*d*lift*(.59+.51*np.sin(idx*3.6+f.p[1])+.23*np.cos(y*410))
            dx+=.00036*d*lift*np.cos(274*x+f.p[3]+.7*np.sin(y*310+f.p[0]))
            return flat(x+dx,y,z+dz)*scale
        P=project(self.original,self.ids)
        normal=self.normal
        amp=(.00069*self.noise-.00058*self.pits)*np.clip(self.u*5,0,1)
        amp+=crust*(.00084*self.domes+.00019*self.cork+.00014*self.folds)
        amp-=edge*(.00036+.00018*self.folds-.00013*self.cork)
        P+=normal*amp[:,None]
        P[:,2]-=P[:,2].min()
        if details:self.localP=P
        P=P@R+org
        return (P,project,crust) if details else P
    def build(self,b,D,thermal=None):
        i=self.f.i; f=self.f; h=b.h; R=rot(b.yaw[i]); org=b.p[i]
        # During cold rigid transfer, keep the *double precision* material
        # coordinates before pose multiplication. Recompute the original world
        # vertex arithmetic, displaced cut boundaries and normals every time.
        cold=(thermal is not None and b.name.startswith('fill') and b.opening is None
              and not any((h.dry[i],h.gel[i],h.brown[i],h.film[i],h.channel[i],h.salt[i])))
        identity=(f.front.tobytes(),f.flex.tobytes(),f.set_angle.tobytes(),b.wet[i]) if cold else None
        key='Tuber%02d'%i
        if cold and getattr(self,'cold_id',None)==identity:
            localP,col,crust,local_sides,bounds,t,cached,thermal_cut=self.cold_mesh
            P=localP@R+org
            from micro import build
            skin,base,mask=build(self,P,col,crust,R,b.wet[i])
            assert not mask.any()
            D[key+'Skin']=group(skin,self.fine_faces,base,np.zeros(1),'periderm')
            walls=[]
            for layer,boundary in zip(local_sides,bounds):
                idx,valid=boundary
                wall=(layer@R+org).reshape(len(idx),12,112,3)
                delta=np.where(valid[:,:,None],P[idx]-wall[:,-1],0.)
                wall+=delta[:,None]*t**5
                walls.append(wall.reshape(-1,3))
            D[key+'Starch']=(np.asarray(np.vstack(walls),'f'),*cached)
            thermal['cut']=thermal_cut
            return
        P,project,crust=self.outer(b,True)
        normal=self.normal
        d=h.dry[i]; cr=h.brown[i]
        toast=cr*(.51+.45*self.u+.72*self.ridge+.24*self.cork+.44*self.domes)
        col=self.raw*self.stain[:,None]*np.exp(-toast[:,None]*A([.64,1.18,2.54]))
        col*=np.maximum(.32,1+crust*(.11*self.folds+.27*self.cork-.24*self.domes))[:,None]
        col*=1+crust[:,None]*A([.19,.23,.025])
        temp=h.base[i]+(h.rim[i]-h.base[i])*np.clip((self.u-.13)*1.25,0,1)
        wet=h.film[i]+b.wet[i]
        # Thin oil is a dielectric coat over the skin albedo. Partition the
        # actual facets, avoiding a second opaque shell over the same surface.
        Q=self.fine_faces
        from micro import build
        skin,base,mask=build(self,P,col,crust,R,wet)
        skin_T=refine(temp) if thermal is None else np.zeros(1)
        D[key+'Skin']=group(skin,Q[~mask],base,skin_T,'varnish' if wet>.1 else 'periderm')
        if mask.any():
            T=.57*skin_T+.43*h.oilT[i] if h.film[i]>.001 else skin_T-1
            D[key+'Film']=group(skin,Q[mask],base,T,'film')
        if h.salt[i]>.00001:
            k=self.sample[:max(1,round(h.salt[i]*371))]
            rad=.00042*(1-.42*h.gel[i])
            p,q=beads(P[k]+normal[k]@R*.00021,A([rad,rad*.77,rad*.68]),5,4)
            D[key+'Crystals']=group(p,q,[.89,.81,.62],np.repeat(temp[k],20),'crystal')
        active=np.flatnonzero(f.damage()>1e-6)
        if len(active):
            rings=self.rings[active]
            count=len(active)
            # arc clipped at actual blade tip with a filled, paired starch face below each exposed rim
            center=rings.mean(1)
            center[:,2]=f.front[active]
            valid=rings[:,:,2]>=center[:,2,None]
            first=np.argmax(valid,1); last=111-np.argmax(valid[:,::-1],1)
            a=np.arange(count)
            def at(j,k):
                l=rings[a,j]; r=rings[a,k%112]
                s=(center[:,2]-l[:,2])/(r[:,2]-l[:,2]+1.e-12)
                return l+np.clip(s[:,None],0,1)*(r-l)
            lo=at(first,first-1);hi=at(last,last+1)
            arc=np.where((np.arange(112)<first[:,None])[:,:,None],lo[:,None],np.where(valid[:,:,None],rings,hi[:,None]))
            t=np.linspace(0,1,12)[None,:,None,None]
            base=center[:,None,None,:]+(arc[:,None]-center[:,None,None,:])*t
            shape=base.reshape(-1,3)
            x,y,z=shape.T
            u=z/f.height
            face=np.repeat(active,1344)
            depth=np.clip((z-f.front[face])/(f.top[face]-f.front[face]+1e-8),0,1)
            rim=np.exp(-np.maximum(0,f.top[face]-z)/.004)
            radial=np.tile(np.repeat(np.linspace(0,1,12),112),count)
            pores=np.sin(y*1765+np.sin(z*1047+x*87)*3)*.032+.045*np.cos(530*y+239*z+280*x)
            # pale parenchyma, translucent outer cortex, vascular band and toasted tips
            color=(A([.904,.713,.323])+[.04,.06,.022]*np.cos(8*radial[:,None]))
            color*=((1+pores-.09*np.exp(-((radial-.86)/.064)**2))[:,None]*
                     np.exp(-cr*(.065+rim[:,None]*.20+radial[:,None]**16*.51)*A([.51,.98,2.34])))
            if thermal is not None:
                thermal["cut"]=(rim,depth)
            TF=h.wall[i]+(h.rim[i]-h.wall[i])*rim+(h.base[i]-h.wall[i])*(1-depth)*.25
            V=(np.arange(count)[:,None,None]*1344+grid(12,112,False)).reshape(-1,4)
            sides=[]
            local_sides=[];bounds=[]
            for side in [0,1]:
                p=project(shape,face+side)
                if cold:
                    local_sides.append(p)
                    bounds.append((self.sites[active,None]+self.order-(1-side)*112,valid))
                # Bind the cut-wall perimeter to the actual displaced skin.
                wall=(p@R+org).reshape(count,12,112,3)
                boundary=P[self.sites[active,None]+self.order-(1-side)*112]
                delta=np.where(valid[:,:,None],boundary-wall[:,-1],0.)
                wall+=delta[:,None]*t**5
                sides.append(wall.reshape(-1,3))
            D[key+'Starch']=group(np.vstack(sides),np.vstack([V[:,::-1],V+len(x)]),np.vstack([color,color]),np.tile(TF,2),
                                 'wallOil' if h.channel[i]>.05 else 'flesh')
            if cold and not mask.any() and wet<=.1:
                self.cold_mesh=(self.localP,col,crust,local_sides,bounds,t,D[key+'Starch'][1:],thermal['cut'])
                self.cold_id=identity
def vessel(a,b,plate=False):
    rr=[(.00001,-.007),(.935,-.007),(.963,-.006),(.996,.011),(1,.015),(.996,.017),(.986,.017),(.974,.015),(.935,.003),(.91,.0003),(.89,0),(.0001,0)] if plate else [(.00001,-.003),(.943,-.003),(.979,-.002),(.986,.003),(.996,.022),(1,.023),(.999,.025),(.989,.025),(.985,.023),(.977,.004),(.968,.001),(.954,0),(.00001,0)]
    p,q=lathe(rr,(a,b),128,.32 if plate else .19)
    t=np.tile(circle(128),len(rr))
    if plate:
        glaze=np.tile(np.repeat([0,0,0,.2,.8,.4,1,.1,.26,.1,0,0],128),1)
        col=A([.87,.844,.761])*(1-(glaze*(.73+.27*np.cos(32*t)))[:,None]*[.94,.83,.38])
    else:
        col=(1+.056*np.sin(t*23)+.036*np.cos(t*91))[:,None]*A([.47,.46,.44])
    return p,q,col
def plank(c,r,h):
    p,q=lathe([(.0001,-h),(.975,-h),(1,-h+.002),(1,-.002),(.989,-.0005),(.98,0),(.001,0)],r,104,.16)
    return p+c,q
def spoons(distance=.036):
    parts=[]
    for k in [-1,1]:
        # transverse depth stop and an oval spoon head
        rings=[(.0001,-.105),(.004,-.104),(.00575,-.101),(.00575,.067),(.004,.08),(.0001,.103)]
        p,q=lathe(rings,n=32)
        parts.append((p[:,[2,0,1]]+[0,k*distance,.00575],q))
        p,q=pod([.039,.019,.006],28,18)
        p[:,2]+=.004*(p[:,0]/.039)**2+.004*(p[:,1]/.019)**2
        parts.append((p+[.110,distance*k,.006],q))
    p,q=join(parts)
    return group(p+board,q,(1+.09*np.cos(4260*p[:,1]+np.sin(153*p[:,0])))[:,None]*[.72,.52,.285],21,'wood')
def blade(D,pos):
    # variable hone, curved point and full-tang bolster
    rows=A([[-.119,.043,.043],[-.105,.026,.043],[-.09,.013,.043],[-.073,.004,.044],[-.055,0,.045],[.062,0,.044],[.068,.001,.044],[.07,.021,.044]])
    x=A([-.000027,.000027,.00019,.00087,.00094,-.00094,-.00087,-.00019])
    u=A([0,0,.07,.91,1,1,.91,.07])
    p=flat(x,rows[:,0,None],rows[:,1,None]*(1-u)+rows[:,2,None]*u)
    D['Hone']=group(p+pos,grid(len(rows),8)[:,::-1],[.69,.685,.655],21,'steel')
    p,q=lathe([(.009,.068),(.011,.072),(.011,.085),(.009,.108),(.01,.158),(.012,.177),(.010,.181),(.00001,.182)],(.86,1.17),28,.65)
    D['Tang']=group(p[:,[0,2,1]]+pos+[0,0,.032],q[:,::-1],[.043,.027,.016],21,'wood')
    p,q=beads(A([[0,.081,.032],[0,.115,.032],[0,.159,.032]]),A([.011,.0024,.0024]))
    D['Rivets']=group(p+pos,q,[.52,.54,.53],21,'steel')
def spoon(D,b):
    # Cross sections shared with hydrostatic integration.
    r=np.linspace(.00001,1,28)
    outer=lathe(list(zip(r,LIP*r*r)),(OX,OY),72)
    inner=lathe(list(zip(r,GAUGE+RISE*r*r))[::-1],(SX,SY),72)
    lip=lathe([(1,LIP),(.976,LIP+.00006),(.972,LIP)],(OX,OY),72)
    # Upturned neck clears the rolled rim of the tray during immersion.
    y=A([-.186,-.182,-.174,-.11,-.060,-.036,-.026,-.021,-.019,-.018,-.017,-.016,-.0154])
    width=A([.0001,.008,.0095,.006,.0048,.0043,.004,.004,.004,.004,.004,.004,.004])
    z=A([.059,.059,.059,.055,.052,.051,.051,.050,.049,.042,.030,.011,.0068])
    u=circle(24)
    hp=flat(width[:,None]*np.cos(u),y[:,None],z[:,None]+.001*np.sin(u))
    p,q=join([outer,inner,lip,(hp,grid(len(y),24)[:,::-1])])
    org=b.p[SPOON]
    R=rot(y=b.tip)
    D['Ladle']=group(p@R+org,q,[.61,.60,.56],b.h.steelT,'steel')
    if b.h.spoon>.00001:
        off=tan(b.tip)*SX/(2*RISE)
        r=(b.h.spoon/CAP)**.25
        # World-horizontal surface, shifted by tilt and pinned to inner wall.
        u=circle(72)
        a=np.linspace(.0001,1,8)[:,None]
        x=off+a*r*np.cos(u)
        y=a*r*np.sin(u)
        z=GAUGE+RISE*(r*r-off*off+2*off*x)+.00013*a**12
        p=flat(x*SX,y*SY,z)
        D['BowlOil']=group(p@R+org,grid(len(a),72)[:,::-1],[.43,.229,.022],b.h.spoonT,'oil')

def measure(D,b):
    R=rot(y=b.oil.cup_angle)
    org=b.p[CUP]
    p,q=lathe([(.001,0),(.022,0),(.028,.005),(.029,.018),(.029,CZ+CH-.002),
               (.028,CZ+CH),(CX,CZ+CH),(CX,CZ),(.0001,CZ)])
    D['Meter']=group(p@R+org,q,[.024,.025,.021],21,'ceramic')
    if b.h.reserve>.00001:
        c,m=cup_section(b.h.reserve,b.oil.cup_angle)
        x=np.linspace(max(-1.,-c/max(m,1.e-9)),1.,42)[:,None]
        y=np.sqrt(np.maximum(0.,1-x*x))*np.linspace(-1,1,21)
        p=flat(x*CX,y*CX,CZ+c+m*x)
        D['Dose']=group(p@R+org,grid(42,21,False)[:,::-1],[.34,.187,.019],21,'oil')

def sheet():
    # Annular deck triangulated from the sump to the rounded sheet edge.
    p,q,c=vessel(.227,.185)
    p=p.reshape(-1,128,3)[:-1].copy()
    p[3:,:,2]+=DEPTH
    # Match polar ordering on both boundaries as seen from the well.
    edge=p[-1,:,:2]-pool[:2]
    theta=np.arctan2(edge[:,1]/WY,edge[:,0]/WX)
    # Redistribute samples around the remote end of the well.
    s=np.unwrap(theta)
    angles=np.concatenate([np.linspace(x,y,17,endpoint=False) for x,y in zip(s,np.r_[s[1:],s[0]+2*pi])])
    xy=flat(WX*np.cos(angles),WY*np.sin(angles),0)[:,:2]+pool[:2]
    ring=flat(xy[:,0],xy[:,1],DEPTH)
    w=len(ring)
    well=np.vstack((ring,ring-[0,0,DEPTH],flat(pool[0]+.001*(xy[:,0]-pool[0]),pool[1]+.001*(xy[:,1]-pool[1]),0)))
    n=len(p)*128
    a=np.arange(w)
    st=n-128+a//17
    # A triangle is represented by one degenerate quad edge.
    bridge=np.column_stack((st,n-128+((a+1)//17)%128,n+(a+1)%w,n+a))
    p=np.vstack([p.reshape(-1,3),well])
    q=np.vstack([q[:(n-128)],bridge,grid(3,w)+n])
    col=(1+.026*np.sin(204*p[:,1]+46*p[:,0]))[:,None]*[.47,.46,.44]
    return p,q,col

def well(D,b):
    if b.h.pool<1.e-6:return
    dz=b.p[SPOON]-b.p[POT]-pool
    centered=abs(dz[0])+OX<WX and abs(dz[1])+OY<WY and abs(b.tip)<.001
    z,r,vol=contact_plane(b.h.pool,dz[2],centered)
    if r and z>dz[2]+LIP and b.h.spoon>=CAP-1.e-6:
        r=0.
    u=circle(112)
    a=np.linspace(0,1,12)[:,None]
    x=(1-a)*(OX*r*np.cos(u)+(dz[0] if r else 0))+a*WX*np.cos(u)
    y=(1-a)*(OY*r*np.sin(u)+(dz[1] if r else 0))+a*WY*np.sin(u)
    inward=max(0.,z-dz[2]-LIP) if r else 0.
    p=flat(x,y,z+.00032*a**11-inward*(1-a)**8)
    D['Runoff']=group(p+b.p[POT]+pool,grid(len(a),112)[:,::-1],[.39,.205,.029],b.h.poolT,'oil')

def clove_shape(b,i,squeeze,shade=False):
    """Basal scar, lopsided lobes, papery ribs and hooked neck.
    The press evaluates this same displaced contact surface."""
    seed=2.17*i
    t=np.linspace(0,1,63)[:,None]
    phi=circle(64)[None,:]
    u=np.vstack([t[:1],t])
    a=phi+.22*u+.06*np.sin(6*u+seed)
    lost=b.h.aroma_loss[i]/lots['garlic_clove'][i]
    strain=b.bruise[i]
    size=(lots['garlic_clove'][i]/4.55)**(1/3)
    length=.027*size*(1+.091*strain-.24*lost)
    x=length*(u-.5)
    radius=((u+.039)/.36)**.34*((1-u)/.68)**(.78+.052*sin(seed))
    radius[0]=.001
    ridge=np.sin(17*a+1.7*u+seed)+.44*np.sin(36*a+4*u)
    asym=1+.061*np.cos(3*a+.76*u+seed)+.012*ridge
    seam=np.exp(-(np.cos(a+.17*np.sin(5*u+seed))/.129)**2)*np.maximum(0,np.sin(a))
    split=seam*strain*np.sin(np.pi*u)**.61
    r=radius*asym*(1-.43*split)
    y=.0096*r*np.cos(a)*(1+.30*strain-.31*lost)+.0031*(u-.24)**2*cos(seed)
    z=.0095*r*np.sin(a)*(1-.31*strain-.38*lost)
    z+=.0047*(u-.33)**2+.00125*u**7+.00065*np.cos(a)*r
    # Broad flatter medial face and ragged, collapsed edges at the split.
    y+=.00066*strain*seam*np.sin(9*u+seed)
    z-=.00055*strain*radius*np.maximum(0,np.sin(4*a+seed))
    x=x+.00042*radius*np.sin(a+seed)
    p=flat(x,y,z)*A([1,size,size])
    p[:,2]-=p[:,2].min()
    p[:,2]*=1-squeeze/p[:,2].max()
    q=grid(len(u),64)
    if not shade:return p,q
    fiber=.063*ridge+.036*np.sin(31*a+6*u+seed)+.068*np.cos(4*a+3*u)
    toast=lost*(.44+.84*u**4+.97*np.exp(-u/.12)+.42*np.cos(3*a+seed)**6+
                .89*np.maximum(0,-np.sin(a))+.53*np.maximum(0,-ridge))
    color=(1+fiber[:,:,None])*A([.91,.767,.50])*np.exp(-toast[:,:,None]*A([1.62,3.73,6.21]))
    inside=split[:,:,None]
    color=color*(1-inside)+inside*[.97,.712,.323]
    color[:2]*=[.47,.32,.21]
    return p,q,np.clip(color.reshape(-1,3),.01,.97)

def sprig(i,dry,rng):
    # Woody stem with opposed, folded needles swept from nodes on the stem.
    length=[.061,.066,.064][i-4]
    def stem(u):
        return flat(length*(u-.5),.0018*np.sin(u*5+i),.0012*np.sin(7*u+i)+.0016*u**2)
    u=np.linspace(0,1,51)[:,None]
    a=circle(12)
    r=.00091-.00057*u
    p=(stem(u)[:,None,:]+flat(0,r*np.cos(a),r*np.sin(a)).reshape(len(u),12,3)).reshape(-1,3)
    parts=[(p,grid(len(u),12))]
    colors=[(1+.25*np.cos(p[:,0:1]*635))*A([.217,.117,.049])]
    t=np.linspace(0,1,13)[:,None]
    section=circle(8)
    for node in np.linspace(.09,.894,22)+rng.uniform(-.012,.012,22):
        for sign in [-1,1]:
            root=stem(node)[0]
            size=rng.uniform(.0095,.016)*(1-.36*node**3-.22*dry)
            width=rng.uniform(.00075,.00126)
            spread=rng.uniform(.36,.87)*(1-.37*dry)
            arch=rng.uniform(.0013,.0038)
            tip=rng.uniform(-.0014,.0051)
            twist=rng.uniform(-.86,.86)+t*sign*.39
            # Petiole, narrow keel, rolled margins and pointed curling tip.
            r=(.034+.966*np.sin(pi*t)**.66)*(1+.13*np.cos(4*t))
            cross=width*r*np.cos(section)
            keel=.00023*r*np.sin(section)+.00039*r*np.cos(section)**2
            dx=size*t
            dy=cross*np.cos(twist)-keel*np.sin(twist)+sign*.00085*t*t
            dz=cross*np.sin(twist)+keel*np.cos(twist)+arch*np.sin(pi*t)+tip*t-.0011*dry*t**3
            leaf=flat(dx,dy,dz)@rot(sign*spread)+root
            parts.append((leaf,grid(len(t),8)))
            tone=(.75+.25*np.sin(section)+.18*np.cos(2*section)+.20*t)*rng.uniform(.68,1.18)
            color=(1-dry*2.1)*A([.066,.196,.037])+dry*2.1*A([.183,.131,.048])
            colors.append(tone.reshape(-1,1)*color*np.exp(-dry*np.repeat(t,8,axis=0)**5*2.4))
    p,q=join(parts)
    p[:,2]-=p[:,2].min()
    return p,q,np.vstack(colors)

def fixtures(D,b):
    from contacts import PAD
    for i,pos in enumerate(b.fixture.rub):
        p,q=pod(PAD,28,21)
        p[:,2]+=PAD[2]
        p[:,1]+=.18*np.maximum(0,p[:,2]-PAD[2])
        p[:,2]+=2.7*np.maximum(0,p[:,2]-PAD[2])
        D['Pad%d'%i]=group(p@rot(b.yaw[b.pad_target])+pos,q,[.16,.263,.25],27,'linen')
    p,q=lathe([(.0001,0),(.014,0),(.015,.001),(.015,.006),(.014,.007),(.006,.01),(.006,.048),(.001,.05)])
    D['Press']=group(p+b.fixture.ram,q,[.51,.50,.47],21,'steel')
def garnish(b,D,store=None):
    for i in range(7):
        org=b.p[13+i]
        rng=np.random.default_rng(i+750)
        T=b.h.aroma[i]
        dry=b.h.aroma_loss[i]/lots['garlic_clove' if i<4 else 'rosemary_sprig'][i if i<4 else i-4]
        # Pose and temperature are live even when the local mesh is unchanged.
        signature=(b.bruise[i], b.squeeze[i]) if i<4 else ()
        old=store.get(i) if store is not None else None
        if old and signature==old[1] and (old[0]==dry or
                (abs(old[0]-dry)<.0003)):
            p,q,col=old[2]
        elif i<4:
            p,q,col=clove_shape(b,i,b.squeeze[i],True)
        else:
            p,q,col=sprig(i,dry,rng)
        if store is not None and (old is None or old[2][0] is not p):
            store[i]=(dry,signature,(p,q,col))
        if i<4:D['Clove%d'%i]=group(p@rot(.6*i+b.yaw[13+i])+org,q,col,T,'flesh')
        else:D['Rosemary%d'%i]=group(p@rot(b.yaw[13+i])+org,q,col,T,'herb')
class Geometry:
    def __init__(self,b):
        self.tubers=b.peels
        self.fixed={}
        p,q=plank(board,(.199,.151),.022)
        self.fixed['Block']=group(p,q,[.38,.161,.057],21,'butcher')
        p,q=plank(linen,(.234,.19),.004)
        self.fixed['Towel']=group(p,q,[.321,.454,.421],21,'linen')
        self.fixed['Stops']=spoons()
        p,q,col=vessel(.247,.2,True)
        self.fixed['Faience']=group(p+plate,q,col,21,'ceramic')
        self.tray=sheet()
    def potatoes(self,b,D):
        for skin in self.tubers:skin.build(b,D)
    def state(self,b):
        D=self.fixed.copy()
        if b.guide_y!=.036:D["Stops"]=spoons(b.guide_y)
        self.potatoes(b,D)
        p,q,col=self.tray
        D['Sheet']=group(p+b.p[POT]+[0,0,.003],q,col,b.h.pan,'aluminium')
        blade(D,b.p[BLADE])
        spoon(D,b)
        garnish(b,D,getattr(self,"aroma_cache",None))
        measure(D,b)
        well(D,b)
        fixtures(D,b)
        p,q=lathe([(.002,0),(.011,.003),(.011,.026),(.009,.03),(.0001,.03)])
        D['Pinch']=group(p+b.p[SALT],q,[.51,.56,.53],21,'steel')
        if b.drops:
            sz=A([(d[2]*.000001*3/(4*pi*.92))**(1/3) for d in b.drops])
            p,q=beads(A([d[0] for d in b.drops]),sz[:,None]*[.75,.75,1.6])
            salt=b.drops[0][-1]=='salt'
            D['Falling']=group(p,q,[.86,.81,.74] if salt else [.76,.433,.049],np.repeat([d[3] for d in b.drops],54),'crystal' if salt else 'oil')
        if b.angles[2]>.04:
            end=.729
            for i in range(13):
                if norm(b.p[i,:2]-tap[:2])<.025:end=b.p[i,2]+b.surfaces[i]
            z=np.linspace(end,1.223,51)
            r=(.0036+.00035*np.sin(z*245+65*b.time))*np.sqrt(b.angles[2])
            p,q=lathe(list(zip(r,z)),n=12)
            D['Rinse']=group(p+[.765,.403,0],q,[.37,.57,.66],19,'water')
        return D
