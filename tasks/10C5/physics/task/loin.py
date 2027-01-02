"""Single continuous sheet, modelled in length/width material coordinates.
Fields use local solver samples. No look depends on an action name or timestamp.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from .model import BOARD, HOB, PLATE, SHEET_W, SHEET_L, THICK, IDS, OFF, PHASE, R, RADII, pi
from .physics import rotate_x

def sat(x):
    return np.clip(x,0.,1.)

class Sheet:
    def __init__(self,art,j):
        from .geometry import grid_faces, rgb
        rng=np.random.default_rng(1041+j)
        self.j=j
        n,m=197,105
        s,t=np.meshgrid(np.linspace(0,1,n),np.linspace(-.5,.5,m),indexing='ij')
        def field(a,b):
            f=gaussian_filter(rng.normal(size=s.shape),(a,b))
            return (f-f.mean())/f.std()
        wide=field(16,13)
        fold=field(5,3)
        fine=field(.68,.63)
        bundles=field(13,1)
        # Irregular tapered lips shared by the muscle and adjoining subcutaneous rim.
        arc=field(13,18)
        tip=sat((.069+.023*np.sin(j)-s)/.071)**2
        tail=sat((s-.911)/.089)**2
        selvage=np.abs(t*2)**7
        edge=(.934+.054*np.sin(9*s+1.5*j)+.056*arc+
              .019*field(3,16)-.126*tip-.082*tail)
        x=SHEET_W[j]*t*edge+(.016+.004*np.sin(j))*(s-.47)+.0025*np.sin(s*12+j)+.00091*wide
        x+=selvage*(.00041*fold+.00021*fine)
        # The winding coordinate remains bounded by the assigned length.
        length=(s*SHEET_L[j]+tip*(.00185+.00147*np.sin(7*t-j)+.00026*fold)+
                tail*(-.00196+.0017*np.sin(9*t+2*j)+.00026*fold))
        self.length=np.clip(length.ravel(),0.,SHEET_L[j])
        self.x=x.ravel()
        variable=t+.054*np.sin(8.1*s+1.6*j)+.035*wide+.011*fold+.004*fine
        rim=sat((variable-.323+.020*np.cos(j*4.91)+.065*tail)*37+.54)
        # Irregular connective fans and short strands fork away from the fat edge.
        fascia=np.exp(-((.60*wide+.16*fold+.07*bundles+.066*fine)/.112)**2)
        cord=np.exp(-((t+.153-.38*s+.11*np.sin(5*s+j)+.015*fold)/.023)**2)
        grain=np.sin(124*t+4.2*wide+7*s+1.87*np.sin(12*s+2*t))
        fleck=sat(.50*fascia+.44*cord+.25*sat(1.2*bundles-1.1)+.28*sat(fine-1.58))
        fat=rim+(1-rim)*fleck
        meat=np.array([.638,.136,.134])*(1+.117*wide+.083*bundles+.076*grain+.088*fine)[...,None]
        fat_color=np.array([.99,.84,.743])*(1+.052*bundles+.047*fine)[...,None]
        raw=rgb(meat+(fat_color-meat)*fat[...,None])
        self.raw=raw.reshape(-1,3)
        self.fat=fat.ravel()
        self.sine=grain.ravel()
        self.big=wide.ravel()
        self.fold=fold.ravel()
        self.fine=fine.ravel()
        self.bundle=bundles.ravel()
        self.edge=selvage.ravel()
        self.thin=((1-.47*selvage)*(1-.63*tail-.56*tip)).ravel()
        self.texture=(.000039*bundles+.000016*grain+.000054*fine+.000122*fold+.000106*fascia).ravel()
        self.lip=(SHEET_W[j]*(.5-abs(t))).ravel()
        # The deposition coordinates are fixed material coordinates.
        from scipy.spatial import cKDTree
        self.flat=cKDTree(np.c_[self.x,self.length])
        self.indexed_hits=0
        self.deposit_objects={}
        self.deposits={}
        self.lacunae=(sat(field(1.6,1.19)*.64-.48)**2).ravel()
        self.width=m
        self.spec,self.coat,self.clearwidth=art.coats[j]
        faces=grid_faces(n,m)
        N=s.size
        faces+= [[N+v for v in reversed(f)] for f in faces]
        loop=list(range(m))+list(range(2*m-1,N,m))+list(range(N-2,N-m-1,-1))+list(range(N-2*m,0,-m))
        faces+=[[b,a,a+N,b+N] for a,b in zip(loop,loop[1:]+loop[:1])]
        self.obj=art.mesh(art.k.names[j]+'/loin',np.zeros((2*N,3)),faces,'loin'+str(j),np.tile(self.raw,(2,1)))
        # Same support hull as the contact model. Evaluate by rays in the sheet frame.
        angle=np.arange(180)*pi/90
        normal=np.stack([np.sin(angle),-np.cos(angle)],1)
        ext=normal@OFF[j,:,1:].T
        ext[:,0]+=RADII[(IDS[j,0]-8)//2]+.00020
        ext[:,1:]+=.00429*np.abs(normal).sum(1,keepdims=True)
        hull=np.min(ext.max(1)[None,:]/np.maximum(.01,normal@normal.T),1)
        self.hull=gaussian_filter(hull,1.5,mode='wrap')

    def deposit(self,art,upper,temperature,cooked):
        # Keep flakes in the material coordinates where they landed. Salt
        # dissolves into exudate as the tissue heats.
        from .crystals import facets
        hits=art.k.scatter.deposits[self.j]
        if not hits:return
        # Scatter.deposits[j] is append-only; the same grains stay at
        # their original vertices through translation and deformation.
        if self.indexed_hits!=len(hits):
            for i in (6,7):
                sites=[(x,y) for kind,x,y in hits if kind==i]
                if sites and (i not in self.deposits or len(self.deposits[i])!=len(sites)):
                    self.deposits[i]=self.flat.query(sites)[1]
            self.indexed_hits=len(hits)
        for i in (6,7):
            if i not in self.deposits:continue
            if i not in self.deposit_objects:
                name=art.k.names[self.j]+'/'+('salt' if i==6 else 'pepper')
                self.deposit_objects[i]=art.mesh(name,np.zeros((3,3)),[[0,1,2]],'food',np.zeros((3,3)))
            obj=self.deposit_objects[i]
            pick=self.deposits[i]
            if i==6:pick=pick[cooked[pick]<.32]
            art.visible(str(obj.GetPath()).removeprefix('/World/Recipe/'),len(pick))
            if len(pick):
                centers=upper[pick]
                centers.flags.writeable=False
                facets(art,obj,i,centers)
                # Advanced indexing already made independent snapshots.
                sample=temperature[pick]
                centers.flags.writeable=sample.flags.writeable=False
                art.fields[str(obj.GetPath())]=(centers,sample)

    def update(self,art):
        from .geometry import vf,rgb
        k,j=art.k,self.j
        fat,fold,wide,fine=self.fat,self.fold,self.big,self.fine
        u=self.length/R
        phi=np.minimum(0.,u-k.wound[j])
        a=phi%(2*pi)
        wound=(u<=k.wound[j]+.000001)&(k.wound[j]>.000001)
        def ring(field):
            return np.interp(a,np.r_[PHASE,2*pi],np.r_[field[j],field[j,0]])
        C=ring(k.temp)
        inside=ring(k.inner)
        cooked=ring(k.set_fraction)
        crust=ring(k.brown)
        moisture=sat(ring(k.skin_water)/.019)
        contact=ring(k.contact_time)
        loss=1000*k.evaporated[j]/k.food_g[j]
        pressure=1-np.exp(-contact/6.)
        oil=min(1.,k.oiled[j]/.29)*pressure
        x=self.x*(1-.038*cooked-loss*.19)+.00045*cooked*fold*self.edge
        # Inner layer, outer layer and gradual leading edge of the overlap.
        top=THICK[j]*(1-.40*loss)*(1+.041*fold+.087*fat+.027*self.bundle)*self.thin
        fit=np.interp(a,np.linspace(0,2*pi,181),np.r_[self.hull,self.hull[0]])
        lap=sat((u-2*pi+.032)/.37)
        base=fit+lap*THICK[j]*(1-.4*loss)+.00013*wide+.000092*fold
        exterior=(u>k.wound[j]-2*pi)| (self.edge>.47)
        # Film thickness from sector pickup divided by density and wetted band area.
        # Redistribute over shallow grooves, cracked fibres and surface-tension beads.
        band=(np.floor(a*6/pi+.5).astype(int)%12)
        # Rounded meniscus pinned to the free edges and overlap, deepest
        # at the lower rim. Redistribute the measured film within each band.
        lip=np.exp(-((self.lip-.00084)/.00089)**2)
        seam=np.exp(-((self.length-SHEET_L[j]+.0021+.00036*wide)/.00122)**2)
        meniscus=lip*(1.18+.54*np.cos(phi+k.angle[j]))+1.18*seam
        wetmap=(.80-.098*fold-.044*self.bundle+.071*wide+.52*self.lacunae+meniscus)
        wetmap=np.clip(wetmap,.18,3.48)*exterior*wound
        count=np.bincount(band,weights=exterior.astype(float),minlength=12)
        total=np.bincount(band,weights=wetmap,minlength=12)
        wetmap*=(count/np.maximum(.001,total))[band]
        h=ring(k.film_g)*.001*wetmap/(1140.*(SHEET_W[j]*.91)*R*pi/6)
        wet=1-np.exp(-h/.00015)
        moist=moisture.mean()
        shine=float(wet.mean())
        self.spec.Set(float(max(.136,.383-.087*moist-.125*oil.mean()-.204*shine)))
        self.coat.Set(float(min(.96,.13*moist+.34*oil.mean()+1.32*shine)))
        self.clearwidth.Set(float(max(.101,.224-.051*oil.mean()-.188*shine)))
        # Fine relief on both faces. Reduction in free water leaves sharper ridges.
        rough=self.texture*(.67+.28*cooked+.17*(1-moisture))*(1-.68*wet)
        outside=base+np.maximum(.00020,top+rough)+h
        supported=k.normal[j]>.005
        floor=BOARD[2] if k.p[j,1]<-2.4 and k.p[j,0]<1.25 else PLATE[2] if k.p[j,1]<-2.4 else HOB[2]
        def surface(radius,flat):
            y=np.where(wound,radius*np.sin(phi),self.length-R*k.wound[j])
            z=np.where(wound,-radius*np.cos(phi),flat)
            p=rotate_x(np.stack([x,y,z],1),k.angle[j])+k.p[j]
            if supported:p[:,2]=np.maximum(p[:,2],floor)
            return p
        z0=BOARD[2]-k.p[j,2]
        upper=surface(base,z0+np.maximum(.00027,top+rough+.00013*wide))
        lower=surface(outside,z0)
        # Loaded undersurface relaxes to the physical support, leaving the cores and
        # rigid coordinates untouched. Limit relaxation to a compressed thickness.
        if supported and np.all(wound):
            height=lower[:,2]-floor
            # Allow one local rim thickness including the 0.16 mm fibre relief
            # instead of limiting every portion to the thinnest nominal cut.
            reach=min(float(THICK[j])+.00016,float(height.min()),k.normal[j]*.006)
            lower[:,2]-=reach*sat(1-(height-height.min())/.0038)**2
        pts=np.vstack([upper,lower])
        self.obj.GetPointsAttr().Set(vf(pts))
        fiber=1+.051*wide+.024*self.bundle+.068*fine+.031*fold+.017*self.sine
        done=([.719,.495,.329]+fat[:,None]*[.20,.233,.23])*fiber[:,None]
        meat=self.raw+(done-self.raw)*cooked[:,None]
        # Contact-created colour breakup spans pale seams, amber ridges and pinched edges.
        marks=crust*(.79+.235*wide+.24*fold+.20*fine+.078*self.bundle+.26*pressure-.40*fat)
        sear=sat(marks)
        crust_color=np.array([.213,.058,.012])*fiber[:,None]
        crust_color*=1-.61*sat((marks-.86)*2.3)[:,None]
        meat+=(crust_color-meat)*sear[:,None]
        soy=k.dry[j+1,3]/max(.0001,k.coat[j])
        density=h*1000*(.18+6*soy+.85*k.tack[j])
        meat*=np.exp(-density[:,None]*[.52,1.56,3.03])
        meat+=wet[:,None]*[.021,.005,.001]
        interior=self.raw+(done-self.raw)*sat((inside-46)/21)[:,None]
        interior=np.where(wound[:,None],interior,meat)
        self.deposit(art,upper,np.where(wound,inside,C),cooked)
        self.obj.GetDisplayColorPrimvar().Set(vf(rgb(np.vstack([interior,meat]))))
        art.fields[str(self.obj.GetPath())]=(pts,np.r_[np.where(wound,inside,C),C])
        art.skin.append(dict(roll=int(j),pickup_g=float(k.coat[j]),wet_fraction=shine,
                             surface_roughness=float(self.spec.Get()),max_film_mm=float(h.max()*1000),
                             meniscus_mm=float(h[meniscus>.96].mean()*1000),
                             support_gap_mm=float((lower[:,2].min()-floor)*1000) if supported else None))
