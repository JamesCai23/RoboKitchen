"""Closed crumb volumes, irregular dough skins and embedded chip geometry."""
import math
import numpy as np
from pxr import Gf, Vt, UsdGeom as U
from . import kernel
from .scene import BOWL,CUPS,GROUPS,RAD,GRAM,COL,mesh,vectors,loc

def cup_wall(r,z):
    return r*np.interp(z,[.003,.14*.86*r,.55*.86*r,.86*r+.002],[.43,.61,.84,.97])

def butter_block(unit,faces,r):
    # Fit the softened pat to the actual tapered interior, including corners.
    # Preserve 150 g at estimated 0.911 g/cm³ by integrating the closed mesh.
    faces=np.array(faces)
    tri=np.concatenate((faces[:,[0,1,2]],faces[:,[0,2,3]]))
    def volume(p):
        a,b,c=p[tri].transpose(1,0,2)
        return abs(np.einsum('ij,ij->',a,np.cross(b,c)))/6
    q=np.sign(unit)*np.abs(unit)**.46
    x,y,z=q.T
    h=.003+.018*(1+z)+np.maximum(z,0)*(.0013*np.sin(8*y+x)+.0005*np.sin(17*y-3*x))
    limit=cup_wall(r,h)-.0015
    lo,hi=.02,.06
    for _ in range(32):
        half=(lo+hi)/2
        xy=q[:,:2]*[half*1.13,half*.90]
        xy*=np.minimum(1.,limit/np.maximum(1e-10,np.linalg.norm(xy,axis=1)))[:,None]
        p=np.column_stack((xy,h))
        if volume(p)*911000<GRAM[0]:lo=half
        else:hi=half
    radial=np.hypot(*p[:,:2].T)
    return p,dict(max_radius_mm=1000*radial.max(),max_z_mm=1000*h.max(),
        min_radial_margin_mm=1000*(cup_wall(r,h)*np.cos(np.pi/64)-radial).min(),
        mesh_ml=1.e6*volume(p),mesh_g=911000*volume(p),density_g_ml=.911)

def shell(n,m,half=False):
    # From the top pole to the base pole. Each half also owns its interior cut face.
    theta=np.linspace(0,np.pi,m+1)
    phi=np.linspace(0,np.pi if half else 2*np.pi,n+1)
    t,a=np.meshgrid(theta,phi,indexing='ij')
    p=np.column_stack((np.sin(t.ravel())*np.cos(a.ravel()),np.sin(t.ravel())*np.sin(a.ravel()),np.cos(t.ravel())))
    rows=np.arange(len(p)).reshape(t.shape)
    faces=np.stack((rows[:-1,:-1],rows[1:,:-1],rows[1:,1:],rows[:-1,1:]),axis=-1).reshape(-1,4).tolist()
    return p,faces

class Skin:
    """Two closed halves, sharing a rough fracture plane until bending opens it."""
    def __init__(self,stage,i):
        self.i=i;rng=np.random.default_rng(9264+i);self.blocks=[]
        self.base=base="/World/Cookie%02d"%(i+1)
        self.translation=U.Xform.Define(stage,base).AddTranslateOp()
        self.translation.Set(Gf.Vec3d(0.))
        self.offset=False
        self.anchor=None
        self.reused=0
        self.uploads=0
        ph=rng.uniform(0,6.28,16)
        def grain(x,y,z):
            return (.44*np.sin(67*x+17*y+ph[2]+2*np.sin(24*y+ph[3]))
                    +.36*np.sin(49*y-21*z+ph[6]+3*np.cos(11*x))
                    +.30*np.cos(x*93-y*54+ph[10]+2*np.sin(37*y)))
        def outline(a):
            return (1+.038*np.sin(2*a+ph[0])+.044*np.sin(3*a+ph[1])
                    +.032*np.sin(6*a+ph[2]+.65*np.sin(4*a+ph[7]))
                    +.024*np.cos(11*a+ph[4])+.017*np.sin(22*a+ph[5])
                    +.013*np.cos(41*a+ph[13]+np.sin(7*a+ph[9])))
        # Distorted drying cells. Distance to the two nearest nuclei locates
        # branching cracks, including raised irregular shoulders and recessed beds.
        centres=rng.uniform(-1.1,1.1,(62,2))
        def crust(x,y,z):
            X=x+.028*np.sin(20*y+ph[3])+.009*np.sin(48*x+ph[2])
            Y=y+.021*np.cos(22*x+ph[4])+.012*np.sin(41*y+ph[0])
            dist=np.sqrt((X[:,None]-centres[:,0])**2+(Y[:,None]-centres[:,1])**2)
            near=np.partition(dist,1,axis=1)[:,:2]
            f=np.exp(-((near[:,1]-near[:,0])/.037)**2)
            f*=np.clip(.54+.31*np.cos(10*X+ph[7])+.35*np.sin(16*Y+ph[14]),0,1)
            hump=(.51*np.sin(X*10+Y*6+ph[5])*np.cos(14*Y+ph[8])+
                  .42*np.sin(22*X-10*Y+ph[1])*np.sin(18*Y+ph[9])+.34*grain(x,y,z)
                  +.36*np.exp(-(near[:,0]/.102)**2)-.21*f)
            return hump,f
        n,m=96,58
        for side in (1,-1):
            p,f=shell(n,m,True);p[:,1]*=side
            x,y,z=p.T;rad=np.hypot(x,y)
            theta=np.arctan2(y,x)
            p[:,:2]*=np.clip(outline(theta)+.022*grain(x,y,z),.867,1.108)[:,None]
            g=grain(x,y,z);hump,fissure=crust(x,y,z)
            # Broad, flat bottom with a rolled baked edge and an asymmetric crown.
            up=z>=0
            z[:]=np.where(up,.30+.7*np.maximum(z,0)**.76,
                          .30*np.maximum(0,1+z/.59)**1.6)
            seam=np.r_[np.arange(0,len(p),n+1),np.arange(n,len(p),n+1)[-2:0:-1]]
            # Both lips of the crack follow the same continuous material plane.
            def plane(x,z):
                return .028*np.sin(11*x+ph[6])+.016*np.sin(23*x+z*5+ph[9])
            y+=np.exp(-np.abs(y)*5)*plane(x,z)
            tag="Front" if side<0 else "Back"
            if side<0:f=[q[::-1] for q in f]
            skin=mesh(stage,base+"/"+tag,p,f,(.75,.53,.27))
            skin.GetDisplayColorPrimvar().SetInterpolation("vertex")
            layers=16;count=len(seam)
            ids=np.arange((layers+1)*count).reshape(-1,count)
            pairs=np.stack((ids[:-1],np.roll(ids[:-1],-1,axis=1),np.roll(ids[1:],-1,axis=1),ids[1:]),axis=2)
            cutfaces=pairs.reshape(-1,4).tolist()
            cutfaces.append(ids[-1].tolist())
            inside=mesh(stage,base+"/"+tag+"Crumb",p[seam].repeat(layers+1,axis=0),cutfaces,(.8,.6,.41))
            inside.GetDisplayColorPrimvar().SetInterpolation('vertex')
            scale=np.linspace(1.,.008,layers+1).repeat(count)
            xs=np.tile(x[seam],layers+1)*scale
            zs=np.tile(z[seam]-.48,layers+1)*scale+.48
            # Matching jagged faces plus small collapsed gas cells in the crumb.
            pores=rng.uniform([-.93,.12,.014],[.93,.86,.063],size=(80,3))
            cav=np.zeros(len(xs))
            for cx,cz,diam in pores:
                cav=np.maximum(cav,np.exp(-((xs-cx)**2+.32*(zs-cz)**2)/diam**2))
            relief=plane(xs,zs)+.021*grain(xs,zs,xs+zs)
            relief+=side*(.051*cav+.011*rng.normal(size=len(xs)))
            # Deep kneaded folds relax as the butter melts. Finer crags at
            # the perimeter remain on the rolled lip after spreading.
            chisel=.48*g+.52*np.sin(theta*15+ph[6]+3*z)*np.cos(15*z+ph[8])
            chisel*=np.clip((rad-.52)*2.1,0,1)
            self.blocks.append((skin,inside,side,p,rad,g,hump,fissure,seam,scale,relief,cav,chisel))
        # Whole chocolate chunks retain their depth, orientation and fracture side.
        self.bits=[]
        chip,faces=shell(13,8)
        locations=[]
        for _ in range(1200):
            a,r=rng.uniform(-np.pi,np.pi),np.sqrt(rng.uniform(0.,.875**2))
            q=np.array([np.cos(a),np.sin(a)])*r
            if any(np.linalg.norm(q-u)<.267 for u in locations):continue
            locations.append(q)
            if len(locations)==25:break
        for expose,centers in [(True,locations[:10]),(False,locations[10:])]:
            chunks=[];ff=[];centroids=[];side=[];shade=[]
            for u in centers:
                axis=rng.uniform([.124,.105,.207],[.177,.157,.305])
                a=rng.uniform(-np.pi,np.pi);ca,sa=np.cos(a),np.sin(a)
                c=np.sign(chip)*abs(chip)**rng.uniform(.42,.70)*axis
                c*=1+.14*np.sin(chip*5+rng.uniform(0,6,3))
                c[:,:2]=c[:,:2]@np.array([[ca,-sa],[sa,ca]])
                c[:,2]+=.24*c[:,0]+.16*c[:,1]
                c[:,:2]*=(1-.7*c[:,2,None])
                crown=.30+.70*(1-u@u)**.38
                z=crown-axis[2]*rng.uniform(.02,.63) if expose else rng.uniform(.30,.48)*crown+.06
                shift=np.array([*u,z])
                ff.extend([[k+len(chunks)*len(chip) for k in face] for face in faces])
                chunks.append(c);centroids.append(np.tile(shift,(len(c),1)))
                side.extend([1 if u[1]>0 else -1]*len(c));shade.extend([rng.uniform(.67,1.25)]*len(c))
            coords=np.concatenate(chunks)
            path=base+('/Chocolate' if expose else '/BuriedChocolate')
            o=mesh(stage,path,coords,ff,(.055,.018,.009))
            o.GetDisplayColorPrimvar().SetInterpolation("vertex")
            self.bits.append((o,coords,np.concatenate(centroids),np.array(side),np.array(shade),4 if expose else 5))
        kernel.prepare(self)
    def paint(self,b):
        if self.offset:
            self.translation.Set(Gf.Vec3d(0.))
            self.offset=False
        self.anchor=None
        self.last=None
        from .scene import HALF_X,HALF_Y,HALF_Z,BEVEL
        i=self.i;p0=b.pos[i];r=b.radius()[i];h=b.thick()[i];s=b.spread[i]
        split=b.damage[i];brown=b.brown[i];self.fields=[]
        def update(o,p,col,zone):
            o.GetPointsAttr().Set(vectors(p));o.GetDisplayColorPrimvar().Set(vectors(np.clip(col,.003,1.)))
            self.fields.append((str(o.GetPath()),p,np.broadcast_to(zone,(len(p),))))
        def flex(p):
            if b.contact_tip is not None and b.contact_tip[0]==i:
                tip=b.contact_tip[1]
                excess=np.maximum(0.,np.abs(p[:,:2]-tip[:2])-[.0045,.007])
                fall=np.exp(-(excess**2).sum(1)/.0035**2)
                p[:,2]-=fall*np.maximum(0.,p[:,2]-tip[2])
            if b.indent[i]<=0:return
            # Deflect only the loaded portion above the actual steel. Outer
            # rails stay in contact with paper/wires during insertion and slip.
            x,y,z=(p-b.knife).T
            edge=np.minimum(HALF_X-abs(x),HALF_Y-abs(y))
            steel=HALF_Z-np.clip((y-HALF_Y+BEVEL)/BEVEL,0,1)*(2*HALF_Z-.00006)
            p[:,2]+=np.maximum(0,steel-z)*np.clip(1+edge/.003,0,1)
        for o,inside,side,src,rad,g,hump,fissure,seam,scale,relief,cav,chisel in self.blocks:
            p=src.copy();u=src[:,2]
            p[:,:2]*=r;p[:,1]+=side*split*(.0014+.0018*u)
            top=np.clip((u-.23)*2,0,1)
            p[:,:2]*=(1+(.083-.053*s)*chisel)[:,None]
            p[:,2]=u*h+top*((.0044-.00165*s)*hump-.00245*b.crack[i]*fissure)
            p[:,2]+=np.clip(u*4,0,1)*(.0029-.00148*s)*chisel
            p+=p0;flex(p)
            bottom=u<.13;edge=(rad>.775)|(u<.36)
            zone=np.where(bottom,1,np.where(edge,0,3))
            # Continuous rim gradient with toast in the fissures.
            rim=np.clip((rad-.61+.08*g+.06*hump)/.38,0,1)
            dye=np.where(bottom,brown[1],brown[3]+(brown[0]-brown[3])*rim)
            dye+=b.set[i,zone]*(.21*rim+.11*g-.10*hump+.09*chisel)
            col=np.array([.651,.392,.174])*np.exp(-dye[:,None]*[.87,1.64,2.42])
            col*=(1+.19*g-.43*b.crack[i]*fissure*top)[:,None]
            update(o,p,col,zone)
            q=np.tile(p[seam]-p0,(len(scale)//len(seam),1))
            q[:,0]*=scale;q[:,2]=(q[:,2]-.48*h)*scale+.48*h
            q[len(seam):,1]=(relief[len(seam):]*r+side*split*(.0014+.0018*q[len(seam):,2]/h))
            col=np.array([.79,.54,.276])*(1-.53*cav[:,None]-.12*abs(relief[:,None])*8)
            q+=p0;flex(q);update(inside,q,col,2)
        for o,coords,centers,side,shade,zone in self.bits:
            c=centers.copy();c[:,:2]*=r;c[:,2]*=h
            c+=coords*[.023,.023,.012-.0012*b.melt[i]]
            c[:,1]+=side*split*(.0014+.0018*c[:,2]/h)
            c[:,2]=np.maximum(.00022,c[:,2]);c+=p0;flex(c)
            col=np.array([.022,.006,.0035])*(1-.25*b.melt[i])*shade[:,None]
            update(o,c,col,zone)

class Food:
    def __init__(self,stage):
        self.stage=stage;self.skins=[];self.raw=[];self.fields={}
        rng=np.random.default_rng(9032)
        unit,f=shell(92,38);self.unit=unit;self.grain=rng.uniform(-1,1,len(unit))
        self.butter,self.fit=butter_block(unit,f,RAD[0])
        for k,name in enumerate(CUPS):
            o=mesh(stage,"/World/"+name+"/Contents",unit,f,COL[GROUPS[k][0]])
            o.GetDisplayColorPrimvar().SetInterpolation("vertex");self.raw.append(o)
        self.dough=mesh(stage,"/World/BowlContents",unit,f,np.tile(COL[0],(len(unit),1)))
        self.dough.GetDisplayColorPrimvar().SetInterpolation("vertex")
        # Register the 180 seeded component paths once, before connecting
        # Replicator. Uncharged topology has zero surface area and no mass.
        self.skins=[Skin(stage,i) for i in range(30)]
        self.surfaces=kernel.Surfaces()
        self.fractions=[None]*len(self.raw)
        self.bowl_visible=None
        # A changing PointInstancer population recycled renderer instance IDs
        # during portioning. Expand the same grains at the same physical points
        # into a persistent USD mesh per lot, with no free instance IDs.
        self.grains=[]
        for k in range(9):
            p,f0=shell(9,6);p=p*(1+.15*rng.normal(size=(len(p),1))) if k in (1,8) else p
            path="/World/LooseMaterial/Shape%d"%k
            obj=mesh(stage,path,np.zeros_like(p),f0,COL[k])
            self.grains.append((obj,p,np.asarray(f0,np.int32),[None,None]))
        self.seeds=rng.uniform(0,1,(230,4))
    def draw(self,b,xyz,angle):
        seed=self.seeds;groups=[[] for _ in self.grains]
        def grains(pos,size,k):
            if len(pos):groups[k].append((pos,size))
        for k,(o,group,r) in enumerate(zip(self.raw,GROUPS,RAD)):
            frac=np.clip(b.raw[group].sum()/GRAM[group].sum(),0.,1.)
            if frac!=self.fractions[k]:
                self.fractions[k]=frac
                if frac<1e-7:o.MakeInvisible();continue
                p=self.unit.copy();p[:,:2]*=r*.87*frac**.24
                p[:,2]=.004+(p[:,2]+1)*r*.32*frac**.5
                if k==0:
                    floor=np.array([0,0,.003])
                    p=floor+(self.butter-floor)*frac**(1/3)
                else:
                    safe=cup_wall(r,p[:,2])-.001
                    p[:,:2]*=np.minimum(1.,safe/np.maximum(1.e-10,np.linalg.norm(p[:,:2],axis=1)))[:,None]
                if k==4:
                    shade=np.where((self.unit[:,0]+.12)**2+(self.unit[:,1]-.12)**2<.35,.82,.19)
                    c=np.column_stack((.81+shade*.17,.73-shade*.3,.44-shade*.4))
                else:c=COL[group[0]]*(1+.13*self.grain[:,None])
                o.GetPointsAttr().Set(vectors(p));o.GetDisplayColorPrimvar().Set(vectors(c))
            if frac<1e-7:continue
            if k in (1,2,5,6):
                s=seed[:int(220*frac**.45)];a=s[:,0]*6.283;rad=s[:,1]**.5
                local=np.column_stack((r*.85*frac**.24*rad*np.cos(a),r*.85*frac**.24*rad*np.sin(a),
                        .004+r*.32*frac**.5*(1+np.sqrt(1-rad**2))))
                safe=cup_wall(r,local[:,2]-(.0035 if k==6 else .0013))-(.005 if k==6 else .002)
                local[:,:2]*=np.minimum(1.,safe/np.maximum(1.e-10,np.linalg.norm(local[:,:2],axis=1)))[:,None]
                ca,sa=np.cos(angle[CUPS[k]]),np.sin(angle[CUPS[k]])
                rot=np.array([[1,0,0],[0,ca,-sa],[0,sa,ca]])
                grains(local@rot.T+xyz[CUPS[k]],(.0035,.0032,.0031) if k==6 else (.0013,.0011,.0012),group[0])
        visible=b.bowl.sum()>1e-7
        if visible!=self.bowl_visible:
            if visible:self.dough.MakeVisible()
            else:self.dough.MakeInvisible()
            self.bowl_visible=visible
        if visible:
            # Different lots land in distinct lobes. Only work done while
            # immersed transfers a lobe's mass and colour to the bound matrix.
            p=self.unit.copy();radius=.097*(b.bowl.sum()/GRAM.sum())**.30
            x,y,z=self.unit.T;top=np.maximum(0,z)
            phase=b.shear.sum()*3.;binding=b.bound.sum()/b.bowl.sum()
            base=(b.bound@COL/max(1.e-10,b.bound.sum()) if b.bound.sum() else COL[int(b.loose.argmax())])
            islands=np.zeros((len(p),9))
            for k,amt in enumerate(b.loose):
                if amt>1e-7:
                    a=k*2.35+phase*.14
                    islands[:,k]=amt*np.exp(-5*((x-.47*np.cos(a))**2+(y-.47*np.sin(a))**2))
            weight=islands.sum(1)
            mix=weight/(weight+.15*b.bound.sum()+1e-10)
            c=base*(1-mix[:,None])+(islands@COL)*mix[:,None]/np.maximum(1.e-10,weight[:,None])
            ridges=np.sin(12*x+phase)*np.cos(14*y+2*z)+.54*self.grain
            p[:,:2]*=radius*(1+.056*binding*ridges[:,None])
            p[:,2]=.003+(b.height()-.003)*(.5*(1+z)+top*(.11*binding*ridges+.29*weight/b.bowl.sum()))
            self.dough.GetPointsAttr().Set(vectors(p+BOWL))
            self.dough.GetDisplayColorPrimvar().Set(vectors(c*(1+.15*self.grain[:,None])))
            for k in range(9):
                qty=b.loose[k]+(.45*b.bound[k] if k==8 else 0.)
                if qty<.01:continue
                ns=min(len(seed),int(230*(qty/GRAM[k])**.66))
                weights=(islands[:,k]+(.12*b.bound[k] if k==8 else 0))*top
                pick=np.searchsorted(weights.cumsum(),seed[:ns,0]*weights.sum())
                grains(p[pick]+BOWL,(.0037,.0032,.0031) if k==8 else (.001,.0008,.0009),k)
        for p,v,g in b.flights:
            k=int(g.argmax());s=seed[:min(20,1+int(g.sum()*6))]
            grains(p+(s[:,:3]-.5)*.015,(.003,.003,.003) if k==8 else (.0018,.0018,.002),k)
        for items,(obj,unit,faces,cache) in zip(groups,self.grains):
            n=sum(len(pos) for pos,size in items)
            if n!=cache[0]:
                if not n:obj.MakeInvisible()
                else:
                    obj.MakeVisible()
                    indices=faces[None]+(np.arange(n,dtype=np.int32)*len(unit))[:,None,None]
                    obj.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(n*len(faces),4,np.int32)))
                    obj.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices.ravel()))
                cache[:]=[n,None]
            if n:
                grain_xyz=np.concatenate([pos[:,None]+unit*size for pos,size in items]).reshape(-1,3).astype('f')
                if cache[1] is None or not np.array_equal(grain_xyz,cache[1]):
                    obj.GetPointsAttr().Set(vectors(grain_xyz));cache[1]=grain_xyz
        self.surfaces.update(self.skins,b)
        for skin in self.skins[:b.n]:
            for name,p,t in skin.fields:self.fields[name]=(np.ascontiguousarray(p,'d'),np.ascontiguousarray(t,'u1'))
