"""Native surface meshes. All vertices are in the physical solver frame."""
import numpy as np
from . import hydro
from .mixing import rotate
from pxr import Gf, UsdGeom as G, Sdf

def wraps(rows,cols):
    return [(a*cols+j,(a+1)*cols+j,(a+1)*cols+(j+1)%cols,a*cols+(j+1)%cols)
             for a in range(rows-1) for j in range(cols)]

def shell(i,d):
    # Matching irregular fracture boundary on either half, a tapered end,
    # calcite thickness, cream interior and sparse pigment variation.
    v=np.linspace(0,1,32)[:,None]
    a=np.arange(96)*2*np.pi/96
    seam=.028*np.sin(13*a+i)+.042*np.cos(24*a-.6*i)+.011*np.sin(37*a+.1)
    lat=seam+v*(d*1.5707-seam)
    u=np.sin(lat)
    r=(.0221+i*.0005)*np.cos(lat)*(1-.10*u)
    geom=np.stack([(.0307+i*.0004)*u,r*np.cos(a),r*np.sin(a)],axis=-1)
    rng=np.random.default_rng(7010+i*4+d)
    pigment=rng.normal(0,.018,r.shape)+.015*np.cos(18*u+4*a)
    pigment-=.21*(rng.random(r.shape)<.035)
    color=(np.array([.72,.41,.23]) if i else np.array([.86,.64,.43]))+pigment[...,None]
    inside=np.ones_like(geom)*[.92,.806,.67]
    return np.concatenate([geom,.985*geom[::-1]]),np.concatenate([color,inside])

class BowlView:
    def __init__(self,k):
        carrier=k.bodies['Eggs'].path
        self.display=k.display
        self.halves=[]
        self.shape={}
        self.translation=[]
        self.yolks=[]
        self.white=[]
        self.stream=[]
        phi=np.linspace(-1.5707,1.5707,35)[:,None]
        a=np.arange(72)*2*np.pi/72
        self.unit=np.stack([np.cos(phi)*np.cos(a),np.cos(phi)*np.sin(a),np.sin(phi)+0*a],axis=2)
        self.unit*=1+(.016*np.cos(4*a+phi)*np.cos(phi)**2+.009*np.sin(7*phi))[...,None]
        for i in range(2):
            for d in [-1,1]:
                local,col=shell(i,d)
                faces=wraps(64,96)
                mesh=k.mesh(carrier+'/Shell%d_%s'%(i,'L' if d<0 else 'R'),local,
                            faces if d<0 else [f[::-1] for f in faces],'liquid')
                self.display.show(mesh,True)
                self.display.color(mesh,col)
                self.halves.append((mesh,local,i,d))
            y=k.mesh(k.root+'/Yolk'+str(i),self.unit,[f[::-1] for f in wraps(35,72)],'egg')
            self.yolks.append(y)
            self.translation.append(y.AddTranslateOp(G.XformOp.PrecisionDouble))
            w=k.mesh(carrier+'/Albumen'+str(i),self.unit,[f[::-1] for f in wraps(35,72)],'albumen')
            self.white.append(w)
            stream=k.mesh(k.root+'/FlowWhite'+str(i),np.zeros((32,3)),wraps(2,16),'albumen')
            self.stream.append(stream)
        a=np.arange(160)*2*np.pi/160
        r=np.linspace(.0001,1,51)[:,None]
        self.disk=np.stack([r*np.cos(a),r*np.sin(a)],axis=2).reshape(-1,2)
        self.mix=k.mesh(k.bodies['Bowl'].path+'/Mixture',np.zeros((len(self.disk),3)),
                        wraps(51,160),'food')
        self.rough=G.PrimvarsAPI(self.mix.GetPrim()).CreatePrimvar('skinRoughness',Sdf.ValueTypeNames.FloatArray,G.Tokens.vertex)

    def draw(self,m):
        draw=self.display
        angles=tuple(e.alpha for e in m.eggs)
        if getattr(self,'angles',None)!=angles:
            pivot=np.array([0,0,.022])
            for mesh,local,i,d in self.halves:
                e=m.eggs[i]
                draw.geometry(mesh,rotate(-d*e.alpha,local-pivot)+pivot+e.offset)
            self.angles=angles
        for i,e in enumerate(m.eggs):
            y=self.yolks[i]
            draw.show(y,bool(e.blob>0))
            if e.blob>0:
                # Yolk shape is defined relative to its physical centre.
                # Its position is still read at every exposure, including
                # free fall, landing, advection and membrane failure.
                landed=e.state=='bowl'
                key=(landed,e.blob,e.radius,e.yolk,*(e.speed if landed else ()))
                if self.shape.get(('yolk',i))!=key:
                    radii=np.array([1.24,1.16,1/(1.24*1.16)]) if landed else np.array([1.,1.,1.])
                    v=self.unit*radii*e.radius*(e.blob/e.yolk)**(1/3)
                    if landed:
                        v[...,0]+=v[...,2]*e.speed[0]*2
                        v[...,1]+=v[...,2]*e.speed[1]*2
                    draw.geometry(y,v)
                    self.shape['yolk',i]=key
                draw.put(y,'translate',self.translation[i],Gf.Vec3d(*map(float,e.position(m))))
            w=self.white[i]
            draw.show(w,bool(e.white))
            if e.white:
                frac=e.white/(e.total-e.yolk)
                if self.shape.get(('white',i))!=frac:
                    draw.geometry(w,e.offset+self.unit*[.027,.020,.020*frac]-[0,0,.020*(1-frac)])
                    self.shape['white',i]=frac
            stream=self.stream[i]
            packets=[(g,p,v) for tag,g,p,v in m.flight if tag==e.white_tag]
            if not packets:
                draw.show(stream,False)
                continue
            packets.reverse()
            coords=[p for g,p,v in packets]
            rr=[np.sqrt(g*1.e-6/(1.033*np.pi*max(.001,np.linalg.norm(v)/120))) for g,p,v in packets]
            if e.white:
                coords.insert(0,e.white_origin)
                rr.insert(0,rr[0])
            else:
                coords.insert(0,coords[0]+[0,0,.003])
                rr.insert(0,.0002)
            draw.flow(stream,coords,rr,white=True)
        if m.bowl_mass<1e-5:
            self._liquid_state=None
            draw.show(self.mix,False)
            return
        dip=hydro.head(m) if m.pick_step else None
        h=dip['surface_m']-m.b['Bowl'].p[2] if dip else m.depth()+.003
        r=np.sqrt(.026**2+.118*h)
        surface=m.slurry
        key=(h,r,m.mix,surface.vortex,*surface.wake,*surface.contact)
        previous=getattr(self,'_liquid_state',None)
        # Compare all droplet data used by the exact solver, no tolerances.
        arrays=(surface.xy,surface.ids,surface.mass)
        if dip is None and previous is not None and previous[0]==key and all(np.array_equal(l,r) for l,r in zip(arrays,previous[1])):
            return
        self._liquid_state=(key,[a.copy()for a in arrays]) if dip is None else None
        height,color,rough=m.slurry.surface(m,r*self.disk)
        # Meniscus meets the faceted inner wall at its actual fill height.
        xy=self.disk*np.sqrt(.026**2+.118*(h+height))[:,None]
        if dip and dip['displaced_ml']>0.:
            hole=hydro.cutout(m,h)
            if hole is not None:
                u=np.linspace(0,1,51)[:,None,None]
                xy=((1-u)*hole+u*xy[-160:]).reshape(-1,2)
                height*=np.repeat(np.minimum(1.,u.ravel()*10),160)
        draw.show(self.mix,True)
        draw.geometry(self.mix,np.c_[xy,h+height])
        draw.color(self.mix,color)
        draw.roughness(self.mix,self.rough,rough)
