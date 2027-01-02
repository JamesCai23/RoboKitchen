"""Parametric tissue in SI. Axis s runs from the exposed neck to the shell.
Local +Y is ventral, local +Z is the second searing face. Each row tracks
the same material through heating. No authored terminal shapes.
"""
from dataclasses import dataclass
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

IDS=tuple(f"shrimp_{i:02d}" for i in range(1,15))
SEED=260103
DENSITY={'muscle':1050.,'tail':1230.,'vein':1010.}
CP={'muscle':3600.,'tail':2200.,'vein':3750.}
N=6
TAU=np.pi*2

@dataclass
class Surface:
    name:str
    xyz:np.ndarray
    faces:np.ndarray
    rgb:np.ndarray
    station:np.ndarray
    layer:np.ndarray
    roughness:np.ndarray
    opacity:np.ndarray
    kind:str

    def solid(self):
        shell=trimesh.Trimesh(self.xyz,self.faces,process=False)
        if not shell.is_winding_consistent or not shell.is_watertight:
            raise ValueError('open '+self.name)
        if shell.volume<0:
            self.faces=self.faces[:,::-1].copy()
            shell.invert()
        if shell.volume<=0:raise ValueError('volume '+self.name)
        return shell

def tube(name,p,rgb,s,z,rough,opacity,kind):
    # Closed ends use the actual edge rings. The exposed neck includes an
    # inset, scalloped annulus so the first cut carries the fibre profile.
    n,m,_=p.shape
    a=np.arange((n-1)*m,dtype=np.int32)
    b=a//m*m+(a+1)%m
    edge=np.arange(m,dtype=np.int32)
    prev=(edge+1)%m
    end=(n-1)*m
    one=np.full(m,n*m,dtype=np.int32)
    f=np.concatenate([np.stack(x,axis=1) for x in
        [(a,b,a+m),(a+m,b,b+m),(one,prev,edge),(one+1,end+edge,end+prev)]])
    def attr(x,nc=0):
        suffix=(nc,) if nc else ()
        v=np.broadcast_to(x,(n,m)+suffix)
        return np.concatenate([v.reshape((-1,)+suffix),v[[0,-1]].mean(axis=1)])
    surface=Surface(name,attr(p,3),f,attr(np.clip(rgb,0.004,1),3),
                    np.clip((attr(s)*N).astype(int),0,N-1),
                    (np.clip(np.rint(2+2*attr(z)).astype(int),0,4) if kind=='embedded' else np.where(attr(z)>0,4,0)),
                    attr(rough),attr(opacity),kind)
    surface.solid()
    return surface

def anglegrid(m):
    return TAU*np.arange(m)[None,:]/m

class Spec:
    def __init__(self,idx):
        self.idx=idx
        rng=np.random.default_rng(SEED+idx)
        self.length=rng.uniform(.060,.069)
        self.width=rng.uniform(.0091,.01045)
        self.half=rng.uniform(.00565,.0064)
        self.turn=rng.uniform(1.45,1.94)
        self.phase=rng.uniform(0,TAU,(6,))
        self.asym=rng.uniform(-.12,.12,6)
        self.tint=rng.uniform(.88,1.06)
        self.flare=rng.uniform(.31,.41)
        self.seam=np.r_[0,np.cumsum(rng.uniform(.91,1.09,N))]
        self.seam/=self.seam[-1]

    def frame(self,conversion):
        s=(np.arange(240)+.5)/240
        set_=np.interp(s,(np.arange(6)+.5)/6,conversion)
        bend=self.turn*(.79+.5*s+.14*np.sin(TAU*s+self.phase[0]))+2.43*set_*(1.26-.52*s)
        theta=np.r_[0,np.cumsum(bend)/240]-self.turn*.39
        h=.5*(theta[:-1]+theta[1:])
        ds=self.length/240*(1-.132*set_)
        x=np.r_[0,np.cumsum(ds*np.cos(h))]
        y=np.r_[0,np.cumsum(ds*np.sin(h))]
        return x,y,theta

    def surfaces(self,extent=None,brown=None,film=None,water=None,indent=None,pull=0.):
        extent=np.zeros((N,5)) if extent is None else extent
        brown=np.zeros((N,2)) if brown is None else brown
        film=np.zeros((N,2)) if film is None else film
        water=np.ones((N,2)) if water is None else water
        indent=np.zeros((N,2)) if indent is None else indent
        mean=extent.mean(1)
        xx,yy,th=self.frame(mean)
        grid=np.linspace(0,1,len(xx))
        def local(s,y,z):
            theta=np.interp(s,grid,th)
            x=np.interp(s,grid,xx)+self.length*(s-np.clip(s,0,1))*np.cos(theta)
            v=np.interp(s,grid,yy)+self.length*(s-np.clip(s,0,1))*np.sin(theta)
            return np.stack(np.broadcast_arrays(x-y*np.sin(theta),v+y*np.cos(theta),z),axis=-1)
        def section(s):
            return np.interp(s,[0,.05,.2,.38,.55,.74,.95,1],[.73,.96,1,.985,.91,.78,.50,.45])
        def radius(s,a):
            u=np.interp(s,self.seam,np.arange(7))+.09*np.cos(a+.21)+.028*np.sin(4*a+s*11)
            seg=np.floor(u).astype(int).clip(0,5)
            band=np.exp(-np.square(np.sin(np.pi*u)/.216))
            gain=section(s)*(1-.098*band+.023*np.sin(TAU*u+.4)+.045*np.cos(3*a+s*7)
                 +.019*np.sin(7*a+2.6*s+self.phase[3])+.28*self.asym[seg]
                 +.009*.9*np.sin(93*s+6*a+self.phase[2])+.007*np.cos(141*s+13*a)
                 +.013*np.sin(39*s-2*a+self.phase[5]))
            r=self.width*gain*(1+.036*mean[seg])
            groove=np.exp(-np.square(np.sin((a-np.pi-.04*np.cos(19*s))/2)/.073))
            y=r*np.cos(a)*(1-.16*groove)
            side=(np.sin(a)>0).astype(int)
            z=self.half*gain*np.sin(a)*(1+.056*mean[seg])*(1-indent[seg,side])
            z+=.00025*np.sin(7*s+self.phase[1])
            return y,z,r,seg,side,band
        a=anglegrid(56)
        s=np.linspace(0,1,109)[:,None]
        y,z,r,seg,side,band=radius(s,a)
        # Banding and microstriae follow body coordinates. Values are linear.
        gloss=film[seg,side]
        wet=water[seg,side]
        cooked=extent[seg,np.where(np.sin(a)>0,4,0)]
        stria=np.sin(28*a+10*s+2*np.sin(5*a+s*14))*.024+np.sin(213*s+3*a)*.018
        raw=np.array([.337,.364,.359])*self.tint
        protein=np.array([.981,.939,.868])
        blush=np.array([.949,.218,.057])
        red=np.clip((.56*band+.36*s**3+.26*np.maximum(-np.cos(a),0))*(.23+.77*cooked),0,.86)
        colors=raw+(protein-raw)*cooked[...,None]
        colors+=(red*(1-.21*cooked))[...,None]*(blush-colors)
        browning=brown[seg,side]*np.clip((abs(np.sin(a))-.43)*2.3,0,1)
        crust=np.clip((.52+.32*np.sin(61*s-5*a+self.phase[2])+.23*np.cos(13*a-89*s))*browning,0,1)
        colors+=crust[...,None]*(np.array([.53,.184,.033])-colors)
        # Irregular pigment follows the myomere creases, increasing
        # with protein set at the outside. The cut taper has a pale end.
        freckle=.5*np.sin(99*s+11*a+self.phase[2])+.33*np.sin(271*s+22*a)+.19*np.cos(14*a+18*s)
        marbling=(.5+.5*np.cos(27*s+3*a+self.phase[4]))*(.5+.5*np.sin(9*a-61*s))
        pigment=(.32*marbling+.1*np.maximum(freckle,0)+.32*band+.21*np.maximum(0,s-.63))*(.34+.66*cooked)
        colors+=(blush-colors)*(pigment*(1-.36*cooked))[...,None]
        colors+=np.array([.07,.085,.091])*np.maximum(0,.92-.8*cooked-marbling)[...,None]
        colors*=1+(stria+.078*freckle+.043*np.sin(8*a-26*s)-.14*band)[...,None]
        colors+=np.clip((crust-.08)*2.7,0,.9)[...,None]*(np.array([.365,.115,.022])-colors)
        # Semi-translucent grey-green saddle at the recess. The pale
        # paired borders and transverse fibre striations remain after pull.
        arc=np.sin(.5*(a-np.pi-.04*np.cos(19*s)))
        recess=np.exp(-(arc/.143)**2)
        border=np.exp(-((abs(arc)-.186)/.061)**2)
        ridge=np.exp(-((np.sin(a*3+5.5*s+1.6*np.cos(9*s)))/.2)**2)
        cords=np.cos(152*s+6.4*np.sin(4*a)+2*np.cos(8*s+self.phase[5]))
        colors+=((.83-cooked*.6)*recess)[...,None]*([.113,.087,.069]-colors)
        colors+=(.125*border+.054*ridge+.034*cords)[...,None]*([.963,.833,.734]-colors)
        colors+=((1.-cooked)*(.4+.6*marbling))[...,None]*[-.036,.011,.047]
        # Blue-grey striated translucent tissue and discontinuous
        # silvery reflections from the longitudinal myofibrils.
        ice=.5+.5*np.cos(102*s+5*a+np.sin(89*s+4.2*a+self.phase[1]))
        colors+=(1.-cooked[...,None])*(.07+.083*ice[...,None])*([.546,.631,.613]-colors)
        p=local(s,y,z)
        nick=.00058*np.cos(a*5+self.phase[4])+.00023*np.sin(11*a)
        p[0,:,:2]+=np.stack([nick*np.cos(th[0]),nick*np.sin(th[0])],axis=-1)[0]
        inner=p[:1].mean(axis=1,keepdims=True)+.53*(p[:1]-p[:1].mean(axis=1,keepdims=True))
        inner[:,:,:2]+=.00046*np.array([np.cos(th[0]),np.sin(th[0])])
        def prepend(v):return np.concatenate([v[:1],v])
        body=tube('muscle',np.concatenate([inner,p]),np.concatenate([colors[:1]*1.11,colors]),
                  prepend(s),prepend(np.sin(a)+0*s),prepend(np.clip(.307-.14*wet-.072*gloss+.11*crust+.063*freckle,.075,.46)),
                  prepend(.71+.29*cooked),'muscle')
        yield body
        # Embedded non-additive fascicles. Each follows an oblique fibre arc,
        # carried by the parent tissue rather than an extra rigid body.
        q=anglegrid(9)
        u=np.linspace(.003,.98,37)[:,None]
        for j in range(7):
            phi=j*TAU/7+.28*np.sin(11*u+self.phase[5])+.5*u
            co=np.interp(u,(np.arange(6)+.5)/6,mean)
            radius_y=self.width*section(u)
            radius_z=self.half*section(u)
            fibril=(.128+.025*np.sin(31*u+j))*np.sqrt(1-.67*u)
            yp=radius_y*(.46*np.cos(phi)+fibril*np.cos(q))
            zp=radius_z*(.46*np.sin(phi)+fibril*np.sin(q))+.00025*np.sin(7*u+self.phase[1])
            shade=np.array([.555,.438,.369])+co[...,None]*np.array([.324,.37,.34])
            yield tube('fascicle_%d'%j,local(u,yp,zp),shade,u,zp/radius_z,.31,.94,'embedded')
        # The cord is seated inside the recessed line. Pull from the middle
        # displaces neighbouring stations proportionally as tension spreads.
        u=np.linspace(.018,.95,73)[:,None]
        q=anglegrid(10)
        a=np.pi+.04*np.cos(19*u)
        y,z,_,_,_,_=radius(u,a)
        d=.00037*(1+.14*np.sin(26*u+self.phase[4]))
        lift=pull*np.exp(-np.square((u-.37)/(.09+min(pull*8,.63))))
        vein=local(u,y-d*.88+d*np.cos(q)-lift,z+d*np.sin(q))
        fleck=.5+.27*np.sin(113*u+1.1*np.cos(q)+self.phase[2])+.19*np.cos(41*u-2*q)
        tissue=np.array([.039,.018,.011])+fleck[...,None]**2*[.235,.137,.059]
        yield tube('vein',vein,tissue,u,0,.142+.061*fleck,.949,'vein')
        # Four uropods around an elongated central telson. Shell facets grow
        # out of paired hinges. Distal veins form ribs in the lamina itself.
        u=np.linspace(0,1,26)[:,None]
        q=anglegrid(18)
        hot=mean[-1]
        for j in range(-2,3):
            length=(.018+.0029*np.cos(j*4.2+self.phase[-1]))*(1-.09*abs(j))
            s=1+u*length/self.length
            spread=.00164+self.flare*u*.0072
            w=(.00071+.00121*np.sin(np.pi*u*.87))*(1-.82*u**9)
            w*=1+.14*np.sin(5*u+1.73*j+self.phase[2])
            rib=.00007*np.sin(11*np.cos(q)+1.4*u)
            y=j*spread+w*np.cos(q)+.0015*np.sin(u*2.1)*u+.00034*u*np.sin(j*4+self.phase[1])
            z=(.00083-.00062*u)*np.sin(q)+rib-.00107*j*u+.00037*np.cos(u*5+j)
            col=np.array([.39,.143,.121])+hot*np.array([.49,.019,-.079])
            tint=(1-.54*u**3-.30*np.abs(np.sin(5*np.cos(q)+u))**12+.09*np.sin(21*u+j)+.11*np.sin(5*q+u*3+self.phase[3]))
            yield tube('telson' if j==0 else 'uropod_%s%d'%('a' if j<0 else 'b',abs(j)),
                       local(s,y,z),col*tint[...,None],s,z/.002,.112,.67+.22*hot,'tail')

def measure(parts):
    """Parallel axis theorem, independent of transform and nominal proxy."""
    components=[]
    for p in parts:
        if p.kind=='embedded':continue
        tri=p.solid()
        tri.density=DENSITY[p.kind]
        components.append((p,tri))
    kg=sum(mesh.mass for _,mesh in components)
    center=sum(mesh.mass*mesh.center_mass for _,mesh in components)/kg
    inertia=np.zeros((3,3))
    records={}
    for p,mesh in components:
        a=mesh.center_mass-center
        inertia+=mesh.moment_inertia+mesh.mass*(np.eye(3)*np.dot(a,a)-np.outer(a,a))
        records[p.name]=dict(volume_m3=mesh.volume,mass_kg=mesh.mass,heat_capacity_J_K=mesh.mass*CP[p.kind])
    eig,q=np.linalg.eigh(inertia)
    q[:,2]*=np.linalg.det(q)
    return dict(mass_kg=kg,center_m=center.tolist(),inertia_kg_m2=inertia.tolist(),
                diagonal_kg_m2=eig.tolist(),rotation_xyzw=Rotation.from_matrix(q).as_quat().tolist(),
                components=records,heat_capacity_J_K=sum(v['heat_capacity_J_K'] for v in records.values()))

def stock():
    for i,uid in enumerate(IDS):
        spec=Spec(i)
        parts=list(spec.surfaces())
        yield uid,spec,parts,measure(parts)
