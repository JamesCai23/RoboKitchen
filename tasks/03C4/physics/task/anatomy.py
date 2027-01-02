"""03C4 measurement geometry, material axes u across, v along fillet, w through thickness."""
import numpy as np
from dataclasses import dataclass

# Dimensions start from the local proxy scale. Fourth cut follows the broader, narrowed end in shot 9.
SPECS = [
    (.154, .0400, .0295, 17,  .59, -.005),
    (.159, .0395, .0312, 19, 2.47,  .004),
    (.151, .0415, .0302, 18, 4.29,  .003),
    (.146, .0580, .0278, 16, 5.83, -.005),
]
SLICING = (1.0405013097084181, 1.029168438034913, 1.0373586992204582, 1.0464156609457373)
DENSITY = np.array([1058., 918., 1090.])  # lean, intramuscular fat and fascia, kg/m3
PARTS = ('muscle','fat','sheet','flank')
# Multi-resolution shared boundaries for fat/lean/sheet. Tissue coordinates never advance with time.
@dataclass
class Mesh:
    xyz: np.ndarray
    face: np.ndarray
    rgb: np.ndarray
    rough: np.ndarray | float
    uvw: np.ndarray | None = None
    region: np.ndarray | None = None
    block: np.ndarray | None = None

    @property
    def volume(self):
        a,b,c=self.xyz[self.face].transpose(1,0,2)
        return np.sum(np.cross(a,b)*c)/6

def triangles(n,m,flip=False):
    i=np.arange(n*m).reshape(n,m)[:-1,:-1].ravel()
    f=np.vstack((np.stack([i,i+m,i+m+1],1),np.stack([i,i+m+1,i+1],1)))
    return f[:,::-1] if flip else f

def join(items):
    n=0
    rows=[]
    for a in items:
        rows.append(a.face+n)
        n+=len(a.xyz)
    def cat(k):
        if getattr(items[0],k) is None:return None
        return np.concatenate([np.broadcast_to(getattr(a,k),(len(a.xyz),3) if k in ('rgb','xyz','uvw') else (len(a.xyz),)) for a in items])
    return Mesh(cat('xyz'),np.concatenate(rows),cat('rgb'),cat('rough'),cat('uvw'),cat('region'),cat('block'))

class Cut:
    def __init__(self,i):
        self.i=i
        self.length,self.width,self.height,self.n,self.phase,self.lean=SPECS[i]
        self.key=f'fillet_{i+1:02d}'
        rng=np.random.default_rng(30401+i)
        self.edges=np.linspace(0,1,self.n+1)
        self.edges[1:-1]+=rng.uniform(-.146,.146,self.n-1)/self.n
        self.fat=rng.uniform(.00040,.00192,self.n+1)
        self.fat[[0,-1]]=0

    def lamella(self,u,v,w):
        """Tapered secondary sheets peel away from the leading septum.
        Exact vanishing on either axial boundary keeps measured patches joined.
        """
        j=np.clip(np.searchsorted(self.edges,v,side='right')-1,0,self.n-1)
        t=np.clip((v-self.edges[j])/(self.edges[j+1]-self.edges[j]),0.,1.)
        p=j*2.39996+self.phase
        lateral=u-.44+.29*np.sin(p+.7*w)
        h=.5+.5*np.cos(3.1*lateral+.9*w+p)
        mouth=.13+.66*h+.072*np.sin(p+6.5*w+7.2*u)
        divide=.5+.5*np.sin(7.4*lateral-4.2*w+p)
        scale=.038+.068*(1-h)+.014*divide
        fork=np.exp(-((t-mouth)/scale)**2)
        capillary=np.exp(-((t-mouth+.25*divide)/(.037+.028*divide))**2)
        rim=.5+.5*np.sin(4.7*u+3.8*w+1.8*p)
        taper=np.minimum(1.,8*t)*np.minimum(1.,7*(1-t))
        return taper*(.17+.83*rim)*(.741*fork+.48*capillary*divide**1.57)
    def strand(self,u,v,w):
        # Long unidirectional bundles bend round the near-horizontal muscle fans.
        p=self.phase
        return (89*u+36*w-83*v+4.7*np.sin(4.3*u+12*v+p)+
                1.26*np.sin(8*w-12*u+p)+.53*np.sin(18*u-29*v+3*p))
    def end_fascia(self,u,v,w):
        """Secondary connective planes continue as oblique splays into adjacent flakes.
        A common 3D field supplies displacement, tissue class, mass and conductivity.
        """
        p=self.phase
        x=2*u-1
        # Long slanted laminae, not a nested end-cap decal. A single sectioning
        # coordinate determines lipid density everywhere, including both split faces.
        # The four pieces are sampled at different offsets along the animal.
        bend=.28*np.sin(3.3*v+p)+.21*np.cos(2.9*w+1.6*p)
        slope=(.91*np.cos(.87*p+1.4*v)+.89*np.sin(4.2*v+p))
        sigma=.6+.23*np.sin(3.8*v+2*p)
        field=(3.45+.83*np.cos(2.7*v+p))*w+slope*x+sigma*(x-bend)**2
        field+=.202*x*np.sin(5*w+2.1*p)+.227*np.sin(4.9*u+1.7*w+8*v+p)
        field+=.058*np.sin(13*u-11*w+12*v+2.6*p)+.031*np.cos(12*w+15*u-9*v+p)
        phase=field+5.35*v+.77*np.sin(7.1*v+1.62*p)+1.21*p
        band=.5+.5*np.cos(8.7*w+4*u+4.5*v+p+1.09*np.cos(14*u-9*v))
        width=.045+.086*band
        offset=phase-np.round(phase)
        # A division of the connective sheet encloses a tapered lipid pocket.
        fork=np.maximum(np.sin(4*u+7*w-5*v+.7*p),0)**2
        split=np.exp(-((offset-.204*fork-.031)/(.035+.024*band))**2)
        membrane=np.exp(-(offset/width)**2)
        optical=.24*np.exp(-(offset/.205)**2)
        plane=np.minimum(.98,.71*membrane+.43*split*fork+optical)
        root=np.exp(-((w-.175-.115*np.cos(x*2.6+p))/.059)**2)*np.exp(-((x+.56)/.35)**2)
        strength=.245+.72*np.exp(-np.minimum(v,1-v)*10.)+.20*(1-w)**2
        branch=self.lamella(u,v,w)
        return np.clip(strength*(plane*(.58+.42*band)+.69*root)+branch,0,1)

    def xyz(self,u,v,w):
        """Map to metres. V-shaped myosepta sweep through the muscle and reverse at the flank."""
        p=self.phase
        x=2*u-1
        a=np.pi*v
        # Changing curvature and angle rather than straight parallel banding.
        corner=.30*np.cos(1.4*a+p*.64)+.19*np.sin(3.1*w+p)+.055*np.sin(13*v+2.3*p)
        chevron=np.sqrt((x-corner)**2+.014)-np.sqrt(corner**2+.014)
        turn=np.sin(1.31*a+.81*p+.61*w+.095*np.sin(8*v+.81*p))
        sweep=.0137*turn*x+.0101*(1-.56*turn**2)*chevron+.00152*np.sin(4*u+5*v+p)
        sweep+=.00071*np.sin(21*v+4*u+1.7*w+p)+.00029*np.sin(43*v+2*x-3*w+p)
        # Displace each myoseptum by a continuous field also present on the cut ends.
        sweep+=.00095*np.sin(45*v+4*u+1.13*w+p)+.00046*np.cos(73*v-5*u+4.3*w+1.8*p)
        warp=.65+.35*np.sin(a)
        Y=self.length*(v-.5)+warp*sweep+.0085*(w-.5)*np.sin(1.6*a+p+.5*x)+.00125*np.sin(5*w+x+2.3*a)
        # Oblique knife release, with different pressure on heel and tip.
        end=np.exp(-8*np.minimum(v,1-v))
        Y+=end*(.0021*(w-.4)*np.sin(1.5*p+v*2)+.00116*np.cos(4*u+4*w+2*p+v))
        Y+=(1-2*v)*end*(.00121*x**6+.00089*w**7+.00049*(1-w)**8)
        # Fine interleaving of fascia changes the physical end relief and face normals.
        Y+=.000070*self.end_fascia(u,v,w)*np.sin(3.17*v+self.phase)
        Y+=.00016*(np.sin(10*w+16*u+2*x+p)+.54*np.cos(14*w+27*u+11*v))*np.exp(-13*np.minimum(v,1-v))
        seam=v
        branch=self.lamella(u,seam,w)
        grain=self.strand(u,seam,w)
        relief=(.000073*np.sin(grain)+.000028*np.sin(1.61*grain+2.3*w+1.4*p))
        relief*=.38+.62*np.sin(4.4*u+29*seam+p)**2
        Y+=(2*seam-1)*end*relief
        v=np.clip(Y/(self.length+.018)+.5,0,1)
        a=np.pi*v
        narrow=(.42/(1+np.exp(-(v-.665)*21)) if self.i==3 else (.196+.091*np.sin(p))*(v if self.i!=1 else 1-v)**1.7)
        width=self.width*(1-narrow+.033*np.sin(2*a+p)+.016*np.sin(7*a-p))
        half=.5*width*(1-.055*w**7-.063*(1-w)**8+.028*np.sin(np.pi*w)-.046*end**1.15)
        X=half*x+.0022*np.sin(1.8*a+p)+self.lean*(v-.5)+.00075*(w-.5)*np.cos(3*a+p)
        # Flank bevel and smooth ventral dome. Keep a support patch underneath.
        taper=v if self.i!=1 else 1-v
        height=self.height*(.969+.065*np.sin(1.5*a+.4*p)-.385*taper**2.5-.16*(1-taper)**6)
        height*=1-.137*x*x-.052*x**12-.032*end**1.27+.086*x*np.sin(2*a+p)+.014*np.sin(10*a+2*x+p)+.0047*np.cos(34*a+3*x+p)
        if self.i==3:height*=1-.12*v**3
        furrow=np.exp(-((seam-self.edges[np.abs(seam[...,None]-self.edges).argmin(-1)])*self.n/.099)**2)
        Z=height*w+(w**4)*(1-.93*x**4)*(.000017*np.sin(51*x+157*v+p+2*np.sin(21*v+3*x))+
            .000042*np.sin(201*v+15*x+1.71*np.cos(9*x-13*v))-.000109*furrow)
        Z+=w**5*(1-.87*x**6)*(relief+.000151*branch)
        X+=x**7*(relief+.000096*branch)*np.sin(np.pi*w)
        X+=x**7*(1-.90*w**5)*(.000045*np.sin(132*w+298*v)+.000044*np.sin(53*w+87*v+p)+.00008*np.sin(6*w+78*v+p))
        # Lateral ridges share the same fascial centre as the top furrow.
        X-=.00011*x**7*furrow*np.sin(np.pi*w)
        # Blade trim is measured from signed volume at the original lot weights.
        X*=SLICING[self.i]
        return np.stack([X,Y,Z],-1)

    def skin(self,detail=1):
        """Closed exterior plus paired, identically sampled internal surfaces, one per flake."""
        cells=[]
        nx=52*detail+1
        nz=42*detail+1
        # Physical fascia at left margin of each flake, marbling following it into the flank.
        for j,(a,b) in enumerate(zip(self.edges,self.edges[1:])):
            ratio=self.fat[j]/self.length/(b-a)
            t=np.r_[0,.016, np.linspace(.024,.94,10*detail),1.] if j==0 else np.r_[0,.014,ratio*.38,ratio*.78,ratio,np.linspace(ratio+.018,.96,9*detail),1.]
            X=np.linspace(0,1,nx)
            Z=np.linspace(0,1,nz)
            for fixed,val,s,r,flip in [(2,1,X,t,False),(2,0,X,t,True),(0,0,t,Z,True),(0,1,t,Z,False),(1,0,X,Z,False),(1,1,X,Z,True)]:
                I,J=np.meshgrid(s,r,indexing='ij')
                local=[I.ravel(),J.ravel()]
                local.insert(fixed,np.full(I.size,val,dtype=float))
                u,l,w=local
                # Vary actual thickness at common local coordinates through both cut sides.
                var=1+.332*np.sin(6*u+3.7*w+2.03*j+self.phase)+.23*np.sin(6*w-4*u+1.8*j)+.096*np.sin(17*u+14*w+j)
                v=a+(b-a)*np.where(l<=ratio,l*var,l+ratio*(var-1)*(1-l)/(1-ratio))
                # Give paired boundaries the same coordinate bit for bit.
                v=np.where(l==1,b,np.where(l==0,a,v))
                pos=self.xyz(u,v,w)
                tissue=np.where((l<=.014)&(j>0),2,np.where((l<=ratio)&(j>0),1,3 if fixed==0 else 0)).astype(np.int32)
                tissue=np.where((l==1)&(j<self.n-1),2,tissue).astype(np.int32)
                if fixed==1 and ((j>0 and val==0) or (j<self.n-1 and val==1)):
                    # Fibred collagen on paired internal walls, with discontinuous fat pockets.
                    tissue=np.where(np.sin(11*u+3*w+j+val)*np.cos(9*w-2*u)>.69,1,2).astype(np.int32)
                # Pigment is linear albedo. The cool red and short blue wavelengths are
                # intentionally stronger than in the early yellow-orange material.
                phase=self.phase
                hue=phase+u*14+v*41
                tissue_arc=self.end_fascia(u,v,w)
                grain_angle=self.strand(u,v,w)
                end=np.exp(-11*np.minimum(v,1-v))
                # Tangled fibre bundles share one flow direction. Suppress
                # the old intersecting harmonic on the glancing crown.
                flow=self.fan(u,v,w)
                fibre=(1-end)*(.76*np.sin(grain_angle+.9*np.cos(4*w+13*v+phase)))+end*flow
                mottling=.057*np.sin(8*u-16*v+phase)+.058*np.sin(11*w+hue)+(.047+.089*end)*fibre
                mottling+=.019*np.sin(64*v+5*u+17*w+np.sin(hue))
                vein=np.exp(-((w-.24-.086*np.sin(v*11+phase))/.071)**2)*np.exp(-((u-.18)/.22)**2)
                flank=(1-w)**2*(.39+.26*np.sin(15*v+4*u))+.24*(1-u)**4
                lean=np.tile([.914,.121,.056],(len(v),1))
                lean[:,1]+=.025*np.sin(phase+v*6)+.020*(1-w)
                lean[:,0]+=.031*np.sin(4*phase+2.6*(j+l))
                lean+=flank[:,None]*np.array([.049,.068,.045])-vein[:,None]*np.array([.28,.061,.017])
                # Secondary fibres cross the end cut and continue under the seam into
                # its paired face. Thin lipid strands branch from the thicker band.
                branch=.076*((.5+.5*np.sin(19*w+13*u+14*v+np.sin(4*u+phase)))**16)
                fine=.115*((.5+.5*np.cos(grain_angle))**6)
                membrane=np.array([.988,.611,.412])
                # Thinner, interrupted traces where the closed fascia
                # reaches a transverse knife face. The 3-D connective
                # field still supplies the material and its coordinates.
                ridge=np.maximum(0.,flow)**2
                cut_trace=tissue_arc**1.7*(.65+.27*ridge)
                split=.17*np.maximum(0.,np.cos(11*w+9*u+3*phase))**2*ridge
                weight=np.minimum(.94,1.06*((1-end)*tissue_arc+end*cut_trace)+
                                  (1-end)*(.61*branch+.63*fine)+end*split)
                # Each physical interface has two traces. Evaluate the very
                # same oblique sheet across both adjacent muscle pieces. Optical
                # falloff in the thin rear trace is shorter than on the lipid side.
                for sheet in (j,j+1):
                    if sheet==0 or sheet==self.n:continue
                    if sheet==j:
                        depth=l/ratio
                        cut_off=1.-l**8
                    else:
                        depth=(v-b)*self.length/self.fat[sheet]
                        cut_off=1.-(1.-l)**8
                    dapple=.5+.5*np.sin(5*u+5.3*w+2.52*sheet+.57*phase+.77*np.cos(8*u-3*w))
                    fade=(.053+.91*dapple**.9)*(.66+.34*np.sin(2.2*sheet+13*u-7*w)**2)
                    fade*=.19+.81*(.5+.5*np.cos(6.3*u+8.9*w+1.17*sheet+phase))**.6
                    peak=.38+.37*np.sin(6*u-3*w+2.32*sheet)+.13*np.sin(21*u+9*w+sheet)
                    strands=np.exp(-((depth-peak)/(.26+.29*dapple))**2)
                    outline=np.exp(-((depth-.032)/.108)**2)
                    glow=(.036+.071*dapple)*np.exp(-(depth*.82)**2)
                    weight=np.maximum(weight,cut_off*(fade*(strands+.31*outline)+glow))
                if fixed==1 and not ((j==0 and val==0) or (j==self.n-1 and val==1)):
                    # Moist muscle separates along a striated collagen sheet.
                    # Its wet interior is progressively exposed only by physical work.
                    comb=.5+.5*np.cos(105*u-28*w+2*np.sin(8*w+phase)+.74*np.sin(16*u+j+val))
                    interior=np.minimum(u*(1-u),w*(1-w))
                    soft=1-np.exp(-48*interior)
                    weight=np.maximum(weight,soft*(.21+.23*(tissue==1)+.142*comb+.19*tissue_arc))
                tissue=np.where(tissue_arc>.55,1,tissue).astype(np.int32)
                weight=np.clip(weight,0,.95)**1.38*(.935+.065*np.sin(grain_angle))
                # Resolve the individual fibres crossing the transverse cut.
                # The same field wraps continuously around its rim. Fade out
                # over 3 mm, well before the first internal septum.
                depth=np.minimum(v,1.-v)*self.length
                trim=np.maximum(0.,1.-depth/.003)**2
                if trim.any():
                    bundles=.5+.5*np.cos(.78*grain_angle+1.6*flow+.88*np.sin(7*u-9*w+phase))
                    weight+=trim*(.29*tissue_arc*(.41+.59*bundles)+.094*bundles**5-.11*weight)
                    weight=np.minimum(weight,.95)
                    lean*=1.-trim[:,None]*(.062+.045*(1.-bundles[:,None]))
                base=lean+(membrane-lean)*weight[:,None]
                base=np.clip(base*(1+mottling[:,None]),.004,1.)
                rough=np.clip(.214+mottling*.23-.082*weight+.037*np.cos(46*v+8*u+3*w)-.025*fibre,.110,.36)
                cells.append(Mesh(pos,triangles(len(s),len(r),flip),base,rough,np.stack([u,v,w],-1),tissue,np.full(len(u),j,np.int32)))
        m=join(cells)
        self.striate(m)
        from .fibrils import septum
        septum(self,m)
        return m

    def fan(self,u,v,w):
        # Direction changes with muscle curvature across the knife cut.
        p=self.phase
        curve=(62*u-24*w+14*v+9*np.sin(3.3*u+2.4*w+v+p)
               +1.78*np.sin(10*w-7*u+4*v+1.7*p)+1.25*np.cos(18*u+13*w+3*v))
        density=.71+.22*np.sin(26*u+12*w+p)+.14*np.cos(13*u+8*w+1.3*p)
        return density*(np.sin(curve)+.41*np.sin(1.56*curve+.7*np.cos(7*w+p)))

    def striate(self,m):
        # Resolve torn bundles on the two knife cuts, with a signed-volume
        # neutral displacement along y. The original 3-myotome contact
        # hull is preserved. Only vertices inside its support planes move.
        from scipy.spatial import ConvexHull
        u,v,w=m.uvw.T
        for end,block in [(0,0),(1,3*((self.n-1)//3))]:
            at=(v==end)&(m.xyz[:,2]>.0048)&(u>.014)&(u<.986)&(w<.997)
            index=np.flatnonzero(at)
            region=(m.block>=block)&(m.block<block+3)&(m.xyz[:,2]>.0034)
            planes=ConvexHull(m.xyz[region]).equations
            # Use the actual plane offsets. Retain all extreme vertices,
            # identical cut rims and the common underside partitions.
            clear=np.full(len(index),np.inf)
            for start in range(0,len(planes),128):
                test=planes[start:start+128]
                d=-(m.xyz[index]@test[:,:3].T+test[:,3])
                clear=np.minimum(clear,d.min(1))
            fade=np.clip((clear-.000070)/.000142,0.,1.)
            fade*=np.clip(33*np.minimum(u[index],1-u[index]),0.,1.)
            focus=m.face[at[m.face].any(1)]
            a,b,c=m.xyz[focus].transpose(1,0,2)
            weight=np.cross(b-a,c-a)[:,1]
            gradient=np.bincount(focus.ravel(),np.repeat(weight,3),minlength=len(u))[index]
            fibre=self.fan(u[index],v[index],w[index])
            # Keep the signed volume of each knife end while giving muscle
            # bundles and connective strands different depths inside the hull.
            lipid=self.end_fascia(u[index],v[index],w[index])
            profile=(2*end-1)*(.56*fibre+.78*lipid)
            room=fade*np.minimum(.00019,.85*np.maximum(clear,0.))
            if abs(room@gradient)<1.e-15:continue
            profile-=((room*gradient)@profile)/(room@gradient)
            delta=room*profile/max(1.,np.max(abs(profile)))
            if np.any(abs(delta)>clear.clip(min=0.)+1.e-12):raise ArithmeticError('cut hull')
            m.xyz[index,1]+=delta

    def measure(self):
        # Curved volumes integrated from the actual exterior winding, shared partitions cancel.
        m=self.skin()
        v=m.volume
        t=(np.arange(26)+.5)/26
        sample=self.end_fascia(*np.meshgrid(t,t,t,indexing='ij')).mean()
        fat_fraction=np.sum(self.fat)/self.length+.26*sample
        fascia_fraction=.000125*(self.n-1)/self.length
        fractions=np.array([1-fat_fraction,fat_fraction-fascia_fraction,fascia_fraction])
        kg=fractions*v*DENSITY
        return dict(id=self.key,volume_m3=float(v),mass_kg=float(kg.sum()),tissue_kg=kg.tolist(),extent_m=np.ptp(m.xyz,axis=0).tolist(),myotomes=self.n)

def allocation():
    return [Cut(i).measure() for i in range(4)]
