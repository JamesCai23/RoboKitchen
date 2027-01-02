"""Wet muscle and coconut emulsion in material coordinates. All lengths in m."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .surfaces import Scene as Original, blend, tint, rz, surface, bowls, solid, trim
from .basin import fill


def blur(field, axial, azimuth):
    # Never smear one cut end into the other. Wrap around the strip.
    return gaussian_filter(field, (axial, azimuth)+(0,)*(field.ndim-2),
                           mode=('nearest','wrap')+('nearest',)*(field.ndim-2))


def outward(q):
    area = np.cross((np.roll(q,-1,axis=1)-np.roll(q,1,axis=1))*.5, np.gradient(q,axis=0))
    weight = np.linalg.norm(area,axis=-1)
    n = area/np.maximum(1.e-13,weight)[...,None]
    n[0] = [-1,0,0]
    n[-1] = [1,0,0]
    return n,weight


def field(q,seed,scale):
    # Stationary, non-axial variation through shoulder, cut and perimeter.
    x,y,z = np.moveaxis(q/scale,-1,0)
    return (.43*np.sin(x+1.24*y-.74*z+seed+.75*np.cos(y+z))+
            .34*np.cos(1.42*x-.7*y+z-seed)+
            .23*np.sin(.72*x-.42*y-1.65*z+seed*3+.61*np.sin(1.4*x)))


def join(parts):
    # Original rings go from the first cut centre to its rim, along
    # the breast, then from the far rim down to the other cut centre.
    body, left, right = parts
    return np.concatenate([left[:-1],body,right[1:]])


def closed_volume(p):
    # The two end rings collapse to the respective cap centres.
    a=p[:-1];b=np.roll(a,-1,axis=1);c=p[1:];d=np.roll(c,-1,axis=1)
    return abs(np.einsum('ijk,ijk->',a,np.cross(b,c))+np.einsum('ijk,ijk->',b,np.cross(d,c)))/6.

def flesh(batch,j,load):
    # Use the actual r69 mesh and temperature samples in the strip's rest
    # frame. The mechanical hull, raw strip and all trajectories stay r69.
    old = Original(batch)
    old.chicken(j,np.zeros(3),0.)
    pieces = old.groups['wet_cut']
    body,left,right = (part[0].reshape(-1,108,3) for part in pieces)
    colour = join([part[2].reshape(-1,108,3) for part in pieces])
    temp = join([part[3].reshape(-1,108) for part in pieces])
    u = np.linspace(-1.,1.,len(body))[:,None]
    # Soften small clefts, keeping the cut's bend, taper, and cross-sectional
    # area. Collapse the fine spikes at both torn ends as the fibres hydrate.
    relaxed = blur(body,.70,1.75)
    def section(ring):
        y,z = ring[...,1],ring[...,2]
        return np.sum(y*np.roll(z,-1,axis=1)-z*np.roll(y,-1,axis=1),axis=1)
    centre = relaxed[...,1:].mean(axis=1,keepdims=True)
    scale = np.sqrt(section(body)/section(relaxed))
    relaxed[...,1:] = centre+(relaxed[...,1:]-centre)*scale[:,None,None]
    relief = field(relaxed,3.73*j+.2,.0038)
    fold = field(relaxed,1.87*j+2.,.0018)
    # Variable oblique knife cuts, tapered cross sections and a torn flank.
    phi=np.arange(108)[None,:]*(np.pi/54.)+.24*u*np.sin(j+1.2)
    split=np.exp(-12*(1.-np.cos(phi-1.46-.52*np.sin(j)-.42*u)))*np.exp(-2.6*(u+.43*np.cos(5.2*j))**2)
    ragged=np.cos(6.*phi+1.45*u+j)*np.cos(2.*phi+u*2.4)
    taper=.178*u*np.sin(2.1*j+.73)+.085*np.sin(3.87*u+j*.83)
    dome=.087*relief+.034*fold+taper-.15*split+.031*ragged-.103*np.exp(-((u+.57*np.sin(4.7*j))/.165)**2)
    relaxed[...,1:] += (relaxed[...,1:]-centre)*dome[...,None]
    relaxed[...,0]-=.00072*u**9
    # Feathering is strongest on oblique cut ends, with fine retained ribs.
    relaxed[...,0]+=np.abs(u)**5*(.00128*ragged+.00094*fold+(.175+.12*np.cos(j))*relaxed[...,1])
    relaxed[...,1]+=.00285*np.cos(3.3*u+j*4.7)
    relaxed[...,2]+=.00082*np.sin(5.6*u+2.7*j)+.0003*ragged
    def cut(edge,side):
        t = np.linspace(0.,1.,len(left))[:,None,None]
        # Convex shoulders, oblique cut and coherent small muscle bundles.
        c = edge.mean(axis=0)
        v = c+t*(edge-c)
        y,z = v[...,1]*600,v[...,2]*610
        bundle = np.sin(y+.65*np.cos(z+j))*np.cos(.78*z+.32*np.sin(y))
        v[...,0] += side*np.sqrt(np.maximum(0.,1.-t[...,0]**2))*(.00104+.00079*bundle+.00033*np.sin(2.9*y+z))
        return v
    smooth = join([relaxed,cut(relaxed[0],-1.),cut(relaxed[-1],1.)[::-1]])
    smooth = blur(smooth,.49,.67)
    for idx in (0,-1):
        smooth[idx] = smooth[idx].mean(axis=0)
        colour[idx] = colour[idx].mean(axis=0)
    smooth[...,2] -= smooth[...,2].min()
    ref=join([body,left,right])
    q=blend(ref,smooth,load)
    # Retain the solved bottom and height, and match wet tissue volume.
    q[...,2]=(q[...,2]-q[...,2].min())*(np.ptp(ref[...,2])/np.ptp(q[...,2]))+ref[...,2].min()
    q[...,1]*=closed_volume(ref)/closed_volume(q)
    # Keep patches of cooked muscle, fascia and local pan sear visible
    # through the translucent margins of the sauce.
    petals = field(q,.7+1.54*j,.0024)
    grain = field(q,j+2.3,.00071)
    soft = blur(colour,.57,.83)
    # Short longitudinal fascicles, interspersed with cooked golden edges.
    x,y,z=np.moveaxis(q,-1,0)
    phase=1180.*y+1620.*z+.73*np.sin(230.*x+j)+.41*np.cos(370.*y-210.*z+j)
    fibre=np.sin(phase)+.61*np.sin(2.53*phase+.74*np.cos(470*x+j))
    cleft=np.clip((fibre-.69)*1.63,0.,1.)*np.clip(.58+1.13*petals,0.,1.)
    heat=np.clip(batch.brown[j],0.,1.)
    meat = soft*np.array([.985,.838,.642])
    meat *= (1.+.148*petals+.084*grain+.067*fibre-.22*cleft)[...,None]
    meat=blend(meat,[.345,.151,.048],np.clip((.29+.31*petals+.16*grain)*heat,0.,.46))
    meat=blend(meat,[.924,.752,.511],.16*np.clip(-fibre,0,1)*np.clip(1.1+grain,0,1))
    return q,blend(colour,meat,load),temp


class Scene(Original):
    def __init__(self,b):
        super().__init__(b)
        self.mats.update(wet_breast=(.225,0.),coconut_coat=(.128,0.))
        self.coatings = {}
        self.bath = {}
        self.allowance = {}
        for k in bowls:
            ids = [j for j in b.ids[k] if j<20]
            if not ids:
                continue
            d = b.box[k]
            fluid = sum(v for lot,v in d.items() if lot not in solid+trim+['cooked_rice'])
            if fluid<=0:
                continue
            h = surface(b,k)[1]
            # Estimated ml retained above the pool, scaled with strip area,
            # exposed height and r69's integrated wetting/drainage fraction.
            ml = np.array([.78*b.glaze[j]*((b.origin[j]-b.juice[j])/21.4)**(2/3)*
                           np.clip((b.Y[j]+.024-h)/.019,0,1) for j in ids])
            ml *= min(1.,fluid/max(1.e-8,ml.sum()))
            self.allowance.update(zip(ids,ml))
            self.bath[k] = fill(fluid-ml.sum()+.81*d.get('cooked_rice',0)+
                                .49*sum(d.get(l,0) for l in solid))

    def liquid(self,k,r,h,*args,**kw):
        if k in self.bath:
            r,h = self.bath[k]
        super().liquid(k,r,h,*args,**kw)

    def flecks(self,k,r,h,*args,**kw):
        if k in self.bath:
            r,h = self.bath[k]
            r -= .002
        super().flecks(k,r,h,*args,**kw)

    def chicken(self,j,p,a):
        b = self.b
        wet = np.clip(b.glaze[j],0.,1.)
        if wet<=.01:
            return super().chicken(j,p,a)
        load = 1.-np.exp(-6.*(wet-.01))
        q,c,temp = flesh(b,j,load)
        R = rz(a)
        pose = q@R.T+p
        self.add(pose,c,'wet_breast',temp,'breast_%02d'%j)
        # The normal field and height are evaluated in gravity coordinates,
        # including actual utensil tilt or settled roll. Creases hold sauce
        # and the lower edges of the wet patches accumulate thicker beads.
        n,area = outward(q)
        vertical = (self.R@R)[2]
        up = n@vertical
        z = pose@self.R[2]
        k = self.key
        level = self.bath[k][1] if k in self.bath else None
        exposed = 1. if level is None else np.clip((z-level+.0005)/.0015,0,1)
        pool = np.sum((blur(q,2.,3.)-q)*n,axis=-1)
        island = field(q,4.1*j+.81,.00355)
        curd = field(q,2.9*j+.5,.00126)
        fine = field(q,5.3*j+1.3,.00059)
        lip = 0. if level is None else np.exp(-((z-level-.0012)/.0016)**2)
        wetting = (.041+.34*up+.66*island+.26*curd+.73*lip+
                   .35*np.clip(pool/.00046,-.5,1.)-.32*(1.-wet))
        mask = np.clip((wetting+.07)/.37,0.,1.)*exposed
        mask = mask*mask*(3.-2.*mask)
        depth = mask*(.24+.40*np.maximum(0.,wetting)+.11*curd+.055*fine+
                      .38*np.exp(-((wetting-.31)/.113)**2))
        target = self.allowance.get(j,.66*wet)
        if target<1.e-5 or not depth.any():
            return
        # First-order volume integral over the curved tissue. The fluid
        # comes out of the bowl's visible free surface, never a second dose.
        base = depth
        inset = .00009*(1.-mask)
        scale = (target*1.e-6)/np.sum(base*area)
        for _ in range(5):
            depth = np.minimum(.00135,scale*base)
            volume = np.sum(area*np.maximum(0.,depth-inset))
            scale *= min(1.6,target*1.e-6/max(1.e-14,volume))
        # Close the patch margins just inside the supporting mesh. Dry
        # windows reveal actual muscle. No suspended sheets or decals.
        d = depth-inset
        outer = q+n*d[...,None]
        coverage = 1.-np.exp(-np.maximum(0.,d)/.00041)
        cream = blend([.695,.377,.092],[.938,.724,.312],
                      np.clip(.35+.54*coverage+.19*curd+.12*fine,0.,1.))
        cream = tint(cream,1.+.042*curd+.034*fine-.31*np.clip((fine-.64)*4.,0.,1.))
        sauce = blend(c,cream,coverage*.82)
        # Interpolate across the thermal boundary layer, using the parent
        # face and its own liquid reservoir, including cut-face samples.
        bath = b.T.get(k,b.skin[j])
        film_temp = temp+(bath-temp)*coverage*.63
        self.add(outer@R.T+p,sauce,'coconut_coat',film_temp,'adhered_%02d'%j)
        self.coatings[j] = dict(owner=k,wet=wet,assigned_ml=target,
            layer_ml=np.sum(area*np.maximum(0.,d))*1.e6,peak_mm=1000.*depth.max(),
            top_covered=float(area[(up>.35)&(d>0)].sum()/max(1.e-12,area[up>.35].sum())))
