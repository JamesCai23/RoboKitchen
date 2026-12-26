"""Optional 03C4 D surface response on the same metric C loft and contact hull.

The thermal and mechanical solver is unchanged. The display field has no
feedback into the oven, contact or scoring channels. White protein at the edge
is an appearance estimate based on measured heating and moisture loss.
"""
import math
import numpy as np

from .fillet_surface import belly, septa, LENGTH, scorch
from .salmon import FORK


def prepare(p,i):
    """Cache the fibre coordinates and where drip can gather on the cut."""
    x,y,z=p.original[0].T
    v=y/(LENGTH[i]*.5)
    width,offset,thickness=belly(i,v)
    u=(x-offset)/width
    h=(z+.015)/thickness
    up=np.clip((h-.76)/.17,0.,1.)
    m=septa(i,x,y)
    # Faint interrupted bands cross the core between the two end fans.
    # The slope changes with depth. The lateral side of the cut exposes them.
    d=(y*90.+x*44.-(x+.003)**2*2300.+.11*np.sin(142.*y+126.*x+i)
       +.24*np.sin(61.*y+44.*x+1.1*i)+.76*(1.-h))
    delta=d-np.rint(d)
    interior=np.exp(-(v/.56)**4)
    broad=interior*np.exp(-(delta/(.10+.04*np.sin(u*3.+v+i)))**2)
    sept=np.maximum(m,.68*broad)
    p.upper=up
    p.fibre=sept
    # Preserve the belly taper under a thin, interrupted coagulated fringe.
    # The visible sides meet the upper face near h=0.9 and show most contrast.
    var=.04*np.sin(233.*y+i)+.024*np.cos(496.*y+1.5*u)
    edge=np.exp(-((np.abs(u)-.90-var)/.135)**2)*np.clip((h-.49)/.36,0.,1.)
    ends=np.exp(-((np.abs(v)-.978)/.045)**2)*np.clip((h-.51)/.32,0.,1.)
    rib=np.exp(-((h-.22-.044*np.sin(204.*y+i))/.16)**2)*np.clip((np.abs(u)-.88)/.1,0.,1.)
    patch=np.clip(.56+.27*np.cos(191.*y+220.*x+i)+.25*np.sin(320.*y-442.*x+.72*i)
                  +.14*np.sin(1200.*y-810.*x),0.,1.)
    p.fringe=np.clip((edge+.53*ends+.41*rib)*(.14+1.3*patch)+.31*m*patch,0.,1.)
    p.dry=np.clip((.86-np.abs(u))*1.6,0.,1.)*up
    # Raised flakes over a cut face. Face relief stays below a millimetre.
    p.ridge=(.00029*np.sin(2.*np.pi*delta)*(.62+.38*interior)
             +.00025*np.sin(150.*x-295.*y+1.8*np.sin(141.*x+i))
             -.00051*sept+.000075*np.cos(511.*y+389.*x+i))
    p.ridge=np.clip(p.ridge,-.00079,.0006)*up
    # Flesh warms to pink-orange. Visible collagen and fringe are separately
    # driven by surface setting, core opacity and residual water loss.
    p.hot=np.tile([.953,.502,.386],(len(x),1))
    p.hot+=np.c_[.036*up,.087*up,.103*up]
    p.hot[:,1:]+=(.042*v-.037*np.sin(4.7*v+i)+.024*np.sin(9.*v-3.*u))[:,None]
    p.hot+=(.71*sept)[:,None]*([1.,.868,.816]-p.hot)
    rng=np.random.default_rng(581+i)
    mottled=(.048*np.sin(147.*x-241.*y+1.52*np.sin(136.*x+i))
             +.033*np.cos(370.*x-56.*y-.9*i)+.018*np.sin(119.*x+418.*y)
             +.055*np.sin(delta*2.*np.pi)+rng.normal(0.,.026,len(x)))
    p.hot*=1.+mottled[:,None]
    p.glaze=np.clip(.68+.22*np.cos(404.*x+68.*y+i)
                    +.15*np.sin(123.*x-98.*y)+.09*np.sin(179.*y),0.,1.)
    # More particles near the middle, where the bristle bundle passes.
    p.pepper &= rng.random(len(x))<.67+.31*p.dry
    p.shell_set=0.
    p.fork_at=None
    p.fork_seen=0.
    p.cached=None


def advance(p,row,i,dt):
    """Use actual skin temperature and the location of the greatest probe draw."""
    p.shell_set+=(1.-p.shell_set)*(-math.expm1(-dt*.0022*max(p.C-48.,0.)))
    if p.seam>p.fork_seen:
        from scipy.spatial.transform import Rotation
        pair='/'.join(sorted((p.name,FORK)))
        item=row['pieces'][i]
        contact=row['contacts'][pair][1]
        R=Rotation.from_quat(item['quat']).as_matrix()
        p.fork_at=(np.asarray(contact)-item['xyz'])@R
        p.fork_seen=p.seam


def paint(p):
    from pxr import UsdGeom
    from ..surface import upload
    steam=min(1.,p.vapor/(.009*p.grams))
    state=(round(float(p.opacity),3),round(float(p.shell_set),3),round(steam,3),
           round(float(p.brown),3),round(float(p.seam),5),p.film.tobytes())
    if p.cached==state:
        return
    p.cached=state
    wet=p.film[p.regions]&p.exposed
    fraction=p.shell_set*(.46+.24*p.upper)+p.opacity*(.54-.24*p.upper)
    albumin=p.fringe*p.shell_set*(.22+.31*p.opacity+.47*steam)
    c=p.raw+fraction[:,None]*(p.hot-p.raw)
    c+=albumin[:,None]*([1.,.94,.87]-c)
    # A wetted zone changes the optical response. No salt, pepper or sheen
    # appears before brush contact at that longitudinal station.
    film=wet*p.glaze
    c*=1.-film[:,None]*[.009,.102,.174]
    c+=p.brown*(np.array([.48,.19,.085])-c)
    c=scorch(p,c)
    c[wet&p.pepper]=[.135,.074,.042]
    c[wet&p.salt]=[.978,.935,.897]
    coated=float(p.film.mean())
    dry=max(0.,p.brown-.03)
    p.roughness.Set(float(.61-.18*coated+.067*p.shell_set+.25*dry))
    p.coat.Set(float((.007+.102*coated*(1.-.32*p.shell_set))*(1.-dry)))
    v,faces=p.original
    p.xyz=v.copy()
    relief=(.42*p.shell_set+.58*p.opacity)*p.ridge
    relief+=.00062*albumin*p.upper-.00012*steam*p.dry
    relief-=dry*(.00031*p.upper+.00052*p.fringe)
    p.xyz[:,2]+=np.clip(relief,-.00095,.00095)
    if p.fork_at is not None and p.seam>0:
        # Open a local lip towards the loaded tine. The contact proxy remains
        # a single rigid fillet. The seam cannot establish actual separation.
        x,y=(v[:,:2]-p.fork_at[:2]).T
        line=y+.18*x+.00068*np.sin(249.*x)
        area=np.exp(-(line/.0063)**2-(x/.0105)**2)*p.upper
        flap=area*(.22+.78/(1.+np.exp(np.clip(-line/.00069,-40.,40.))))
        p.xyz[:,2]+=p.seam*flap
        c+=(area*(.27+.59*np.exp(-(line/.0013)**2)))[:,None]*([1.,.838,.777]-c)
    upload(UsdGeom.Mesh(p.color.GetAttr().GetPrim()),p.xyz,faces,np.clip(c,0.,1.)**2.2)
