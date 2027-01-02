"""Material coordinates in metres. Each open loaf stays on its own patch of stone."""
import numpy as np
from math import sin
from functools import lru_cache
origins=np.array([[-.310,-.330,.022],[-.103,-.357,.022],[.106,-.348,.022],[.311,-.332,.022]])
width=np.array([.091,.094,.089,.092])
heel=np.array([.069,.071,.067,.070])
seat=np.array([[.002,-.028],[-.003,-.026],[.001,-.030],[.003,-.027]])
floor=.0048
bed=.006
thickness=.0232
# Rest envelopes about the food centres. The support height is solved
# from the underlying material at its current location, never a delivery target.
down=np.array([bed*.5,.008,.0064,.010,.0024,.010])
up=np.array([bed*.5,.008,.0064,.010,.0024,.012])
offsets=np.array([[0,-.022],[-.006,-.040],[-.008,-.038],[-.0605,-.041],[.019,-.035]])
scatter=np.array([[-.001,.002],[.002,-.002],[.0005,.0015],[-.0015,-.001]])
def aim(g,k):
    return offsets[k]+scatter[g]*(.65 if k==3 else 1.)+(.002*np.sin(g*4+k) if k in (1,2,4) else 0.)
def front(g,x,gap,upper):
    # Repeated exact material coordinates at rest. Mesh grids bypass the
    # bounded scalar cache. Moving centres and opening lips get fresh keys.
    if isinstance(x,np.ndarray):
        return _front(g,x,gap,upper)
    return _lip(g,x,gap,upper)

def _front(g,x,gap,upper):
    u=x/width[g]
    rag=(.0028*np.sin(9*u+g)+.0016*np.cos(18*u+2*g)+.0008*np.sin(51*u-g)
         +.005*np.sin(3*u+2*g)+.0021*np.cos(5*u-1.7*g))*(1-.45*u**4)
    peel=(1-u**4)*min(1.,gap/.055)*(.022+.005*np.cos(4*u+g)+.003*np.sin(13*u+g))
    return -.063+.006*u*u+rag+upper*peel
_lip=lru_cache(maxsize=512)(_front)

def cross_section(g,u,v,gap,upper):
    # u traverses the lip, v runs towards the sealed heel. Both leaflets
    # share the exact seam at u=+/-1 and v=1.
    x0=width[g]*u
    x=x0*np.sqrt(1-.999*v**2.65)*(1+.018*np.sin(v*9+g)*np.sin(np.pi*v))
    # Hand-stretched loaves have different asymmetrical flanks.
    # Offset both skins together to keep the sealed return continuous.
    x+=.0031*np.sin(3*v+2.17*g+1.8*u)*(1-v)+.0014*np.cos(17*v+4*u+g)*(1-v)
    y=front(g,x0,gap,upper)*(1-v)+heel[g]*v
    y+=(.0052*np.sin(4*u+1.6*g)+.0022*np.cos(9*u-2*g))*np.sin(np.pi*v)
    flank=np.clip((1-abs(u))/.354,0.,1.)
    back=np.clip((heel[g]-y)/.034,0.,1.)
    # The return folds gather at the sides, leaving the central contact patch level.
    flank=flank*flank*(3.-2.*flank)
    back=back*back*(3.-2.*back)
    # Hanging corners relax around the shallower olive / leaf layers.
    sag=np.clip((-x-.021)/.061,0.,1.)
    sag=sag*sag*(3-2*sag)
    # An unsupported corner wrinkles and curls over the shorter fillings.
    # Keep the centre of the crown bearing against the loaded onion.
    free=np.clip((x-.053)/.032,0.,1.)
    curl=.353*sag+.18*free*free*(3-2*free)
    curl*=1+.16*np.sin(13*v+g+3*u)
    gathered=np.clip((y+.001)/.063,0.,1.)
    drape=.28*gathered*gathered*(3-2*gathered)
    z=floor+upper*gap*flank*back*(1.-curl)*(1.-drape)
    return x,y,z
def clearance(g,x,y,radius):
    # Inscribed channel, bounded by the gathering side folds and the return seam.
    return min(.71*width[g]-(abs(x)+radius),heel[g]-.034-y-radius)

# Horizontal footprint of a dressing crossing the upper lip. Height
# comes from the moving centre, never from the previous served mask.
extent=np.array([.040,.027,.023,.021,.032])
def crossing(g,k,point,gap):
    x,y,z=point-origins[g]
    if abs(x)>.074 or y>.018 or z-down[k]>floor+gap+.010:return False
    return y+extent[k]>=front(g,x,gap,True) and y-extent[k]<heel[g]
