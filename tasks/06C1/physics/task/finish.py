"""Surface layers in the pan. A landed leaf remains part of the pan ledger."""
import numpy as np
from functools import lru_cache
from .model import PAN, Q, S, smooth
from .kernels import layer_grid,rotate_grid,surface_layers

# Polar quadrature shared by contact, enthalpy, surface height and rendering.
THETA=np.arange(312)*(2*np.pi/312)
U=np.linspace(.0001,1,105)[:,None]
R=.1145*(1+.008*np.sin(5*THETA+1.6)+.006*np.cos(9*THETA+2)+.004*np.sin(13*THETA))
X=U*R*np.cos(THETA)
Y=U*R*np.sin(THETA)
AREA=R*R*U*(2*np.pi/len(THETA))*(U[1,0]-U[0,0])
AREA[[0,-1]]*=.5
CELL_AREA=AREA.sum()
ANGULAR=1.64-1.08*np.hypot(X,Y)/.1145
CP=3.65
ROUGH=.031*np.cos(387*X+121*Y)*np.sin(362*Y-100*X)+.016*np.cos(803*Y+522*X)*np.sin(931*X-504*Y)
RIM=.052*np.exp(-48*(1-U))

def rotate(x,y,twist):
    if twist==0:return x,y
    a=twist*(1.64-1.08*np.hypot(x,y)/.1145)
    c,s=np.cos(a),np.sin(a)
    return x*c-y*s,x*s+y*c

def footprints(b,x,y):
    # Approximate the arrested spread of a moist dollop and loose almond meal.
    # Invert azimuthal advection so that the smear stretches with spoon travel.
    x,y=rotate(x,y,-b.ywhirl)
    shapes=[]
    for j,g in enumerate(b.streak_g()[:2]):
        if g==0:
            shapes.append(np.zeros_like(x))
            continue
        dx,dy=b.doseAt[7+j]-PAN[:2]
        s=(.069 if not j else .043)*(.23+.77*min(1,(g/Q[7+j])**.35))
        a,c=(x-dx)/s,(y-dy)/s
        # Beyond 1 + the maximum radial ripple, smooth() is exactly zero.
        radius=np.hypot(.92*a+.21*c,1.09*c)
        active=radius<1.116
        a,c=a[active],c[active]
        ripple=np.sin(5*c+2*a)*np.cos(7*a-2*c)+.45*np.cos(13*c+5*a)
        w=smooth((1-radius[active]+.079*ripple)/(.62 if not j else .48))
        shape=np.zeros_like(radius)
        shape[active]=w*(1+(.063 if not j else .16)*ripple)
        shapes.append(shape)
    return np.stack(shapes,axis=-1)

def layers(b):
    # kg/m². Cache only a particular material footprint, never a temperature.
    masses=b.streak_g()[:2]
    key=(*masses,*b.doseAt[7:9].ravel(),b.ywhirl)
    if getattr(b,'layer_key',None)!=key:
        b.layer_key=key
        b.layers=np.empty(X.shape+(2,))
        b.layer_scale=np.empty(2)
        width=np.array([.069,.043])*(.23+.77*np.minimum(1,(masses/Q[7:9])**.35))
        # Evaporation changes the masses even while angular displacement
        # is fixed. Only the rotated coordinates depend on the latter alone.
        if getattr(b,'grid_twist',None)!=b.ywhirl:
            b.grid_uv=np.empty((X.size,2))
            rotate_grid(X.size,X,Y,ANGULAR,b.ywhirl,b.grid_uv)
            b.grid_twist=b.ywhirl
        layer_grid(X.size,b.grid_uv,AREA,b.doseAt[7:9]-PAN[:2],
                   width,masses,b.layer_scale,b.layers)
    return b.layers

def cover(density):
    # Thin pools of yoghurt occlude red broth, meal has much larger voids.
    y,a=np.moveaxis(1-np.exp(-density/[2.15,3.9]),-1,0)
    return np.stack(((1-y)*(1-a),y*(1-a),a),axis=-1)

def bath(b):
    m=b.streak_g()
    total=b.left.sum()
    return (total*b.sauce-m@b.unmixed_C)/max(1.e-9,total-m.sum())

def herb_xy(b):
    x,y,g,seed=np.asarray(b.herb_hits).T
    x,y=rotate(x,y,b.ywhirl)
    return x,y,b.streak_g()[2]*g/g.sum(),seed.astype(int)

def exchange(b,h):
    # Three finite reservoirs, debited against the implicit bath. The leaf
    # node samples only its footprints, including colder layers beneath it.
    m=b.streak_g()
    t=b.unmixed_C
    hot=bath(b)
    t[:2]+=(hot-t[:2])*(-np.expm1(-h*(.057+.84*b.slide)))
    b.leaf_flux=0.
    if m[2]<1.e-8 or not b.herb_hits:return
    x,y,g,_=herb_xy(b)
    # Normalize with the same quadrature as the mesh. Once folded to traces,
    # only the mixed bath remains in appreciable contact with the leaves.
    if m[:2].sum()>.005:
        layers(b)
        weights=(g/m[2])@cover(footprints(b,x,y)*b.layer_scale)
    else:
        weights=np.array([1.,0.,0.])
    src=np.r_[bath(b),t[:2]]
    b.leaf_contact=weights
    b.leaf_support=float(weights@src)
    # g K exchanged with each contacting region. Limit to pair equilibrium.
    pair=m[2]*np.r_[b.left.sum()-m.sum(),m[:2]]
    pair/=m[2]+np.r_[b.left.sum()-m.sum(),m[:2]]
    dq=pair*weights*(src-t[2])*(-np.expm1(-h*(.116+.91*b.slide)))
    t[2]+=dq.sum()/m[2]
    t[:2]-=dq[1:]/np.maximum(m[:2],1e-12)
    b.leaf_flux=float(dq.sum()*CP/h)

def bed(b):
    # Smooth liquid height, relative to the pan, on the same quadrature.
    # Surface displacement and texture conserve the deposited volume.
    m=b.left.sum()
    streak=b.streak_g()
    base=m-streak.sum()
    profile=layers(b)
    x,y=X,Y
    wave=.105*min(1,b.ev*10)*np.sin(115*x+b.phys*5)*np.cos(121*y+b.phys*4)
    relief=1+ROUGH+wave+RIM
    if b.slide>0:
        d=np.hypot(x+PAN[0]-b.p[S,0],y+PAN[1]-b.p[S,1])
        relief*=1-.48*np.exp(-1000*d*d)
    bottom=relief*base*.001/(relief*AREA).sum()
    z=(bottom+(profile[:,:,0]+profile[:,:,1]))*(CELL_AREA*b.level()/(m*.001))
    return z,bottom,profile

def at(field,x,y):
    # Bilinear interpolation on the polar surface, wrapping the azimuth.
    j=(np.arctan2(y,x)%(2*np.pi))*(len(THETA)/(2*np.pi))
    k=j.astype(int)%len(THETA)
    l=(k+1)%len(THETA)
    f=j-np.floor(j)
    u=np.hypot(x,y)/((1-f)*R[k]+f*R[l])
    r=np.clip((u-U[0,0])/(U[1,0]-U[0,0]),0,len(U)-1.00001)
    i=r.astype(int)
    q=r-i
    return (1-f)*((1-q)*field[i,k]+q*field[i+1,k])+f*((1-q)*field[i,l]+q*field[i+1,l])

@lru_cache(96)
def chopped(seed,grams,tc):
    """Folded lamina from the mouth through landing. Area follows mass."""
    from .anatomy import surface,turn
    rng=np.random.default_rng(7331+int(seed))
    a=rng.uniform(0,2*np.pi)
    size=.0066*np.sqrt(grams/.04)
    u=np.linspace(-1,1,9)[None,:]
    v=np.linspace(0,1,14)[:,None]
    edge=.85+.15*np.cos(v*17+a)+.10*np.cos(v*29-a)
    x=size*(u*edge*(.32+.55*np.sin(np.pi*v)**.72)+.16*np.sin(4*v+a))
    y=size*((v-.45)*1.74+.09*np.cos(u*8+a)*v)
    z=size*(.1*np.sin(4*v+a)+.13*u*u+.04*np.sin(5*u+2*v))
    color=(rng.uniform(.62,1.12)+.14*np.sin(8*u-10*v)+.32*np.exp(-u*u*68))[...,None]*[.045,.224,.011]
    return turn(surface(x,y,z,color,tc),[0,0,0],a)

@lru_cache(96)
def leaf_shape(seed):
    # Unit lamina in leaf coordinates. Only the landed mass and the
    # advected location decide the present scale and support.
    return chopped(seed,.04,0.)[:3]

def garnish(b,z):
    x,y,g,seeds=herb_xy(b)
    v,f,c=leaf_batch(tuple(seeds))
    pts=v*np.sqrt(g[:,None,None]/.04)
    pts[:,:,0]+=x[:,None]
    pts[:,:,1]+=y[:,None]
    pts=pts.reshape(-1,3)
    pts[:,2]+=at(z,pts[:,0],pts[:,1])+.00016
    return pts+PAN,f,c,np.full(len(pts),b.unmixed_C[2])

@lru_cache(2)
def leaf_batch(seeds):
    v,f,c=zip(*(leaf_shape(seed) for seed in seeds))
    return np.stack(v),np.vstack([face+i*len(v[0]) for i,face in enumerate(f)]),np.vstack(c)

@lru_cache(1)
def pulp():
    from .anatomy import noise
    return (noise(0,74,X,Y,.0028,.0021),noise(0,75,X,Y,.008,.0045),noise(0,76,X,Y,.0012,.0013))

@lru_cache(1)
def pigments():
    fine,broad,flecks=pulp()
    a=np.clip(.15+.16*broad+.148*fine,0,.86)[...,None]
    d=np.clip((fine+.41*broad-.65)*.74,0,.92)[...,None]
    base=a*[.82,.258,.014]*(1-d)+d*[.388,.026,.001]
    herb=np.clip((flecks+.54*broad-1.37)*1.9,0,.97)[...,None]
    cream=(.974+.014*fine+.009*broad)[...,None]*[1.,.986,.909]
    meal=(.875+.147*flecks+.092*fine)[...,None]*[.943,.768,.426]
    texture=np.clip(1+.039*flecks+.066*broad,.69,1.3)[...,None]
    return np.ascontiguousarray(np.concatenate((base,(1-a)*(1-d),herb,cream,meal,texture),axis=-1))

def pan_surface(b):
    from .anatomy import surface,turn,mix,noise,curry
    z,base,profile=bed(b)
    m=b.left.sum()
    streak=b.streak_g()
    tb=bath(b)
    # Use the exposed layers for RGB and thermal. Volume enthalpy, including
    # the distinct leaf fraction on top, is integrated independently.
    temp=np.empty_like(X)
    heat=np.empty_like(X)
    c=np.empty(X.shape+(3,))
    green=np.clip((b.left[9]-streak[2])/2,0,1)
    surface_layers(X.size,profile,base,np.r_[tb,b.unmixed_C[:2]],pigments(),curry(b),green,c,temp,heat)
    led=streak[2]*b.unmixed_C[2]
    b.film_audit=dict(step=b.stepno,mass_g=m,integral_g=((base+(profile[:,:,0]+profile[:,:,1]))*AREA).sum()*1000+streak[2],
        energy_J=m*b.sauce*CP,integral_J=((heat*AREA).sum()*1000+led)*CP,
        bath_C=tb,unmixed_g=streak,unmixed_C=b.unmixed_C.copy(),
        film_min_C=temp.min(),film_max_C=temp.max(),min_C=min(temp.min(),b.unmixed_C[2]) if streak[2] else temp.min(),max_C=temp.max(),
        leaf_contact_bath_dairy_meal=b.leaf_contact.copy(),leaf_support_C=b.leaf_support,
        leaf_heat_W=b.leaf_flux,leaf_landings=len(b.herb_hits))
    if b.herb_hits:
        x,y,g,seed=herb_xy(b)
        b.film_audit.update(leaf_xy_pan_m=np.stack([x,y],1),leaf_mass_g=g,leaf_seed=seed)
    return surface(X+PAN[0],Y+PAN[1],z+PAN[2],c,temp,True,True),z,temp
