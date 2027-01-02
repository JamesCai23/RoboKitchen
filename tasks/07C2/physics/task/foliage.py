"""Surface detail in the same angular, layer and slice coordinates as the rod solver."""
from kitchen import A, K, np, pi, rot, unit
from functools import lru_cache


@lru_cache(2)
def unbroken(h):
    # Both sides of the next slice meet on the exact same z,theta curve.
    # Nothing is striped or scored along the horizontal bonds before fracture.
    onion=h.onion
    z0=h.z[h.iz,None,None]
    z1=h.z[h.iz+1,None,None]
    z=z0+(z1-z0)*np.linspace(0.,1.,5)[None,:,None]
    a=(h.quad[:,None,None]+np.linspace(0.,1.,37)[None,None,:])*(pi if onion else pi/2)
    b=h.layer[:,None,None]/h.layer.max()
    u=z/h.H
    p=h.lamina(z,a)
    radius=np.linalg.norm(p[...,:2],axis=-1)
    fade=np.clip(radius/.024,0.,1.)
    if onion:
        grain=44*a+2.6*u+1.2*np.sin(7*a-3*u)
        tones=.81+.13*np.cos(9*a+2*u)+.11*np.sin(grain)+.073*np.cos(117*a-8*u)
        skin=A([.167,.009,.061])+np.maximum(0.,np.cos(grain))[...,None]**9*A([.109,.022,.035])
        flesh=A([.68,.44,.54])-b[...,None]*A([.208,.25,.17])
        c=np.where((b>.99)[...,None],skin,flesh)*tones[...,None]
        relief=.00014*np.cos(grain)*fade
        thick=.00195+.00033*np.cos(7*a-3*u)
    else:
        # Main veins run from the stem toward the crown. Side veins
        # bifurcate down opposite flanks and taper into the leaf blade.
        mid=4*a+4*b-1.8+.95*np.sin(5*u+3*a)+2.7*u
        lane=np.arctan2(np.sin(mid),np.cos(mid))
        stem=np.exp(-(lane/(.042+.205*u**2))**2)*(.31+.69*u)
        arc=31*u-2.8*np.abs(lane)+.74*np.sin(6*a+9*u)+b*3.6
        branches=np.maximum(0.,np.cos(arc))**28*np.exp(-abs(lane)*.53)
        tertiary=np.maximum(0.,np.cos(2.14*arc+3.4*np.abs(lane)))**21
        vein=fade*np.clip(stem+.47*branches+.136*tertiary,0.,1.)
        seam=4*a+4.6*u+1.16*np.sin(3*a-4*u)+4*b
        edge=np.exp(-27*(1-np.cos(seam)))
        furrow=np.exp(-32*(1-np.cos(seam-.32)))
        blister=np.sin(21*a+15*u+np.sin(37*u))*np.cos(13*a-35*u)
        finer=np.cos(57*a+25*u)*np.sin(8*a-66*u)
        relief=fade*(.00126*vein+.00073*edge-.00086*furrow+.00053*blister+.00021*finer)
        tones=1+.126*np.sin(4*a-6*u+3*b)+.08*blister+.048*finer-.41*furrow+.18*edge
        bloom=.5+.5*np.sin(5*a+1.4*np.sin(13*u-a)+5*b)
        pigment=A([.123,.008,.099])+bloom[...,None]*A([-.058,.012,.034])
        c=pigment*tones[...,None]+vein[...,None]*A([.37,.24,.31])
        thick=.00148+.00094*vein
    out=p.copy()
    out[...,2]=0.
    out=unit(out)
    p+=relief[...,None]*out
    inner=p-thick[...,None]*out
    return p,inner,c


def intact(mesh,h,d,ids):
    outer,inner,c=unbroken(h)
    gap=np.column_stack((h.sign*h.gap,h.expose[h.iz]*.00015))
    mat=rot(d.q[3])
    off=(gap@mat+d.q[:3])[:,None,None]
    high=outer@mat+off
    low=inner@mat+off
    mesh.add('skin',ids,high,c)
    mesh.add('skin',ids,low[:,::-1],c[:,::-1]*.73)
    # Paired mesophyll faces open at the actual blade planes. The adjoining
    # boundary is still joined if the blade has not traversed that bond.
    ivory=A([.74,.55,.62]) if h.onion else A([.58,.358,.48])
    for end in [0,-1]:
        zidx=h.iz+int(end==-1)
        take=(zidx==0)|(zidx==len(h.z)-1)|h.expose[zidx]
        points=np.stack((high[take,end],low[take,end]),axis=1)
        col=c[take,end,None]*.47+.53*ivory
        mesh.add('tissue',ids[take],points,col)
        # Azimuthal end faces share coordinates until the halves part.
        points=np.stack((high[:,:,end],low[:,:,end]),axis=2)
        mesh.add('tissue',ids,points,c[:,:,end,None]*.40+ivory*.60)


@lru_cache(4)
def weights(n):
    # Cubic Hermite interpolation of the seven actual nodes, with
    # one-sided tangents at the tips. The original nodes stay on the curve.
    x=np.linspace(0.,K-1,n)
    m=np.minimum(K-2,x.astype(int))
    t=(x-m)[:,None]
    eye=np.eye(K)
    slope=np.gradient(eye,axis=0)
    return ((1-t)**2*((1+2*t)*eye[m]+t*slope[m])
            +t**2*((3-2*t)*eye[m+1]-(1-t)*slope[m+1]))


def frames(p):
    # Parallel transport across folds avoids flips near vertical tangents.
    tangent=unit(np.gradient(p,axis=1))
    axis=np.empty_like(p)
    axis[:,0]=unit(np.cross(tangent[:,0],A([.16,.18,1.])))
    for i in range(1,p.shape[1]):
        a=axis[:,i-1]
        b=tangent[:,i]
        axis[:,i]=unit(a-b*(a*b).sum(1,keepdims=True))
    return axis,unit(np.cross(axis,tangent))


def strands(mesh,k,h,sl,ids):
    onion=h.onion
    n=25 if onion else 19
    H=weights(n)
    P=H@k.p[sl]
    rib=np.clip(h.rib@H.T,0.,1.)
    u=np.linspace(0.,1.,n)[None,:]
    j=np.arange(len(P))[:,None]+1
    phase=j*2.39996
    raw=k.soft[sl,None]
    wet=k.wet[sl,None]
    red=k.acid[sl,None]
    side,up=frames(P)
    angle=phase+.36*np.sin(1.73*j)
    # Onion follows the cut arc with little twist. Wilted wrappers fold
    # across their midribs and drape around the packed rod centreline.
    ripple=np.sin(phase+u*(7+2*np.sin(j)))+.48*np.cos(3.76*j+u*19)
    if onion:
        angle=angle+.34*ripple+.26*np.sin(9*j)*u
    else:
        angle=angle+(1.12+raw*.69)*ripple+(u-.5)*(1.34+2.1*np.sin(phase))
    width_axis=np.cos(angle)[...,None]*side+np.sin(angle)[...,None]*up
    normal=unit(np.cross(np.gradient(P,axis=1),width_axis))
    tip=np.sin(pi*u)**2
    crimp=.5*np.sin(phase+32*u)+.5*np.cos(29*u-3*j)
    width=h.width[:,None]*(.86+.18*tip+.07*crimp)*(1-.055*raw)
    thick=(.00184 if onion else .00124)*(1+.09*ripple+.39*rib)*(1-.16*raw)
    if not onion:
        # Wet laminae flatten across the fibre direction. Keep section
        # area, rod centreline, onion curvature and raw knife pitch intact.
        flatten=1.+.18*raw*wet*(1.-.30*rib)
        width*=flatten
        thick/=flatten
    # Slightly cupped faces, rolled edges and thin cut ends.
    a=A([-1.,-.91,-.46,.02,.53,.94,1.,.93,.45,0.,-.54,-.94,-1.])
    b=A([0.,.80,1.,1.,1.,.74,0.,-.77,-1.,-1.,-1.,-.76,0.])
    curl=(.00037 if onion else .00056)*(.68+.56*raw)*ripple
    elev=thick[...,None]*b*.5+curl[...,None]*a**2
    mesh_xyz=P[:,:,None]+normal[:,:,None]*elev[...,None]+width_axis[:,:,None]*(width[...,None]*a*.5)[...,None]
    pale=A([.694,.45,.567])
    fresh=A([.55,.277,.357]) if onion else A([.164,.005,.125])
    if onion:fresh=np.where((h.layer[:,None,None]==5),A([.225,.019,.111]),fresh)
    color=fresh+(pale-fresh)*rib[...,None]*(.185 if onion else .42)
    edge=(np.abs(a)**15)[None,None,:,None]
    color=color[:,:,None]*(1-.43*edge)+pale*.43*edge
    depth=.86+.19*np.sin(j*2.812)+.076*ripple+.052*crimp
    ruby=A([.226,.012,.051]) if onion else A([.126,.00165,.0195])
    pigment=ruby*depth[...,None]+rib[...,None]*A([.038,.003,.008])
    change=np.minimum(.999,raw*.61+red*.39)[...,None,None]
    color=color*(1-change)+change*pigment[:,:,None]*(1+.11*edge)
    color*=1-.135*wet[...,None,None]
    T=k.temp[sl,None]+(k.inner[sl,None]-k.temp[sl,None])*(.14+.078*ripple)
    group='wet' if wet.mean()>.22 else 'wax'
    mesh.add(group,ids,mesh_xyz,color,T[...,None])
    for end in [0,-1]:
        rim=mesh_xyz[:,end]
        cap=np.stack((rim,np.broadcast_to(P[:,end,None],rim.shape)),axis=1)
        mesh.add(group,ids,cap,color[:,end,None]*1.12,T[:,end,None,None])
    if not onion:
        sel=np.flatnonzero((h.layer==h.layer.max())|((j.ravel()*37)%8==0))
        ridge=.28*np.sin(j[sel]*.75+u*5)
        rad=(.000164+.00025*rib[sel])*(1-raw[sel]*.36)
        path=P[sel]+normal[sel]*(thick[sel]*.51+curl[sel]*ridge**2)[...,None]
        path+=width_axis[sel]*(width[sel]*ridge*.5)[...,None]
        vein=pale*(1-change[sel])+change[sel]*A([.168,.008,.032])
        mesh.tube(group,ids[sel],path,rad,vein,T[sel,:,None],s=4)
        path=path[:,6:11]+width_axis[sel,6:11]*np.linspace(0.,.0013,5)[None,:,None]
        mesh.tube(group,ids[sel],path,rad[:,6:11]*.6,vein,T[sel,6:11,None],s=4)
    if wet.mean()>.03:
        sel=np.arange(0,len(P),4)
        mid=(sel*7+3)%(n-4)+2
        xyz=P[sel,mid]+normal[sel,mid]*thick[sel,mid,None]*.47
        mesh.balls('broth',ids[sel],xyz,(.00027+.00052*wet[sel])*(1+.21*ripple[sel,mid,None]),
                   [.134,.002,.019],T[sel,mid],s=3)
