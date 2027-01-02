"""Continuous packed crumb and loose surface fragments share the sector and contact relief."""
from .model import A, ARC, RADIUS, NS, CAP, BOARD, rim_radius, clip, np, m
from functools import lru_cache


def field(x,y,z,i,j):
    # Seeded, irregular pressure lobes from the pressed bed. The crown
    # recedes near the shoulder. Rim sees hot oil but little metal contact.
    g=np.random.default_rng(3455+i*20+j)
    r=np.hypot(x,y)
    u=x+.0034*np.sin(147*y+2.37*i)+.0015*np.cos(312*x+72*y+i)
    v=y+.004*np.sin(182*x+1.62*j+i)+.0023*np.cos(213*y-107*x+j)
    load=np.zeros_like(r)
    for k in range(6):
        a=g.uniform(0.,2*np.pi) if not k else k*2.4+i+1.75*j
        d=g.uniform(.011,.039) if k else .007
        q=u-d*m.cos(a)
        s=v-d*m.sin(a)
        b=g.uniform(0,2*np.pi)
        D=(q*m.cos(b)-s*m.sin(b))/g.uniform(.008,.016)
        H=(q*m.sin(b)+s*m.cos(b))/g.uniform(.011,.022)
        load+=g.uniform(.69,1.12)*np.exp(-.77*(D*D+H*H))
    shoulder=np.clip((.049-r)/.009,0.,1.)
    face=(.31+.65*load)*(.49+.51*shoulder)
    edge=.095+.24*load+.065*np.sin(183*x+106*y+i)+.095*np.abs(z)/.013
    return edge+(face-edge)*np.clip((np.abs(z)-.009)/.003,0,1)


@lru_cache(512)
def tint(dose):
    # Local dose is zero on unheated crumbs, even at a contact maximum.
    stops=[0.,.14,.32,.53,.73,.98,1.24]
    color=np.asarray([[.965,.858,.654],[1.,.763,.374],[.982,.516,.125],
                      [.935,.297,.038],[.73,.151,.021],[.44,.061,.008],[.192,.022,.005]])
    return A(*(np.interp(dose,stops,v) for v in color.T))


@lru_cache(None)
def layer(i,j):
    # Continuous compressed white bread across the face and around
    # its rolled shoulder, with an irregular oil-wet relief.
    g=np.random.default_rng(937+i+4*j)
    n=196
    r=np.r_[np.linspace(.00003,.045,50),.0465,.0474,.0483,.0489,np.full(12,.049)]
    h=np.r_[np.full(50,.01326),.01321,.01307,.0129,.0125,np.linspace(.0118,0.,12)]
    a=2*np.pi*(np.arange(n)[None,:]+g.uniform(-.32,.32,(len(r),n)))/n
    d=(r[:,None]+g.uniform(-.00021,.00021,a.shape)*np.minimum(1.,r[:,None]/.005))
    d*=rim_radius(i,a)/RADIUS
    d+=np.clip((.013-h[:,None])/.003,0,1)*.00047
    rough=g.normal(0,.000128,a.shape)
    x,y=d*np.cos(a),d*np.sin(a)
    z=(h[:,None]+(.00020*np.sin(316*x)*np.cos(185*y)+rough)*np.clip(h[:,None]/.008,0,1))*(2*j-1)
    pts=np.stack((x,y,z),axis=-1).reshape(-1,3)
    ix=np.arange(n*(len(r)-1)).reshape(-1,n)
    iy=np.roll(ix,-1,axis=1)
    f=np.stack((ix,ix+n,iy+n,iy),axis=-1).reshape(-1,4)
    if not j:f=f[:,::-1]
    x,y,z=pts[f].mean(axis=1).T
    sector=(np.arctan2(y,x)%(2*np.pi)/ARC).astype(int)%NS
    region=np.where(np.arange(len(f))<n*53,j,2)
    strength=field(x,y,z,i,j)+g.normal(0,.066,len(f))
    return pts,np.ascontiguousarray(f,'i'),region,sector,np.clip(np.round(strength*7),0,12).astype('i'),g.random(len(f))


def compact(faces,num_points):
    # Integer mesh indices already occupy a dense bounded range. Keep
    # ascending vertex order without sorting the four corners of every face.
    used=np.bincount(faces.ravel(),minlength=num_points)>0
    index=np.flatnonzero(used)
    return index,(np.cumsum(used,dtype=np.int32)-1)[faces]

@lru_cache(32)
def patches(i,j,mask):
    v,f,_,_,level,_=layer(i,j)
    occupied=np.frombuffer(mask,dtype=np.bool_)
    from .geometry import patch_index
    return patch_index(f,level,occupied,len(v))

def coat(view,p,j,R):
    i=p.i
    v,f,region,sector,level,threshold=layer(i,j)
    wet=clip(p.oil/4)
    dry=clip(1-p.water[j]/4.5)
    cover=p.patch[2]/CAP[2,:,None]
    present=threshold<cover[region,sector]
    if not present.any():return
    vertices=(v*A(1,1,1-.012*dry))@R+p.b.p
    for k,idx,local in patches(i,j,present.tobytes()):
        view.put('toast%d_%d_%d'%(i,j,k),(vertices.take(idx,axis=0),local),
                 tint(p.brown[j]*k/7),p.T[j],.59-.21*wet)


@lru_cache(None)
def powder():
    # Micron-scale bed with sifted streaks and small heaps. No independent
    # tiles above the board. Keep the same sites as the bed is depleted.
    g=np.random.default_rng(1701)
    n=292
    x,y=np.meshgrid(np.linspace(-.121,.121,n),np.linspace(-.121,.121,n))
    x+=g.uniform(-.00031,.00031,x.shape)
    y+=g.uniform(-.00031,.00031,y.shape)
    t=(.56+.24*np.sin(69*x-34*y)*np.cos(133*y+17*x)+.14*np.sin(233*x-74*y)
       +.09*np.cos(411*y+124*x)+g.normal(0,.15,x.shape))
    t*=np.clip((.124-np.maximum(abs(x),abs(y)))/.023,0,1)
    t*=np.clip((.146-np.hypot(x,y))/.031,0,1)
    ix=np.arange(n*(n-1)).reshape(n-1,n)[:,:-1]
    f=np.stack((ix,ix+1,ix+1+n,ix+n),axis=-1).reshape(-1,4)
    return np.column_stack((x.ravel(),y.ravel(),np.maximum(.03,t.ravel()))),f


@lru_cache(None)
def powder_depth():
    v,f=powder()
    return v[f,2].mean(axis=1)

def flour(view,grams,scatter):
    v,f=powder()
    bed=v.copy()
    bed[:,2]*=.0008*grams/15.
    bed[:,2]+=.000034
    t=powder_depth()*np.sqrt(grams/15.)
    tone=np.clip(np.floor(t*7),0,5)
    colors=[(.53,.308,.17),(.637,.457,.297),(.725,.573,.423),
            (.802,.702,.56),(.851,.788,.687),(.931,.88,.78)]
    for j,col in enumerate(colors):
        faces=f[(tone==j)&(t>.115)]
        if not len(faces):continue
        ids,local=compact(faces,len(v))
        view.put('dust%d'%j,(bed[ids]+BOARD,local.reshape(-1,4)),col,21.,.91)
    pts=bed[::6]
    pts=pts[pts[:,2]>.000092]
    if len(pts):
        view.put('sift',scatter(pts+BOARD,(.00027,.00018,.000115),65,n=5,h=3),(.941,.886,.79),21.,.84)
