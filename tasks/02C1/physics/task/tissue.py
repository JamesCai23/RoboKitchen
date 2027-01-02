"""Spatially correlated tissue fields sampled in the intact breast, in metres."""
import numpy as np
from scipy.ndimage import map_coordinates

# Fixed continuous parent fields. A bundle follows the curved long axis, with
# transverse branches and fine, local separations at fascicle boundaries.
def field(x,y,z,length,seed):
    a=np.random.default_rng(seed).normal(size=(39,29,25))
    q=np.stack((x,y,z))/np.asarray(length)[:,None]
    return np.tanh(map_coordinates(a,q,order=1,mode='grid-wrap'))

def fascicles(x,y,z,k):
    bow=.19*x+.0025*np.sin(34*x+1.3*k)
    skew=.32*z+.0008*np.sin(142*y+38*x)
    u,v,w=x,y+bow+skew,z-.09*x+.16*y
    bulk=field(x,y,z,[.016,.011,.015],107+k)
    fold=field(x,y,z,[.006,.004,.005],97+k)
    v+=.00094*bulk+.00037*fold
    strand=field(u,v,w,[.013,.00165,.0022],153+k)
    fleck=field(x,y,z,[.00145,.001,.0014],207+k)
    cleft=np.clip((-strand-.23)*1.9,0,1)**1.5
    sheath=np.exp(-((v-.008*np.sin(28*u+k)-.004*bulk)/.0015)**2)
    fascia=np.clip(.72*sheath+.43*np.maximum(0,1.7*strand-.56)+.16*fold,0,1)
    return np.stack((bulk,fold,strand,fleck,cleft,fascia),axis=1)

def raw(mesh,k,n):
    v,f,c=mesh
    M,F,S,E,D,A=fascicles(*v.T,k).T
    t=np.clip(v[:,2]/.012,0,1)
    # Fascia adheres to the outer surface and wraps the fascicle ends.
    v[:,0]+=.00045*F+.00017*S
    v[:,1]+=.00076*M+.00027*F
    v[:,2]+=t*(.00155*M+.00064*F+.00028*S+.00036*A)
    face=np.arange(len(v))>=2*n*n
    col=np.where(face[:,None],[.72,.265,.233],[.81,.348,.317])
    col*=1+(.073*M+.079*F+.052*S+.026*E)[:,None]
    col+=A[:,None]*[.089,.232,.196]
    c[:]=col
    return np.stack((M,F,S,E,D,A),axis=1)

def cooked(p,v,body,c,a,z,B,wet,water_loss):
    M,F,S,E,D,A=body.fields.T
    # Pull tight over the cut corners. Shrinkage varies along the wetted
    # fascicle axes and pulls apart denatured bundles at their ragged ends.
    lo=p.min(0);hi=p.max(0)
    o=(lo+hi)*.5
    q=(p-o)/np.maximum((hi-lo)*.5,.001)
    r=np.linalg.norm(q,axis=1)
    roundoff=.61*np.maximum(r-.84,0)**1.35
    fold=.061*M+.047*F+.021*E+.048*S-.064*D
    strength=a*(.64+.36*np.clip(water_loss*6,0,1))
    curve=(fold-roundoff+.053*(1-q[:,2]**2))*strength
    p+=(p-o)*curve[:,None]
    p[:,0]+=strength*(.0027*M+.0011*F+.00042*S)
    p[:,1]+=strength*(.0015*F-.0011*M+.00031*E)
    p[:,2]+=strength*(.00145*M+.00107*F+.0004*E-.00123*D+.00047*A)
    p[:,2]-=p[:,2].min()
    p[:,2]*=1-.134*strength
    # The two contact faces have separate histories. Sear bands extend
    # around the edges in proportion to contact dose and measured water loss.
    contact=B[0]*(1-z)**1.7+B[1]*z**1.7
    charge=contact+.38*max(B)*(.56+.43*M+.45*F+.22*E)
    toast=np.clip((charge*(2.86+.88*F+.71*M+.62*E)-.12)*1.55,0,1)
    char=np.clip((charge*(1.96+.58*E+.69*F)-.65)*2.43,0,1)
    flesh=np.array([.96,.793,.587])*(1+(.12*S+.083*F+.13*E-.24*D)[:,None])
    crust=np.array([.693,.208,.026])*(1+(.25*F+.19*E)[:,None])
    flesh+=(crust-flesh)*toast[:,None]
    flesh+=([.205,.043,.007]-flesh)*char[:,None]
    flesh+=A[:,None]*[.071,.063,.049]
    # Cajun oil and tomato concentrate accumulate in wet recesses. High
    # broken bundles shed the coating and expose the cream-coloured meat.
    film=wet*np.clip(.66+.36*F+.24*M+.21*E+.28*D-.28*S,0,1)
    sauce=np.array([.787,.149,.013])*(1+(.26*F+.26*E-.28*D)[:,None])
    flesh+=film[:,None]*(sauce-flesh)
    p[:,2]+=film*.00038*z
    return np.clip(c+a[:,None]*(flesh-c),.001,1.)
