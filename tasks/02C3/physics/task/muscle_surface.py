"""Deform the same joined myotomes through flaking, yielding and shaping."""
import numpy as np
from functools import lru_cache
from . import geometry
from .model import A, POT, HALF, Z, offset


def frame(p,slot):
    a=p.fish_local[slot]
    x,y,z=np.clip(a/A(.035,.035,HALF),-1.,1.)
    disk=A(.038*x*np.sqrt(1-.5*y*y),.038*y*np.sqrt(1-.5*x*x),.0066*z)
    return a+(disk-a)*p.press,p.fish_angles[slot],int(np.sign(z))


def flex(c,i,k,ripped,raw,rot,yaw):
    bed=c.muscle
    if bed is None:return raw,c.cod[i][0],0.
    n=12*i+k
    # Before the knife, use the actual independent position, not a
    # destination on a portion. Local shear bends the lobe about the fibres.
    strain=bed.strain[n]
    qfold=1.-np.exp(-strain/.005)
    theta=bed.spin[n]
    xyz=bed.x[n]+POT
    press=0.
    spin=0.
    C=bed.C[n]
    j=None
    if bed.owner is not None:
        j=bed.owner[n]
        slot=bed.slot[n]
        p=c.parts[j]
        center,theta,_=frame(p,slot)
        press=p.press
        C=p.fish_C[slot]
        spin=p.b.angle
    x,y,z=ripped.T
    curl=np.sin(2.1*i+1.75*k+theta)
    if j is None and c.parts[0].opening[0]<=0:
        params=A(curl,qfold,theta,1.1*k,*xyz,*(bed.start[n]+POT),POT[2]+.0003)
        return geometry.bend(ripped,raw,params),C,spin
    warped=ripped*A(.76+.09*press,1.25+.14*press,.93-.53*press)
    warped[:,2]+=curl*(.0026-.0020*press)*(x/.023)**2
    warped[:,1]+=.002*np.sin(119*x+1.1*k)*(.8+.2*curl)
    warped=warped@rot((.2+.56*curl)*(1-.68*press))@yaw(theta)
    if j is None:
        # Translation always comes from the solver. Blend only the strain
        # relative to the muscle's material origin.
        loc=(1-qfold)*(raw-(bed.start[n]+POT))+qfold*warped
        dst=xyz+loc
        # The first wedge opens before the second cut. The unloaded halves
        # move with the corresponding insert across the opened seam.
        if c.split<.999 and c.parts[0].opening[0]>0:
            positive=bed.x[n,0]>=bed.blade[0]
            sign=1 if positive else -1
            base=c.parts[int(positive)]
            shift=base.b.p[0]-POT[0]-sign*.035
            xcut=sign*(dst[:,0]-POT[0]-bed.blade[0])
            dst[:,0]+=shift+sign*np.maximum(0.,.0006-xcut)*np.clip(base.opening[0]/(2*HALF),0,1)
        dst[:,2]=np.maximum(POT[2]+.0003,dst[:,2])
    else:
        remaining=(1-qfold)*(1-press)
        local=remaining*(raw-(bed.start[n]+POT))+(1-remaining)*warped+center
        sign=offset(j,1)
        # The compliant flake yields against the split and the press.
        # Ease the edge at the knife rather than slicing the piece again.
        for ax in (0,1):
            wall=sign[ax]*local[:,ax]+.0344
            local[:,ax]+=sign[ax]*(np.logaddexp(0,-wall/.0011)*.0011)*(1-press)
        radius=np.linalg.norm(local[:,:2],axis=1)
        local[:,:2]*=(1.-press*np.maximum(0,1-.047/(radius+1e-8)))[:,None]
        local[:,2]=np.clip(local[:,2],-p.b.h+.00018,.040-(.040-.01224)*press)
        dst=local@rot(spin)+p.b.p
    return dst,C,spin


@lru_cache(None)
def fibre_plan(seed,n,grid):
    # Interpolate the actual torn dorsal face. Long wet bundles stay
    # joined at the thick end, parting towards a tapered frayed edge.
    g=np.random.default_rng(9201+seed)
    count=12
    a,b=np.meshgrid(np.linspace(0,1,26),np.linspace(-1,1,5),indexing='ij')
    a,b=a[None],b[None]
    def noise(lo,hi):return g.uniform(lo,hi,(count,1,1))
    x=noise(.05,.41)+a*noise(.36,.58)
    w=noise(.018,.052)
    y=np.linspace(.055,.94,count)[:,None,None]+noise(-.026,.026)
    y=y+noise(-.032,.032)*a+.013*np.sin(5*x+noise(-1,1))
    y=y+w*b*(.08+.92*np.sin(np.pi*a)**.64)
    def uv(t):
        q=np.clip(t,.001,.999)*(n-1)
        return np.floor(q).astype(int),(q%1)[...,None]
    ix,fx=uv(x)
    iy,fy=uv(y)
    h=(1.-b*b)*noise(.00016,.00062)*np.sin(np.pi*a)**.65-.000065
    faces=(grid(5,26,False)[None]+np.arange(count)[:,None,None]*130).reshape(-1,4)
    sites=np.ascontiguousarray((iy*n+ix).ravel(),dtype='i')
    args=np.stack(np.broadcast_arrays(fx[...,0],fy[...,0],h),axis=-1).reshape(-1,3)
    return sites,np.ascontiguousarray(args),faces

def fibres(v,seed,grid):
    n=int(np.sqrt(len(v)//6))
    return geometry.strands(v,n,*fibre_plan(seed,n,grid))
