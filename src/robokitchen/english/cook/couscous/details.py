"""Local surface finishes on the existing board, rocker, fork and lid."""
import numpy as np
from .model import BOARD,CHOP,FORK

def finish(name,pieces):
    points=[];cells=[];tints=[]
    offset=0
    for n,(v,face,tone) in enumerate(pieces):
        grain=name==BOARD or name==CHOP and n==2
        if grain:
            # Sample inside each planar face for end grain and pores.
            # No interpolation shared across a 90-degree corner.
            step=34 if n==0 else 18
            lattice=[(i,j) for i in range(step+1) for j in range(step+1-i)]
            ij={p:k for k,p in enumerate(lattice)}
            connectivity=[]
            for i,j in lattice:
                if i+j<step:
                    connectivity.append([ij[i,j],ij[i+1,j],ij[i,j+1]])
                if i+j<step-1:
                    connectivity.append([ij[i+1,j],ij[i+1,j+1],ij[i,j+1]])
            tri=np.array(connectivity)
            uv=np.array(lattice)/step
            bary=np.c_[1.-uv.sum(1),uv]
            m=len(uv)
            patch=(bary@v[face]).reshape(-1,3)
            idx=(tri[None]+m*np.arange(len(face))[:,None,None]).reshape(-1,3)
            x,y,z=patch.T
            if name==CHOP or n in (3,4):x,y=y,x
            rings=(y+z*.32)*1110+1.9*np.sin(x*38.+n)+.87*np.sin(x*79.-186*y)
            light=.93+.087*np.cos(rings)+.04*np.cos(2.21*rings+84*x)+.037*np.sin(860*x-2911*y)
            coat=np.array([.51,.285,.122]) if name==BOARD else np.array([.248,.093,.024])
            rgb=np.clip(light[:,None]*coat,0.,1.)
        else:
            patch=v[face].reshape(-1,3)
            idx=np.arange(len(patch)).reshape(-1,3)
            rgb=np.tile(tone,(len(patch),1))
            if name==CHOP and n==0:
                z=patch[:,2]
                rgb*=(.6+.54*np.exp(-(z/.002)**2))[:,None]
            elif name==FORK:rgb*=.71
        points.append(patch)
        cells.append(idx+offset)
        tints.append(rgb)
        offset+=len(patch)
    return np.vstack(points),np.vstack(cells),np.vstack(tints)
