"""Conservative melting lens in the measured pan frame, only during support.

Microfoam is a visual proxy for aeration of a warm emulsion. It neither
generates a bubble event nor changes the heat or acoustic state.
"""
import numpy as np
from scipy.spatial import cKDTree
from robokitchen.english.cook.surface import close_wet_edge


def lens(center_xy,liquid,C,pan_C,grams=8.):
    f=np.clip(liquid,0.,1.)
    # Spread tangentially where the measured butter is next to the side wall.
    center=np.asarray(center_xy)
    normal=center/max(np.linalg.norm(center),1.e-12)
    if not normal.any():normal=np.array([1.,0.])
    e=np.column_stack((normal,[-normal[1],normal[0]]))
    width=.014+.034*f
    grid=.00063
    y,x=np.mgrid[-.063:.063:grid,-.077:.077:grid]
    uv=np.c_[y.ravel(),x.ravel()]
    uv[:,0]+=-.013*f*np.clip((np.linalg.norm(center)-.067)/.025,0,1)
    xy=center+uv@e.T
    r=np.linalg.norm(xy,axis=1)
    a,b=y.ravel(),x.ravel()
    theta=np.arctan2(b,a)
    edge=1.+f*(.117*np.sin(3*theta)+.092*np.cos(5*theta)+.043*np.sin(8*theta)-.058*np.cos(13*theta))
    d=np.hypot(a*(1+.26*f),b/(1+.26*f))/(width*edge)
    rim=np.clip((.107-r)/.002,0.,1.)
    material= np.clip((1.-d)/.14,0.,1.)*rim
    if not material.any():raise ValueError('outside pan')
    # Hot metal promotes a fine, discontinuous froth near the spread margin.
    rng=np.random.default_rng(817)
    sites=rng.uniform([-.058,-.072],[.058,.072],size=(1440,2))
    radii=.00065+.0017*rng.random(len(sites))**2
    dist,ids=cKDTree(sites).query(np.c_[a,b])
    z=dist/radii[ids]
    bubbles=(.23+.77*np.exp(-((d-.76)/.25)**2))*np.clip((pan_C-45.)/45.,0.,1.)*f
    foam=np.exp(-((z-.89)/.32)**2)*bubbles
    crest=np.maximum(0.,1.-z*z)*bubbles
    # A still-solid middle retains height. Every column is normalized so
    # changing f, occlusion by the rim or froth never creates extra butter.
    height=material*(1.+.77*crest+.32*foam+.38*np.maximum(0.,1.-d**2))
    height+=16.*(1.-f)*rim*np.maximum(0.,1.-(np.hypot(a,b)/.014)**4)
    volume=grams*1.e-6/.915
    height*=volume/(height.sum()*grid**2)
    verts=np.c_[xy,height]
    ids=np.arange(len(verts)).reshape(y.shape)
    i,j,k,l=(m.ravel() for m in (ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]))
    faces=np.r_[np.c_[i,j,k],np.c_[i,k,l]]
    light=np.clip(.85*foam+.22*crest+.7*(1.-f),0,1)
    rgb=np.array([.85,.60,.17])+light[:,None]*[.15,.38,.70]
    field=np.full(len(verts),C)
    v,f,t,rgb=close_wet_edge(verts,faces,field,height,rgb,np.zeros(len(verts)),np.zeros(2),.107)
    return v,f,t,rgb**2.2,volume
