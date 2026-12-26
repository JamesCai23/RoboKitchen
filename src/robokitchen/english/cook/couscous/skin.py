"""Interpolate a continuous rind over unbroken joints only.

Geometry is expressed in the actual body frames. An opened seam splits the
connected material, even if the separated parts subsequently touch again.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .model import CUTS,I,PITCH
from robokitchen.english.cook.surface import upload

def clusters(broken):
    for kind,groups in CUTS.items():
        for row,group in enumerate(groups):
            severed=broken[np.isin(I,group)]
            for ids in np.split(group,1+np.flatnonzero(severed)):
                yield kind,row,ids

def envelope(kind,row,ids,centers,rotations,temp):
    from robokitchen.english.cook.bridge.mesh import _surface
    u=np.linspace(0,2*np.pi,40,endpoint=False)
    c,s=np.cos(u),np.sin(u)
    yz=np.c_[c,s]
    r=np.array([.00665,.00665])
    if kind!='onion':
        yz=np.sign(yz)*abs(yz)**(.42 if kind=='cucumber' else .56)
        r=np.array([.00955,.0090] if kind=='cucumber' else [.0196,.0046])
    rings=[]; colors=[]; temps=[]
    for i,idx in enumerate(ids):
        for j in range(5):
            w=.2*j-.4
            start=i==0 and j==0
            end=i==len(ids)-1 and j==4
            if start:w=-.49
            if end:w=.49
            x=w*PITCH
            d=idx+w
            section=yz*r
            if kind=='onion':
                section*=1+.047*np.sin(d*.86+row)
                section[:,0]+=.0005*np.cos(.8*d)
                grad=(1+np.sin(d*.23))*.5
                color=np.tile(np.array([.14,.38,.018])+np.array([.49,.41,.228])*grad,(len(u),1))
                color*=1.+.042*np.cos(17*u[:,None]+d*.16)
            elif kind=='pepper':
                section[:,1]+=.0053*(section[:,0]/r[0])**2+.0011*np.cos(1.42*d+1.81*c)
                section[:,0]*=1.+.04*np.sin(d*1.28)
                color=np.tile(np.array([.716,.032,.005]),(len(u),1))
                color+=np.maximum(0,s[:,None])*[.16,.019,.002]
                color*=1.+.048*np.cos(14*u[:,None]+d*.48)
            else:
                flank=1 if row else -1
                outside=flank*c>.55
                section[:,0]+=.0004*np.sin(d*.58)
                color=np.where(outside[:,None],[.022,.122,.011],[.609,.704,.278])
                color*=1.+.13*np.cos(13*u[:,None]+.38*d)
                seeds=(flank*c<-.37)&(np.cos(d*8+u*5)>.82)
                color[seeds]=[.757,.84,.457]
            if start or end:
                section*=.94
                if kind=='onion':color[:]=(.604,.77,.416)
                if kind=='pepper':color[:]=(.89,.134,.042)
            local=np.c_[np.full(len(u),x),section]
            rings.append(centers[idx]+local@rotations[idx].T)
            colors.append(np.clip(color,0.,1.))
            temps.extend([temp[idx]]*len(u))
    v,f=_surface(np.array(rings))
    return v,f,np.concatenate(colors),np.array(temps)

def draw(t,st):
    from pxr import UsdGeom
    qs=Rotation.from_quat([p['quat'] for p in t.row['pieces']]).as_matrix()
    children=[]
    for kind,row,ids in clusters(st.broken):
        v,f,col,temp=envelope(kind,row,ids,st.xyz,qs,st.temp)
        children.append(len(ids))
        from ..sauce import attach
        attach(t,[t.plan.parts[i] for i in ids],st.xyz[ids],v,f,temp,col)
    return dict(segments_per_piece=children,open_seams=int(st.broken.sum()))
