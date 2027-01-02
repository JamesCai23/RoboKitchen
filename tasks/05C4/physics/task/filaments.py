"""Each stem keeps its own bending coordinates across the two halves and cap."""
from pathlib import Path
import json
import numpy as np
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
# Feasible end of the transverse packing mode on the measured strain grid.
# E12 rods 37 and 40 have 30.6 micrometres of clearance at cell 398.
# Their next cell has eight proper edge crossings.
PACKING_STOP = {'E12': 398/400}

@lru_cache(maxsize=1)
def coordinates():
    # Rank rods by the original cross-section. A few neighbours cling
    # together while the intervening gaps open under thermal relaxation.
    # Match the same fibre and cap, even across a separate cut-face mesh.
    model=json.loads((ROOT/'model.json').read_bytes())
    table=np.empty((112,2),'f')
    with np.load(ROOT/'filaments.npz') as source, np.load(ROOT/'surface.npz') as mesh:
        for m,(name,kind,gate) in enumerate(model['info']):
            if gate or not name.startswith('E0') or kind!='pin':continue
            ids=source['i'+str(m)]
            p=mesh[str(m)][:,:3]
            for j in np.unique(ids):
                tuft=int(j)//14
                seam=p[(ids==j)&(np.abs(p[:,0])<1.e-5)]
                rank=np.clip(seam[:,2].mean()/.021,-1.,1.)
                phase=1.732*tuft+.35
                branch=np.floor(2.1*rank+.38*np.sin(phase)+.5)
                # Lateral in the inverted pan frame points toward -z.
                # Diverging free end tangents, with a shared long bend.
                angle=-.052*branch-.058*rank+.043*np.sin(phase+int(j)*2.15)
                curvature=10.2*np.sin(phase)-3.7*rank+1.65*np.cos(int(j)*2.41)
                table[j]=angle,curvature
        return {int(k[1:]):table[source[k]] for k in source.files if k.startswith('i')}

def components(faces, count):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    first=faces.ravel()
    second=np.roll(faces,1,axis=1).ravel()
    graph=coo_matrix((np.ones(len(first)),(first,second)),shape=(count,count))
    n,labels=connected_components(graph,directed=False)
    return [np.flatnonzero(labels==i) for i in range(n)]

def bake():
    model=json.loads((ROOT/'model.json').read_bytes())
    result={}
    with np.load(ROOT/'surface.npz') as mesh:
        for tuft in range(8):
            codes={}
            for half in range(2):
                name=f'E{half}{tuft}'
                parts=[(i,gate) for i,(n,k,gate) in enumerate(model['info']) if n==name and k=='pin']
                main=next(i for i,g in parts if not g)
                p=mesh[str(main)][:,:3]
                groups=components(mesh['f'+str(main)],len(p))
                stems=[ids for ids in groups if np.ptp(p[ids,0])>.045]
                if len(stems)!=14:
                    raise ValueError((name,len(stems)))
                lines=[]
                for ids in stems:
                    points=p[ids]
                    x=np.unique(points[:,0].round(6))
                    centre=np.stack([points[np.abs(points[:,0]-v)<.00000055,1:].mean(axis=0) for v in x])
                    origin=centre[np.argmin(abs(x))]
                    if half==0:
                        key=tuple(np.round(origin,5))
                        rank=np.clip(origin[1]/.020,-1.,1.)
                        # Neighbouring hydrated fibres transmit transverse shear.
                        # Let the curvature vary smoothly across the torn tuft.
                        phase=1.73*tuft+.47
                        angle=.75*(.22*rank+.055*np.sin(2*rank+phase))
                        curvature=.75*(13*np.sin(phase)+9*rank+3*np.sin(2.5*rank+phase))
                        codes[key]=(14*tuft+len(codes),angle,curvature)
                    key=min(codes,key=lambda pt:np.linalg.norm(origin-pt))
                    lines.append((x,centre,codes[key]))
                for i,_ in parts:
                    xyz=mesh[str(i)][:,:3]
                    props=np.zeros((len(xyz),2),'f')
                    identities=np.empty(len(xyz),'u1')
                    for ids in components(mesh['f'+str(i)],len(xyz)):
                        # Match the rest cross-section, including detached cap/tear facets.
                        pts=xyz[ids]
                        near=pts[np.abs(pts[:,0])<=np.min(abs(pts[:,0]))+.00001].mean(axis=0)
                        def separation(line):
                            x,curve,_=line
                            yz=[np.interp(near[0],x,coord) for coord in curve.T]
                            return np.linalg.norm(near[1:]-yz)
                        stem,angle,curvature=min(lines,key=separation)[2]
                        props[ids]=(angle,curvature)
                        identities[ids]=stem
                    result['r'+str(i)]=props
                    result['i'+str(i)]=identities
    np.savez_compressed(ROOT/'filaments.npz',**result)
