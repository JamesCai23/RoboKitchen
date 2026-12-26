"""Rounded rectangular dishes with closed collision base and rim. Reset-time only."""
import numpy as np
from ..bodies import vectors


def rounded(hw,depth,r,z,n=9):
    corners = []
    for j in range(4):
        a = (np.arange(n)/(n-1)+j)*np.pi/2.
        c,s = np.cos(a),np.sin(a)
        dx,dy = [1,-1,-1,1][j],[1,1,-1,-1][j]
        corners.append(np.c_[dx*(hw-r)+r*c,dy*(depth-r)+r*s,z+0*c])
    return np.vstack(corners)


def dish(stage,name,centre,hw,depth,lip,kg,usd_only=False,key=None):
    from pxr import UsdGeom as G
    from robokitchen.english.cook.bridge.mesh import _surface
    from robokitchen.english.cook.bridge.native import body
    from ..wet.geometry import configure
    profile = [(.011,-.005),(.007,-.005),(.005,-.003),
               (.000,lip-.002),(.000,lip),(.002,lip+.001),(.004,lip),
               (.009,.002),(.011,0.)]
    def rings(n):
        return np.array([rounded(hw-d,depth-d,.011,z,n) for d,z in profile])
    v,f = _surface(rings(8))
    shell = rings(3)
    clouds = [np.vstack([rounded(hw-.009,depth-.009,.013,z,4) for z in (-.005,0.)])]
    for i in range(12):
        clouds.append(shell[1:,[i,(i+1)%12]].reshape(-1,3))
    accents = []
    def append(surface,rgb):
        nonlocal v,f
        vertices,faces = _surface(surface)
        f = np.vstack((f,faces+len(v)))
        v = np.vstack((v,vertices))
        accents.append((len(vertices),rgb))
    if key=='03C1':
        partition = np.stack([rounded(.0017,.117,.0005,z,3) for z in (0.,.073)])
        clouds.append(partition.reshape(-1,3))
        append(partition,[.26,.28,.31])
    if key=='09C2':
        # Two raised parchment support panels over the common rigid carrier.
        for dx in (-.077,.077):
            patch = np.stack([rounded(.076,.128,.003,z,3)+[dx,0.,0.] for z in (0.,.00065)])
            clouds.append(patch.reshape(-1,3))
            append(patch,[.59,.48,.33])
    if key in ('06C2','04C1'):
        # Independent open wells. Each provides a band of 12 short convex
        # wall segments and the common bottom. The pies sit on that bottom.
        pitch = .036 if key=='06C2' else .033
        for dx in np.array([-3,-1,1,3])*pitch:
            for dy in np.array([-3,-1,1,3] if key=='06C2' else [-1,1])*pitch:
                theta = np.arange(24)*np.pi/12.
                a,b = np.cos(theta),np.sin(theta)
                profile = [(.0275,.0001),(.029,.0001),(.0355,.018),(.0355,.0185),
                           (.034,.0185),(.0275,.0001)]
                if key=='04C1':
                    profile = [(.0276,.0001),(.029,.0001),(.0325,.021),(.0325,.0215),
                               (.031,.0215),(.0276,.0001)]
                well = np.array([np.c_[dx+r*a,dy+r*b,z+0*a] for r,z in profile])
                # End caps are coincident below the pies. No top cap.
                for j in range(0,24,2):
                    clouds.append(well[:,[j,(j+1)%24,(j+2)%24]].reshape(-1,3))
                append(well,[.055,.062,.08])
    obj = body(stage,name,centre,np.eye(3),kg,clouds,(v,f))
    configure(obj,kg,(0.,0.,.0005),
              (kg*depth*depth/3.,kg*hw*hw/3.,kg*(hw*hw+depth*depth)/3.),usd_only)
    mesh = G.Mesh(obj.GetChild('surface'))
    base = {'03C4':[.89,.852,.805],'03C5':[.73,.61,.39],'06C2':[.06,.066,.076],
            '10C5':[.15,.17,.21],'09C2':[.14,.15,.17]}.get(key,[.82,.83,.80] if name=='ENDish' else [.155,.20,.24])
    c = np.tile(base,(len(v),1))
    last = len(v)
    for size,rgb in reversed(accents):
        c[last-size:last] = rgb
        last -= size
    mesh.CreateDisplayColorPrimvar('vertex').Set(vectors(c))
    return obj
