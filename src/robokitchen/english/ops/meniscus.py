"""Shallow soup receiver profiles derived from the serving bowl interior.

The visual perturbations integrate to zero mean over the wetted disk. Recorded
liquid and measured displacements set the mean. No actuator or scoring effect.
"""
import numpy as np

def receivers(stage,bowls,locations,base,radius):
    from pxr import UsdGeom,UsdShade,Vt
    from .services import liquid
    from .finishes import circle
    from .soup_skin import set_mesh
    mat=liquid.material(stage,'ServingStock',(.716,.303,.04),.61)
    surfaces={}
    count=112
    rings=np.r_[np.linspace(.000008,radius-.007,23),radius-.004,radius-.0025,
                radius-.0015,radius-.0008,radius-.0003,radius]
    widths=np.gradient(rings)
    weights=np.repeat(widths*rings,count)
    offset=(rings[:,None,None]*circle(count)[None,:,:]).reshape(-1,2)
    u=np.arange(count*(len(rings)-1))
    v=np.where((u+1)%count==0,u+1-count,u+1)
    faces=np.vstack([np.column_stack([u,u+count,v+count]),np.column_stack([u,v+count,v]),
                    np.column_stack([np.zeros(count-2,int),np.arange(1,count-1),np.arange(2,count)])])
    for n,xy in zip(bowls,locations):
        g=UsdGeom.Mesh.Define(stage,'/World/Broth_'+n)
        g.CreateSubdivisionSchemeAttr('none');g.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat)
        surfaces[n]=(g,offset+xy,np.asarray(xy))
    def update(row):
        wet=row['liquid_ml']
        for n,(g,pts,origin) in surfaces.items():
            height=wet['level_m'][n]
            if height-base<.00001:
                g.MakeInvisible()
                continue
            pieces=[row['xyz_m'][k][:2] for k,target in wet['immersed'].items() if target==n]
            def rise(q):
                r=np.linalg.norm(q-origin,axis=1)
                # Near-wall climb and capillary ridges around partly wet pieces.
                z=.0012*np.exp(np.minimum(.0004,r-radius)/.0015)
                for center in pieces:
                    dist=np.linalg.norm(q-center,axis=1)-.009
                    z+=.00068*np.exp(-abs(dist)/.00185)
                if wet['receiver']==n and wet['pour_ml']>.02:
                    d=np.linalg.norm(q-np.asarray(wet['outlet_m'])[:2],axis=1)
                    z+=min(.0011,wet['pour_ml']*.000075)*np.exp(-18*d)*np.sin(180*d-22*row['time_s'])
                return z
            dist=rise(pts)
            disp=dist-np.average(dist,weights=weights)
            k=min(1.,.93*(height-base)/max(.000001,-min(disp)))
            set_mesh(g,(np.column_stack([pts,height+k*disp]),faces))
            h=.00032
            gradient=[k*(rise(pts+v)-rise(pts-v))/(2*h) for v in np.eye(2)*h]
            nv=np.column_stack([-gradient[0],-gradient[1],np.ones(len(offset))])
            nv/=np.linalg.norm(nv,axis=1,keepdims=True)
            g.CreateNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(nv,np.float32)))
            g.SetNormalsInterpolation('vertex')
    return update
