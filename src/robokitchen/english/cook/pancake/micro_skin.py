"""Measured parcel volume reconstruction, limited to melted chocolate."""
import numpy as np


def draw(plan,t):
    from pxr import UsdGeom
    from ..surface import liquid_skin,upload
    from ..bodies import paint
    from .microwave import pose
    parts=plan.parts[:15]
    temp=plan.micro.temp
    molten=plan.micro.liquid
    def separate():
        for p in parts:
            UsdGeom.Mesh(t.k.stage.GetPrimAtPath("/World/"+p.name+"/surface")).MakeVisible()
            paint(p)
        return dict(skin='discrete chocolate fragments',melt=float(molten.mean()))
    if molten.mean()<.32 or t.row['micro']['loaded_count']!=15:
        return separate()
    bowl,R=pose(t.row,'ENMix')
    raw=[t.k.read(p.name) for p in parts]
    coordinates=(np.array([q[0] for q in raw])-bowl)@R
    volume=np.array([p.grams/1.28*1.e-6 for p in parts])
    v,f,owner,_,field,total=liquid_skin(coordinates,np.zeros(15),volume,temp,
        np.zeros(15),np.zeros(15),1.-molten,grain=.0015,width_m=.046,
        boundary=(np.zeros(2),.066),level=True)
    if abs(total-volume.sum())>1.e-10:
        raise ValueError('melt volume mismatch')
    surface=v@R.T+bowl
    rgb=np.clip(np.array([.252,.111,.064])*(1.+.07*np.tanh((field[:,None]-34.)*.12)),0.,1.)**2.2
    # Split faces among parcels. Vertically stacked parcels may have no
    # visible faces. Restore their measured surface when they re-emerge.
    for i,(p,(pos,rot)) in enumerate(zip(parts,raw)):
        mesh=UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
        ids,index=np.unique(f[owner==i],return_inverse=True)
        if not len(ids):
            mesh.MakeInvisible()
            p.xyz=np.empty((0,3))
            p.field=np.empty(0)
            continue
        mesh.MakeVisible()
        p.xyz=(surface[ids]-pos)@rot
        p.field=field[ids]
        upload(mesh,p.xyz,index.reshape(-1,3),rgb[ids])
    return dict(skin='liquid volume from measured pieces',volume_ml=total*1.e6,
                error_ml=(total-volume.sum())*1.e6,melt=float(molten.mean()))
