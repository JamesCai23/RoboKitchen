"""Metric wet surface carried by physical parcels. Occluded layers retain their mass."""
import numpy as np
from robokitchen.english.cook.surface import liquid_skin,upload
from robokitchen.english.cook.sauce import attach
from .material import N,R,CUP,PAN,PLATE


def serving_floor(stage):
    # Read the actual turned inner steel profile. Its floor stays flat out
    # to 83 mm; extrapolating a constant slope made curds float off the rim.
    from pxr import UsdGeom
    prim=stage.GetPrimAtPath('/World/'+PLATE+'/turned_1912')
    points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    r,z=np.unique(np.round(np.c_[np.linalg.norm(points[:,:2],axis=1),points[:,2]],5),axis=0).T
    if not (r[0]==0 and r[-1]>.14 and np.all(np.diff(r[r<.148])>0)):
        raise RuntimeError('unrecognized serving vessel profile')
    return r,z


def conform(points,center,frame,profile):
    # Intersect each vertical column with the observed bowl. XY and column
    # volume remain unchanged. Iterate to account for small residual roll.
    v=np.zeros_like(points)
    v[:,:2]=points[:,:2]-center[:2]
    for _ in range(4):
        local=v@frame
        h=np.interp(np.linalg.norm(local[:,:2],axis=1),*profile)
        v[:,2]+=(h-local[:,2])/frame[2,2]
    return v[:,2]+center[2]


def draw(t):
    from pxr import UsdGeom
    mat = t.plan.mat
    poses = [t.k.read(p.name) for p in t.plan.parts]
    xyz = np.array([p for p,_ in poses])
    visible = np.ones(N+1,bool)
    summary = {}
    phase_skin=getattr(t.plan,"fast",False)
    for p in t.plan.parts:
        p.xyz = np.empty((0,3))
    for group,mask,support,radius in [('cup',mat.in_cup,CUP,.0475*t.plan.scale),('pan',mat.pan,PAN,.109),('plate',mat.plate,PLATE,.139)]:
        center,frame = t.k.read(support)
        # Tilted containers and detached droplets retain full 3-D individual skins.
        if frame[2,2]<.90:
            continue
        ids = np.flatnonzero(visible[:-1]&mask[:-1])
        if not len(ids) or (len(ids)<3 and not phase_skin):
            continue
        merged_fat=(getattr(t.plan,'broad',False) and mask[N] and visible[N]
                    and t.plan.parts[N].set_frac>.7 and group in ('pan','plate'))
        if phase_skin and merged_fat:
            merged_fat=np.linalg.norm(xyz[ids]-xyz[N],axis=1).min()<.057
        if merged_fat:
            ids=np.r_[ids,N]
        q = xyz[ids]
        z = q[:,2]-R
        if group=='cup':
            z[:] = center[2]+.0004
        elif group=='pan':
            z = center[2]+t.floor+.00024+np.maximum(0,z-center[2]-t.floor)*.55
        else:
            z = center[2]+.008+np.maximum(0,np.linalg.norm(q[:,:2]-center[:2],axis=1)-.062)*1.04
        seated=group=='plate' and getattr(t.plan,'cradle',False)
        if seated:
            z=np.zeros(len(ids))
            if not hasattr(t.plan,'bowl_profile'):
                t.plan.bowl_profile=serving_floor(t.k.stage)
        vol = (mat.lots[ids]-mat.vapor[ids]).sum(1)*1e-6/1.032
        if phase_skin and merged_fat:vol[-1]*=1.032/.915
        yolk = mat.lots[ids,0]/mat.lots[ids].sum(1)
        egg_ids=ids[ids<N]
        pure=yolk[:len(egg_ids)]
        combo=np.full(len(ids),np.clip(1-pure.std()/max(.001,pure.mean()),0,1))
        sample_temp=mat.temp[egg_ids]
        sample_coag=mat.coag[egg_ids]
        if merged_fat:
            sample_temp=np.r_[sample_temp,t.plan.parts[N].C]
            sample_coag=np.r_[sample_coag,np.mean(sample_coag)*.7]
            combo[-1]=.6
        if phase_skin and group=='cup' and frame[2,2]>.999 and vol.sum()>.00006:
            from .meniscus import build
            from .material import SPOON
            speed=t.row['food_signals']['mix_speed_m_s']
            tip=(t.pos(SPOON)-center)@frame
            v,f,temps,color,total=build((q-center)@frame,vol,yolk,sample_temp,speed,tip,t.plan.scale)
            owners=attach(t,[t.plan.parts[i] for i in ids],q,v@frame.T+center,f,temps,color)
            visible[ids]=False
            summary[group]=dict(parcels=ids.tolist(),ml=total*1.e6,error_ml=(total-vol.sum())*1.e6,source_faces=owners,
                surface='gravity level, wetting rim and supported paddle velocity',depth_mm=1000.*v[:,2].max())
            continue
        folds = getattr(t.plan,'cradle',False) and group!='cup' and sample_coag.mean()>.001
        pan_width=.054
        if getattr(t.plan,'gather',False):
            # The connected, mobile fraction shrinks as protein sets.
            pan_width-=.023*np.clip((np.mean(sample_coag)-.36)/.54,0.,1.)
        if phase_skin and group=='pan':
            # A newly landed droplet only wets its own footprint.
            pan_width=min(pan_width,.020+.0045*len(egg_ids))
        v,f,owner,color,temps,total = liquid_skin(q,z,vol,sample_temp,yolk,combo,sample_coag,
                  grain=.00118 if phase_skin and folds else .00125 if folds and group=='plate' else .0018,boundary=(center[:2],radius),
                  width_m=pan_width if group=='pan' else .037 if folds else .031,
                  curd_ids=ids if folds else None,subcell=getattr(t.plan,'gather',False),
                  support_profile=t.plan.bowl_profile if seated and getattr(t.plan,'gather',False) else None,
                  breakup=phase_skin and folds,
                  level=t.plan.strict and (not phase_skin or len(egg_ids)>5) and (group=='pan' or (getattr(t.plan,'broad',False) and group=='cup')))
        if seated:
            v[:,2]+=conform(v,center,frame,t.plan.bowl_profile)+.00014
        if not len(f):
            continue
        if getattr(t.plan,'gather',False):
            owners=attach(t,[t.plan.parts[i] for i in ids],xyz[ids],v,f,temps,color)
            visible[ids]=False
            summary[group]=dict(parcels=ids.tolist(),ml=total*1.e6,error_ml=(total-vol.sum())*1.e6,source_faces=owners)
            continue
        idx,remap = np.unique(f,return_inverse=True)
        carrier = ids[0]
        p = t.plan.parts[carrier]
        origin,r = poses[carrier]
        p.xyz,p.field = (v[idx]-origin)@r,temps[idx]
        mesh = UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
        mesh.MakeVisible()
        mesh.CreateDoubleSidedAttr(True)
        upload(mesh,p.xyz,remap.reshape(-1,3),color[idx])
        visible[ids] = False
        for i in ids[1:]:
            obj = UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+t.plan.parts[i].name+'/surface'))
            obj.MakeInvisible()
        summary[group] = dict(parcels=ids.tolist(),ml=total*1.e6,error_ml=(total-vol.sum())*1.e6)
    # Once the jug tips over, a horizontal height field cannot represent
    # the liquid. Reconstruct independent in-jug and falling components.
    if getattr(t.plan,'gather',False):
        position,axes=t.k.read(CUP)
        if axes[2,2]<.90 and mat.coag.mean()<.05:
            from .pour import stream
            for name,inside in [('jug_3d',True),('falling_3d',False)]:
                selection=visible[:N]&(mat.in_cup[:N]==inside)&~mat.pan[:N]&~mat.plate[:N]
                ids=np.flatnonzero(selection)
                if not len(ids):continue
                volumes=(mat.lots[ids]-mat.vapor[ids]).sum(1)/1.032
                try:
                    vertices,faces,T,ml=stream(xyz[ids],volumes,mat.temp[ids],
                                vessel=(position,axes,t.plan.scale) if inside else None)
                except ValueError as failure:
                    summary[name]=dict(fallback=str(failure),parcels=ids.tolist())
                    continue
                yolk=np.average(mat.lots[ids,0]/mat.lots[ids].sum(1),weights=volumes)
                tint=np.array([1.,.968,.826])+yolk*np.array([0.,-.34,-.758])
                owners=attach(t,[t.plan.parts[i] for i in ids],xyz[ids],vertices,faces,T,
                              np.tile(tint**2.2,(len(vertices),1)))
                visible[ids]=False
                summary[name]=dict(parcels=ids.tolist(),ml=ml,error_ml=ml-float(volumes.sum()),source_faces=owners)
    for i in np.flatnonzero(visible):
        p = t.plan.parts[i]
        mesh = UsdGeom.Mesh(t.k.stage.GetPrimAtPath('/World/'+p.name+'/surface'))
        mesh.MakeVisible()
        v,f = p.original
        if i==N and phase_skin and mat.pan[N] and p.set_frac>.12:
            center,basis=t.k.read(PAN)
            here=(xyz[N]-center)@basis
            if basis[2,2]>.94 and np.linalg.norm(here[:2])<.114:
                from .butter import lens
                v,f,field,rgb,m3=lens(here[:2],p.set_frac,p.C,t.row['pan_C'],p.grams)
                v[:,2]+=t.floor+.00017
                at=v@basis.T+center
                faces=attach(t,[p],xyz[N:N+1],at,f,field,rgb)
                summary['melt']=dict(ml=m3*1.e6,source_faces=faces,liquid=p.set_frac,
                            foam='visual proxy from hot pan contact and melted fraction')
                continue
        if i==N:
            # Same volume, thinner lens as more milk fat melts.
            h = 1-.83*p.set_frac
            origin,r = poses[i]
            local=(v@r.T)*[h**-.5,h**-.5,h]+[0,0,p.radius*(h-1)]
            if getattr(t.plan,'broad',False) and mat.pan[N]:
                center,basis=t.k.read(PAN)
                diff=(origin-center)@basis
                distance=np.linalg.norm(diff[:2])
                if distance>.001 and basis[2,2]>.94:
                    u=np.r_[diff[:2]/distance,0.]
                    right=np.array([-u[1],u[0],0.])
                    axes=basis@np.column_stack((u,right,[0.,0.,1.]))
                    # Deform parallel to the rim and preserve the lens volume.
                    ratio=np.clip((.116-distance)/(p.radius*h**-.5),.32,1.)
                    local=(local@axes*[ratio,ratio**-.5,ratio**-.5])@axes.T
            v=local@r
        p.xyz,p.field = v,np.full(len(v),p.C)
        rgb=np.asarray(p.rgb)
        if phase_skin and i<N:
            yolk=mat.lots[i,0]/mat.lots[i].sum()
            rgb=np.array([1.,.968,.826])+yolk*np.array([0.,-.34,-.758])
        upload(mesh,v,f,np.tile(rgb**2.2,(len(v),1)))
    return summary
