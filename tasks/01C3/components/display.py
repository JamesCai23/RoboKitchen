"""Publish only measured poses, local food fields, wet stock and moving parcels."""
import math
import numpy as np
from scipy.spatial import cKDTree
from pxr import Usd,UsdGeom as G,Gf,Vt,Sdf
from .rig import M,R,mesh,vectors
from .labels import mark
from . import skin
from .palette import Palette

def edit(g,x):
    g.CreatePointsAttr().Set(vectors(x))
    g.CreateExtentAttr().Set(vectors([x.min(0),x.max(0)]))

def install(t):
    t.particles=G.Points.Define(t.stage,R+'parcels')
    t.static={}
    skin.bind(t)
    skin.setup(t)
    t.conversion=[]
    for name in t.cups:
        lot,r,h,_=t.cups[name]
        mark(t.stage,M+name,lot,r,h)
    for prim in Usd.PrimRange(t.stage.GetPrimAtPath(M[:-1])):
        if not prim.IsA(G.Gprim):continue
        path=str(prim.GetPath())
        if path in t.fields:continue
        a=prim.GetAttribute('primvars:temperatureC')
        v=a.Get() if a else None
        t.static[path]=float(np.mean(v))+273.15 if v is not None else 294.15
    t.colors=[None]*14
    t.palettes=[Palette(i) for i in range(14)]
    t.last_heat=[None]*14
    t.sizes={}
    t.thermal_variable=set()
    t.skin_attrs={}
    t.pose_cache={}
    t.heat_cache={}
    t.authored_heat={}
    t.last_fluid={}
    t.particle_visibility=None
    for row in t.skin:
        for part,_,_,prim in row:
            g=G.Mesh(prim)
            t.skin_attrs[str(prim.GetPath())]=(g.CreatePointsAttr(),g.CreateExtentAttr(),g.CreateNormalsAttr(),
                prim.GetAttribute('primvars:temperatureC'),prim.GetAttribute('primvars:displayColor'),
                prim.GetAttribute('primvars:displayOpacity'),prim.GetAttribute('primvars:rough'),
                g.CreateVisibilityAttr())
    t.prefixes={}
    for key in (*t.k.fixed_C,'skillet'):
        p='/World/bowl' if key=='wash_bowl' else '/World/board' if key=='board' else M+key
        t.prefixes[key]=[p]+[k for k in t.static if k.startswith(p+'/')]
    t.discs={}
    # Actual wet volumes occupy the lowest part of the open vessel.
    for name in ('skillet','mix_bowl','wash_bowl',*t.cups):
        path=(M+name if name!='wash_bowl' else '/World/bowl')+'/fluid'
        g=G.Cylinder.Define(t.stage,path)
        g.CreateAxisAttr('Z')
        t.discs[name]=(g,g.AddTranslateOp())
    t.static.update({'/World/knife':294.15,'/World/tap':294.15,'/World/faucet':294.15,
                     '/World/bowl':294.15,'/World/board':294.15,'/World/dial_2':294.15})

def fluid(t,key,point,r,depth,c,temp):
    g,op=t.discs[key]
    state=(tuple(point),r,depth,c) if depth>1.e-7 else ()
    if state==t.last_fluid.get(key):
        if state:t.kelvin[str(g.GetPath())]=273.15+temp
        return
    t.last_fluid[key]=state
    g.CreateVisibilityAttr().Set('inherited' if depth>1e-7 else 'invisible')
    if depth<=1e-7:return
    op.Set(Gf.Vec3d(*map(float,point+[0.,0.,depth*.5])))
    g.CreateHeightAttr().Set(float(depth))
    g.CreateRadiusAttr().Set(float(r))
    g.CreateExtentAttr().Set(vectors([[-r,-r,-depth/2],[r,r,depth/2]]))
    g.CreateDisplayColorAttr().Set(vectors([c]))
    t.kelvin[str(g.GetPath())]=273.15+temp

def update(t):
    k=t.k
    t.kelvin=t.static.copy()
    old=t.rays
    t.rays={}
    edits=[]
    for i,uid in enumerate(t.food.IDS):
        t.kelvin[M+uid]=float(k.T[i,:,::4].mean())+273.15
        heat=k.set[i].sum()+k.brown[i].sum()+k.oil[i].sum()
        # The selected anatomy supplies thermal colour/opacity per vertex.
        # Do not apply its pre-bent centre line on top of PhysX hinge poses.
        if t.last_heat[i]!=heat:
            t.colors[i]=t.palettes[i].material(k,i,t.skin[i]) if heat>0 else [v[0] for v in t.skin[i]]
            t.last_heat[i]=heat
            changed=True
        else:changed=False
        stamp=t.xyz[i].tobytes()+t.rot[i].tobytes()
        moved=t.pose_cache.get(i)!=stamp
        t.pose_cache[i]=stamp
        stamp=k.T[i].tobytes()
        warmed=t.heat_cache.get(i)!=stamp
        t.heat_cache[i]=stamp
        # Exact comparison at the original temperatureC authoring precision.
        # Keep unrounded Kelvin arrays and all nearest-ray calculations live.
        field=((k.T[i]+273.15)-273.15).astype('f')
        previous=t.authored_heat.get(i)
        redraw=previous is None or not np.array_equal(field.view('u4'),previous.view('u4'))
        t.authored_heat[i]=field
        all_xyz=[];all_layers=[]
        whole=(t.bodies is not None and k.has_vein[i] and i not in t.hooks.touched and
               t.rot.shape==(14,6,3,3) and t.xyz.shape==(14,6,3) and t.rot.flags.c_contiguous and
               t.xyz.flags.c_contiguous and t.rot.dtype==t.xyz.dtype==np.float64)
        if whole:
            body=t.bodies[i]
            if moved or M+uid not in old:
                ow,on,oe=body.map(t,i)
                fw=ow.astype('f')
            else:ow=old[M+uid][0]
            if warmed or M+uid not in old:
                ot=k.T[i,body.station,body.layer]+273.15
                ft=field[body.station,body.layer] if redraw else None
            else:ot=old[M+uid][1]
        shape_changed=False
        for n,(part,local,normals,prim) in enumerate(t.skin[i]):
            st=part.station
            path=t.paths_by_i[i][n]
            geo,bounds,nattr,therm,color,opacity,rough,vis=t.skin_attrs[path]
            localpos=local
            pulled=False
            if part.kind=='vein':
                if not k.has_vein[i]:
                    if path in old or M+uid not in old:edits.append((vis,'invisible'))
                    shape_changed=shape_changed or path in old
                    continue
                if i in t.hooks.touched:
                    pulled=True
                    localpos=t.hooks.cords.surface(i)-t.origins[i,st]
            if moved or pulled or path not in old:
                if whole:
                    sl=body.regions[n]
                    w=ow[sl];nw=on[sl];extent=oe[n]
                else:w,nw,extent=skin.map_skin(t,i,st,localpos,normals)
                shape_changed=True
                edits.extend(((geo,vectors(fw[sl] if whole else w)),(bounds,vectors(extent)),(nattr,vectors(nw))))
            else:w=old[path][0]
            if changed or (part.kind=='muscle' and k.adhesion[i].sum()>0):
                mat=t.colors[i][n]
                rgb=mat.rgb
                if part.kind=='muscle':
                    side=(part.layer>=2).astype(int)
                    coating=np.clip(k.adhesion[i,st,side]/(k.area[i,st]*.32),0.,1.)*(1.-matte(k,i,st,side))
                    rgb=rgb+coating[:,None]*(np.array([.87,.79,.63])-rgb)
                edits.extend(((color,vectors(rgb)),(opacity,mesh.scalars(mat.opacity)),(rough,mesh.scalars(mat.roughness))))
            if warmed or path not in old:
                if whole:
                    temps=ot[body.regions[n]]
                    if redraw or path not in old:
                        u=ft[body.regions[n]] if ft is not None else (temps-273.15).astype('f')
                        edits.append((therm,mesh.scalars(u)))
                else:
                    temps=k.T[i,st,part.layer]+273.15
                    if redraw or path not in old:edits.append((therm,mesh.scalars(temps-273.15)))
            else:temps=old[path][1]
            t.kelvin[path]=float(temps.mean())
            tree=old[path][2] if path in old and w is old[path][0] else None
            t.rays[path]=[w,temps,tree]
            if not whole:
                all_xyz.append(w);all_layers.append(temps)
        key=M+uid
        if whole:
            t.rays[key]=[ow,ot,None if shape_changed or key not in old else old[key][2]]
        elif shape_changed or key not in old:
            t.rays[key]=[np.concatenate(all_xyz),np.concatenate(all_layers),None]
        else:t.rays[key]=[old[key][0],np.concatenate(all_layers) if warmed else old[key][1],old[key][2]]
    # Compose only before the block. No queries or simulation calls can
    # observe half of a new skin, and all changes precede the exposure.
    with Sdf.ChangeBlock():
        for attr,val in edits:
            if not attr.Set(val):raise RuntimeError('skin publication failed')
    for key,temp in {**k.fixed_C,'skillet':k.pan_C}.items():
        for keypath in t.prefixes[key]:t.kelvin[keypath]=temp+273.15
    for key in t.chips:
        if key not in t.garlic_landed:t.kelvin[R+key]=294.15
    for key,(lot,_,_,_) in t.cups.items():
        g,original=t.portions[lot]
        ratio=k.ledger.balance['stock',lot]/k.ledger.initial[lot]
        if t.sizes.get(key)!=ratio:
            g.CreateVisibilityAttr().Set('inherited' if ratio>1e-9 else 'invisible')
            if ratio>0:edit(g,original*ratio**(1/3))
            t.sizes[key]=ratio
        fluid(t,key,np.array([0.,0.,.0018]),.024,k.ledger.balance[key,'water']/(1000*np.pi*.024**2),(.18,.43,.57),21.)
    b=k.ledger.balance
    oil=b['skillet','olive_oil']+k.butter_melt*b['skillet','salted_butter']
    radius=max(.005,k.film_radius)
    xy=(k.film_origin-t.pan[:2])*max(0.,1.-radius/.1125)
    fluid(t,'skillet',np.array([*xy,.004]),radius,oil/(910*np.pi*radius**2),(.41,.28,.029),k.pan_C)
    for key,r,h in [('mix_bowl',.084,.0018),('wash_bowl',.091,.007)]:
        volume=k.ledger.resident(key)/1000.
        fluid(t,key,np.array([0.,0.,h]),r,volume/(math.pi*r*r),(.62,.53,.32) if key=='mix_bowl' else (.7,.69,.61),k.fixed_C[key])
    points=[];width=[];rgb=[];temp=[]
    def add(x,diameter,color,c):
        points.append(x);width.append(float(diameter));rgb.append(color);temp.append(c+273.15)
    for _,lot,m,p,v,_ in t.in_air:
        col={'parsley':(.042,.31,.023),'water':(.33,.6,.77),'olive_oil':(.62,.41,.026),
             'black_pepper':(.08,.06,.03),'salted_butter':(.95,.76,.24)}.get(lot,(.87,.78,.63))
        add(p,(6*m/(math.pi*970))**(1/3),col,6. if lot=='salted_butter' else 21.)
    for piece in k.solids.particles.values():
        if piece['owner']=='skillet':
            p=piece['xyz'];c=k.pan_C
        else:
            i=piece['index'];j=piece['station']
            p=t.rays[M+t.food.IDS[i]+'/muscle'][0][piece['vertex']]
            c=k.T[i,j,4*piece['face']]
        add(p,2*piece['rad_m'],(.042,.28,.023) if piece['lot']=='parsley' else (.73,.51,.17),c)
    for n,uid in enumerate(t.food.IDS):
        if not k.has_vein[n] and n in t.waste:
            tool,local=t.waste[n]
            p,r=t.at(tool)
            for x in local@r.T+p:add(x,.001,(.064,.048,.031),21.)
    g=t.particles
    if t.particle_visibility!=bool(points):
        g.CreateVisibilityAttr().Set('inherited' if points else 'invisible')
        t.particle_visibility=bool(points)
    if points:
        g.CreateWidthsAttr().Set(mesh.scalars(np.array(width)))
        g.SetWidthsInterpolation('vertex')
        g.CreateDisplayColorPrimvar('vertex').Set(vectors(rgb))
        edit(g,np.asarray(points))
        path=str(g.GetPath())
        t.kelvin[path]=float(np.mean(temp))
        t.rays[path]=[np.array(points),np.array(temp),None];t.fields.add(path)

    # In the host, a table entry and any possible nearest ray on this
    # particular prim are interchangeable only if the cK codes coincide.
    # The complete thermal arrays and floating-point query API remain live.
    t.thermal_variable.clear()
    for path,(_,temps,_) in t.rays.items():
        lo,hi=float(temps.min()),float(temps.max())
        if not (0<lo<=hi<=655.35 and round(lo*100)==round(hi*100)==round(t.kelvin[path]*100)):
            t.thermal_variable.add(path)

def matte(k,i,st,side):return np.minimum(1.,k.set[i,st,4*side]+k.oil[i,st,side]/.00020)
def sample(t,path,xyz):
    pts,values,tree=t.rays[path]
    if values.min()==values.max():return np.full(np.shape(xyz)[:-1],values[0])
    if tree is None and t.sparse_thermal is not None:
        q=np.ascontiguousarray(xyz,dtype=np.float64)
        if (q.ndim==2 and q.shape[1]==3 and 0<len(q)<=512 and
            pts.ndim==2 and pts.shape[1]==3 and 0<len(pts)<2**29 and
            values.shape==(len(pts),) and pts.dtype==values.dtype==np.float64
            and pts.flags.c_contiguous and values.flags.c_contiguous):
            out=np.empty(len(q))
            if t.sparse_thermal(len(pts),len(q),pts.ctypes.data,values.ctypes.data,q.ctypes.data,out.ctypes.data):
                return out
    if tree is None:
        tree=cKDTree(pts)
        t.rays[path][2]=tree
    return values[tree.query(np.asarray(xyz))[1]]
