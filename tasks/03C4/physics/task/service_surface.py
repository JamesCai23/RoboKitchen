"""03C4 plated greens and citrus. Only authored before PhysX attachment.
All projections use the same actor-local meshes. No runtime poses or garnish swaps.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from .anatomy import Mesh, join
from .objects import loft,tube,dry

TAU=2.*np.pi
def unit(a):
    return a/max(np.linalg.norm(a),1.e-12)

def component_groups(m):
    # The original vine, pedicels, curd and medulla are separate mesh patches.
    e=np.column_stack([m.face.ravel(),np.roll(m.face,1,axis=1).ravel()])
    graph=coo_matrix((np.ones(len(e)),e.T),shape=(len(m.xyz),)*2)
    n,mark=connected_components(graph,directed=False)
    order=np.argsort(mark,kind='stable')
    return np.split(order,np.cumsum(np.bincount(mark))[:-1])

def fitted(branch,origin,plane):
    # The edible actor already has a convex guide. Limit the length of each
    # new axillary shoot as a unit. Never clip individual leaf or bud vertices.
    margin=-(plane[:,:3]@origin+plane[:,3])
    if margin.min()<=1.e-5:return None
    arm=branch.xyz-origin
    extreme=arm[ConvexHull(arm).vertices]
    reach=np.max(plane[:,:3]@extreme.T,axis=1)
    limit=float(np.min(np.where(reach>1.e-9,(margin-.000002)/np.maximum(reach,1.e-9),1.)))
    if limit<.32:return None
    branch.xyz=origin+arm*min(limit,1.)
    return branch

def blade(root,tip,half,az,rng):
    # Tapered, slightly serrated leaf margins, folded along the midrib.
    vec=tip-root
    across=unit(np.cross([0.,0.,1.],vec))
    normal=unit(np.cross(vec,across))
    q=np.linspace(0.,1.,27)[:,None]
    h=np.linspace(-1.,1.,13)[None,:]
    taper=np.maximum(.006,np.sin(np.pi*q))**.84
    wave=.88+.16*np.cos(13*q+az)+.085*np.sin(41*q+3*h+az)
    width=half*taper*wave*(1.-.22*q)
    cross=width*h
    ridge=.0015*taper*(1.-np.abs(h)**.82)
    curl=.0018*np.sin(4.9*q+az)*h*taper+.00036*np.sin(23*q+3*h+az)*taper
    bend=.0029*np.sin(3.1*q)*np.cos(az)
    mid=root+q[:,:,None]*vec+bend[:,:,None]*across
    xyz=mid+cross[:,:,None]*across+(ridge+curl)[:,:,None]*normal
    vein=np.exp(-(h/.10)**2)
    veins=np.exp(-((np.sin(16*q-2.55*np.abs(h)+az))/.20)**2)*(1-h*h)
    base=np.array([.027,.142,.014])*rng.uniform(.62,1.49)
    light=.80+.17*q+.13*np.cos(5*h+8*q+az)+.09*np.sin(13*q+az)
    color=base*light[:,:,None]+np.array([.082,.122,.019])*(.9*vein+.48*veins)[:,:,None]
    leaf=loft(xyz,color,(.192+.041*np.cos(7*q+2*h+az)).ravel(),False)
    # A circular, lignified petiole and central vein continue onto the blade.
    center=xyz[:,6]
    rib=tube(center,.00031*(1.-q[:,0])+.000058,[.084,.237,.027],6,.72,.189)
    return join([leaf,rib])

def floret(origin,axis,width,phase,rng):
    # A compact terminal spray with imperfectly packed conical flower buds.
    main=unit(axis)
    n1=unit(np.cross(main,[0.,0.,1.]))
    n2=unit(np.cross(main,n1))
    col=np.array([.027,.120,.012])*rng.uniform(.66,1.34)
    rr=np.array([.36,.72,.86,.97,.73,.29,.013])
    pos=origin+width*np.array([-.55,-.16,.13,.34,.56,.85,.91])[:,None]*main
    pieces=[tube(pos,width*rr,col,11,.92,.218,.143)]
    n=int(rng.integers(15,23))
    for j in range(n):
        a=phase+j*2.39996+rng.uniform(-.15,.15)
        c=(j+.32)/n
        ray=c*main+np.sqrt(1.-c*c)*(np.cos(a)*n1+np.sin(a)*n2)
        height=width*rng.uniform(.183,.312)
        cap=origin+main*width*.15+ray*width*rng.uniform(.74,.98)
        tip=cap+height*np.array([-1.62,-.82,-.24,.23,.56,.75])[:,None]*ray
        shape=height*np.array([.47,.77,1.,.89,.51,.042])
        bud=col*rng.uniform(.73,1.72)
        tone=np.array([col*.67,bud*.74,bud,bud*[1.28,1.29,1.07],bud*[1.70,1.53,1.15],bud*[1.94,1.76,1.15]])[:,None,:]
        pieces.append(tube(tip,shape,tone,6,rng.uniform(.78,1.04),rng.uniform(.145,.278),.16))
    return join(pieces)

def broccoli(m,guide,index,report):
    rng=np.random.default_rng(806731+index)
    plane=ConvexHull(guide).equations
    new=[m]
    provenance=dict(spears=0,axillary_forks=0,new_bud_groups=0,new_blades=0,existing_bud_groups=0,existing_buds=0)
    groups=component_groups(m)
    stems=[]
    pedicels=[]
    for ids in groups:
        if len(ids)==551:
            stems.append(ids)
        elif len(ids)==156:
            pedicels.append(ids)
        elif len(ids)==48:
            rings=ids.reshape(6,8)
            # Dark collars and asymmetric pale sepal tips within the existing
            # head. Preserve its extrema and all basal support vertices.
            a=rng.uniform(0,TAU)
            scallop=1.+.16*np.sin(np.linspace(0.,3*TAU,8)+a)
            tinted=np.array([.59,.68,.77,.88,1.07,1.46])[:,None]*scallop
            m.rgb[ids]*=(tinted*rng.uniform(.58,1.31)).reshape(-1,1)
            m.rough[ids]=rng.uniform(.139,.296)
            provenance['existing_buds']+=1
        elif len(ids)==105:
            provenance['existing_bud_groups']+=1
            m.rgb[ids]*=rng.uniform(.57,.92)
        elif len(ids) in (117,153):
            m.rgb[ids]*=rng.uniform(.57,1.22)
    if len(stems)!=4:raise ArithmeticError(('unexpected stem topology',len(stems)))
    for stem,ids in enumerate(stems):
        provenance['spears']+=1
        stemmesh=m.xyz[ids].reshape(29,19,3)
        path=stemmesh[:,:-1].mean(1)
        t=np.linspace(0.,1.,29)[:,None];th=np.linspace(0.,TAU,19)
        cortex=1.+.12*np.cos(7*th+5*t+index)+.079*np.sin(3*th-13*t+stem)
        base=np.array([.045,.193,.018])*(.78+.35*rng.random())
        rib=np.cos(5*th+1.92*t+index+np.sin(4.7*t+stem))
        tint=base*cortex[:,:,None]*(1.18-.29*t+.135*rib)[:,:,None]
        m.rgb[ids]=tint.reshape(-1,3)
        m.rough[ids]=(.156+.033*np.cos(6*th+11*t+stem)).ravel()
        # Earlier nodes carry larger blades. Later nodes fork into pedicels
        # at unequal lengths. The original four sawn stalk ends remain visible.
        sign=1. if (stem+index)%2==0 else -1.
        for j,h in enumerate((5,9,13,17,21)):
            node=int(h+rng.integers(-1,2))
            root=path[node]
            side=sign*(-1)**j
            az=stem*1.71+index*2.09+j*2.4
            lateral=side*rng.uniform(.0115,.0255)
            tip=root+[lateral,rng.uniform(.013,.033),rng.uniform(.005,.020)]
            q=np.linspace(0.,1.,14)
            branch=root+(tip-root)*q[:,None]
            arch=np.sin(q*np.pi)
            branch[:,0]+=side*.0031*arch
            branch[:,2]+=.0036*arch
            stemtone=base*rng.uniform(.74,1.24)
            parts=[tube(branch,.00168-.00104*q,stemtone,11,.91,.187,.099)]
            end=branch[5]+[side*rng.uniform(.007,.016),rng.uniform(.012,.029),rng.uniform(.001,.011)]
            parts.append(blade(branch[5],end,rng.uniform(.0061,.0134),az,rng))
            buds=0
            # Thin side shoot descends from the elbow rather than a ring of
            # detached spheres. The two flower groups split at the pedicel.
            if j>=1 and (j!=2 or (stem+index)%2):
                for split in (-1,1):
                    r=branch[8]
                    axis=unit(np.array([split*.61+.22*side,1.,rng.uniform(.12,.68)]))
                    dest=tip+.0045*axis+[.0037*split,.0015*split,0.]
                    tendon=r+(dest-r)*q[:,None]
                    tendon[:,2]+=.0018*arch
                    parts.append(tube(tendon,.00124-.00062*q,stemtone*.9,8,.94,.20,.087))
                    parts.append(floret(dest,axis,rng.uniform(.0036,.0074),az+split,rng))
                    buds+=1
            else:
                parts.append(blade(branch[9],tip+[.002*side,.009,.0015],rng.uniform(.0043,.0093),az+1.3,rng))
            fitted_piece=fitted(join(parts),root,plane)
            if fitted_piece is not None:
                new.append(fitted_piece)
                provenance['axillary_forks']+=1
                provenance['new_bud_groups']+=buds
                provenance['new_blades']+=1+int(buds==0)
    # Original terminal heads share a diameter. Irregular secondary clusters
    # fill only selected shoulders, branching off the upper pedicel itself.
    if len(pedicels)!=24:raise ArithmeticError(('unexpected pedicels',len(pedicels)))
    provenance['terminal_forks']=0
    for k,ids in enumerate(pedicels):
        line=m.xyz[ids].reshape(13,12,3)[:,:-1].mean(1)
        tangent=unit(line[-1]-line[-4])
        tangent=unit(tangent+[0.,0.,.5])
        u=unit(np.cross(tangent,[0.,0.,1.]))
        v=unit(np.cross(tangent,u))
        skips=(k+2*index)%7
        if skips==0:continue
        az=1.611*index+2.39996*k
        for side in range(2 if skips in (1,4,5) else 1):
            phi=az+side*2.2+rng.uniform(-.31,.31)
            radial=np.cos(phi)*u+np.sin(phi)*v
            root=line[int(rng.integers(7,11))]
            shoulder=line[-1]+tangent*rng.uniform(-.001,.007)+radial*rng.uniform(.0068,.0105)
            axis=unit(.78*tangent+.64*radial)
            t=np.linspace(0.,1.,11)
            shoot=root+t[:,None]*(shoulder-root)+.0017*radial*np.sin(t*np.pi)[:,None]
            branch=tube(shoot,.00124-.00053*t,[.035,.129,.017],8,.9,.232,.12)
            head=floret(shoulder,axis,rng.uniform(.0036,.0070),phi,rng)
            piece=fitted(join([branch,head]),root,plane)
            if piece is not None:
                new.append(piece)
                provenance['terminal_forks']+=1
                provenance['new_bud_groups']+=1
    m=join(new)
    m.rgb=np.clip(m.rgb,.001,1.)
    report.update(provenance)
    return m

def citrus(m,index):
    # The existing wedge has 73 longitudinal rings of 93 vertices each.
    # Its two 32-sample radial cuts deform with the original squeeze solver.
    # Preserve all points and the exact pressable juice volume.
    if len(m.xyz)!=73*93:raise ValueError('lemon topology')
    pigment=m.rgb.reshape(73,93,3)
    rough=m.rough.reshape(73,93)
    x=np.linspace(-1.,1.,73)[:,None]
    r=np.linspace(0.,1.,32)[None,:]
    p=1.8*index
    angle=np.arctan2(1.12*x,.24+r)
    angle+=.037*np.sin(9*x+4*r+p)+.012*np.sin(18*r+2*x+p)
    membrane=np.exp(-((np.sin(8.3*angle+.43*p+1.1)/.218)**2))
    pith=np.clip((np.maximum(.087-r,r-.841)+.023*np.sin(8*x+p))*36.+.52,0.,1.)
    pith=np.maximum(pith,np.clip((abs(x)-.94)*20.,0.,1.))
    rays=69*angle+2.03*np.sin(13*x-4*r+p)+.84*np.sin(15*r+p)
    pressure=(.5+.5*np.cos(rays))**1.4
    pressure*=.53+.47*np.sin(14*r+4*x+p)**2
    sacs=np.clip(.33+.64*pressure+.12*np.sin(53*r+15*x+p),0.,1.)
    shell=np.maximum(membrane,pith)
    for side,idx in enumerate((np.arange(32),np.arange(92,60,-1))):
        tissue=np.array([.91,.409,.018])+(np.array([.999,.783,.124])-[.91,.409,.018])*sacs[:,:,None]
        tissue+=.017*np.cos(2*p+side+16*r+5*x)[:,:,None]
        chalk=np.array([.986,.89,.619])*(.951+.043*np.cos(15*r+11*x+p)[:,:,None])
        color=tissue+(chalk-tissue)*shell[:,:,None]
        peel=np.clip((r-.965)*32.,0.,1.)
        color+=peel[:,:,None]*(np.array([.891,.374,.006])-color)
        pigment[:,idx]=np.clip(color,.001,1.)
        rough[:,idx]=np.clip(.080+.085*(1.-sacs)+.151*shell,.072,.325)
    a=np.linspace(0.,1.,29)[None,:]
    pore=np.sin(174*x+23*a+p)*np.cos(157*a-31*x+p)
    stripe=np.sin(9*a-7*x+2*p)
    layer=.87+.096*stripe+.088*pore
    pigment[:,32:61]=np.clip(layer[:,:,None]*[.967,.463,.009],.001,1.)
    rough[:,32:61]=.216+.039*pore
    return m

def edible_surfaces(stage):
    from pxr import UsdGeom
    for index in range(4):
        for key,part in ((f'broccoli_{index+1:02}','stem_crown'),(f'lemon_{index+1:02}','pulp_peel')):
            yield key,part,index,UsdGeom.Mesh.Get(stage,f'/Salmon/{key}/{part}')
    yield 'seasoning_bowl','black_pepper',0,UsdGeom.Mesh.Get(stage,'/Salmon/seasoning_bowl/black_pepper')

def read_mesh(g,dtype=float):
    return Mesh(np.array(g.GetPointsAttr().Get(),dtype),
                np.array(g.GetFaceVertexIndicesAttr().Get(),np.int32).reshape(-1,3),
                np.array(g.GetDisplayColorAttr().Get(),dtype),
                np.array(g.GetPrim().GetAttribute('primvars:roughness').Get(),dtype))

def install(stage):
    """Initialize every plate component in its original actor-local frame."""
    from pxr import Usd,UsdGeom
    from .stage import write_geometry
    report={}
    with Usd.EditContext(stage,stage.GetSessionLayer()):
        for key,part,i,g in edible_surfaces(stage):
            initial=np.asarray(g.GetPrim().GetAttribute('primvars:temperature_C').Get(),float)
            if np.ptp(initial)>1.e-6:raise ValueError('nonuniform rest temperature '+key)
            if part=='stem_crown':
                guide=UsdGeom.Mesh.Get(stage,f'/Salmon/{key}/contact_00')
                report[key]={}
                m=broccoli(read_mesh(g),np.array(guide.GetPointsAttr().Get(),float),i,report[key])
            elif part=='pulp_peel':
                m=citrus(read_mesh(g),i)
            else:
                m=dry(part,.000300)
            write_geometry(g,m,float(initial.flat[0]))
    return report

def register_service(output,stage,cam):
    # NativeDelivery reads the original file for ray registration. Update the
    # nine affected meshes from the same session layer used for RTX.
    for key,part,i,g in edible_surfaces(stage):
        old=output.obj[key][part]
        output.bounds.pop(id(old.xyz),None)
        m=read_mesh(g,np.float32)
        output.obj[key][part]=m
        if part=='stem_crown':output.save_bounds(m.xyz)
    if cam is None:return
    # Frame the stationary plated wedge from its exposed cut side. Keep
    # juice, transport, fork and full-table optics on B's existing path.
    from pxr import Gf
    previous=cam.place
    def place(h):
        key=h.focus
        if (not key.startswith('plate_') or h.current_action is not None
            or h.hold is not None or h.juice.drops):
            return previous(h)
        plate=h.get(key)
        wedge='lemon_'+key[-2:]
        if np.linalg.norm(h.get(wedge)-plate)>.124:return previous(h)
        normal=h.R(wedge)@np.array([0.,-1.,0.])
        # Bias the optical axis toward the pulp without occluding the fish.
        offset=np.array([.158*normal[0],-.129+.121*normal[1],.295])
        offset*=.365/np.linalg.norm(offset)
        target=plate+[0.,0.,.018]+.017*unit(offset*[1.,1.,0.])
        lens=16.
        view=(tuple(target),tuple(offset),lens)
        if cam.view==view:return
        cam.view=view
        cam.cam.GetFocalLengthAttr().Set(lens)
        cam.op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,target+offset)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse())
        cam.C=cam.native.camera_matrix(cam.cam)
        cam.K[0,0]=cam.K[1,1]=1152*lens/cam.cam.GetHorizontalApertureAttr().Get()
    cam.place=place
