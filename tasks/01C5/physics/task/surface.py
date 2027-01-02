"""Pocket, crumb and leaf detail at the same material coordinates as the contacts."""
from functools import lru_cache
from . import shapes as mesh
from .mill import *

@lru_cache(None)
def sheet(g,side):
    R=np.random.default_rng(601+g*7+side)
    u,v=np.meshgrid(np.linspace(-1,1,197),np.linspace(0,1,107))
    # Scattered griddle blisters with thin scorched rings and finer flour pits.
    bump=np.zeros_like(u)
    spots=np.zeros_like(u)
    for i in range(350):
        a=R.uniform(.009,.078)*(1.7 if i<20 else 1)
        r=((u-R.uniform(-1,1))/a)**2+((v-R.random())/(a*R.uniform(.33,.94)))**2
        patch=np.exp(-2*r)
        bump+=patch*R.uniform(.0002,.0021)
        spots+=R.uniform(.2,1.38)*(.46*patch+.68*np.exp(-((r-.52)/.26)**2))
    speck=R.random(u.shape)
    grain=.16*np.cos(14*u+g+6*v)+.13*np.sin(43*v+u*4+.8*np.cos(31*u))
    texture=R.normal(0,.00023,u.shape)
    # Thin flaky torn lips and a pillowed, mottled toasted heel.
    # Leavening varies at loaf scale as well as across the baked blisters.
    puff=.5+.5*np.cos(6*u+2*g+3*v+.64*np.sin(7*v+g))
    blister=np.maximum(0,.54*np.sin(18*u+4*v+g)+.46*np.cos(23*v-5*u+g))**2
    thick=.00445+grain*.0030+1.63*bump+texture*.87+.0026*puff+.0022*blister
    thick+=.0007*np.sin(np.pi*v)*np.cos(u*6+v*3+g)
    thick*=1.-.08*np.exp(-v*27)
    thick=np.maximum(thick,.00365)
    if not side:
        # Stone-bearing underside with a free, ragged bevel at the open lip.
        thick=pocket.floor-np.exp(-v*53)*(.00083+.00042*np.sin(26*u+g)+.00026*np.cos(70*u))
    rough=np.clip(.96+texture*512+.18*grain,.46,1.26)
    spots+=np.maximum(0,speck-.876)*6+np.maximum(0,grain)*.68
    # A torn opening has its own thickness, porous broken crumb, and torn strands.
    edge=R.normal(0,.00062,len(u[0]))*(1-u[0]**4)
    edge+=.0016*np.sin(39*u[0]+g)*(1-u[0]**4)
    edge+=.00136*np.sin(15*u[0]+g+side)*(1-u[0]**4)
    return u,v,thick,spots,rough,edge

@lru_cache(maxsize=12)
def pitta(g,gap,toast):
    parts=[]
    seams=[]
    for side in (0,1):
        R=np.random.default_rng(176+g*2+side)
        u,v,thick,spots,rough,edge=sheet(g,side)
        X,Y,Z=pocket.cross_section(g,u,v,gap,side)
        Y+=edge[None,:]*np.exp(-v*34.)
        # Two finite-thickness skins. Roll the exterior OUT around
        # the steep side and heel returns instead of extruding just in Z.
        # The bearing face stays level under the incoming onion.
        shoulder=np.clip((abs(u)-.56)/.39,0.,1.)
        shoulder=shoulder**2*(3-2*shoulder)
        bend=np.clip((v-.49)/.39,0.,1.)
        bend=bend**2*(3-2*bend)
        spread=.0051+.00091*np.sin(8*v+g+u)+.00063*np.cos(19*v-4*u+g)
        spread+=.00035*np.sin(40*v+g+u)*np.cos(u*67)
        dx=spread*shoulder*np.sign(u)*np.sqrt(1-v**4)
        dy=spread*bend
        skin=Z+(2*side-1)*thick
        if side:
            dome=np.sin(np.pi*v)*(1-u*u)*min(1,gap/.035)
            skin+=dome*(.0023+.0014*np.sin(104*X+g+68*Y)+.0016*np.cos(Y*163+g*3))
            skin+=np.exp(-v*21)*(.001+.00105*np.sin(29*u+g)+.00062*np.cos(64*u+3*g))
            skin=np.maximum(skin,Z+.00365)
        n=X.size
        vertices=[np.c_[X.ravel(),Y.ravel(),Z.ravel()],
                  np.c_[(X+dx).ravel(),(Y+dy).ravel(),skin.ravel()]]
        f=mesh.grid(*X.shape,False)
        ids=np.arange(n).reshape(X.shape)
        rim=np.r_[ids[0],ids[1:,-1],ids[-1,-2::-1],ids[-2:0:-1,0]]
        tri=[f[:,::-1],f+n]
        stain=np.clip((.067+spots*1.17)*toast,0,1).reshape(-1,1)
        C=mesh.color([227,194,151])*(1-stain)+mesh.color([119,54,23])*stain
        # Exposed inner crumb carries pulled fibres and compressed air cells.
        cells=np.maximum(0.,np.cos(130*u+np.sin(66*v+g))+np.sin(v*193+g+2*np.cos(27*u))-.78)
        pale=mesh.tint([228,200,157],n)*rough.reshape(-1,1)
        tones=[pale*(1-.33*cells.reshape(-1,1)),C*rough.reshape(-1,1)]
        k=X.shape[1]
        rows=[ids[0]]
        for i,(delta,tone) in enumerate(lip_noise(g,side),1):
            t=i/11
            q=vertices[0][:k]*(1-t)+vertices[1][:k]*t+delta
            if not side:q[:,2]=np.clip(q[:,2],.00001,pocket.floor)
            vertices.append(q)
            rows.append(np.arange(k)+2*n+(i-1)*k)
            tones.append(tone)
        rows.append(ids[0]+n)
        tri.append(np.asarray(rows).ravel()[mesh.grid(len(rows),k,False)])
        # Connect the exterior around both side folds and the sealed heel.
        # The inner grids already share a seam, without a doubled end wall.
        seams.append((n+np.r_[rim[k-1:],0],np.array(rows)[:,[0,-1]]))
        F=np.concatenate(tri)
        # Exactly one translation to the supported loaf, then the USD kitchen parent.
        parts.append((np.concatenate(vertices)+bread[g],F if side else F[:,::-1],np.concatenate(tones)))
    V,F,C=mesh.merge(parts)
    bottom,r0=seams[0]
    top,r1=seams[1]
    top=top+len(parts[0][0])
    r1=r1+len(parts[0][0])
    band=np.r_[bottom,top][mesh.grid(2,len(top),False)]
    # At each end of the torn edge join the two crumb strips.
    ends=[]
    for j in (0,1):
        boundary=np.r_[r0[::-1,j],r1[1:,j]]
        tri=np.c_[boundary[:-2],boundary[1:-1],np.full(len(boundary)-2,boundary[-1])]
        ends.append(tri if j else tri[:,::-1])
    return V,np.concatenate([F,band,*ends]),C

@lru_cache(None)
def rosette(g):
    R=np.random.default_rng(937+g)
    leaves=[]
    palette=[[49,102,31],[104,151,42],[71,124,29],[127,165,53],
             [69,110,21],[121,47,68],[54,100,31],[85,132,27]]
    # Irregular bunches of oak leaf, red lettuce and narrow rocket.
    # Each serving has a different mix, orientation and extent at the mouth.
    n=(15,21,16,18)[g]
    focus=(-1.06,-1.94,-1.4,-2.12)[g]
    for i in range(n):
        front=i<6
        a=focus+R.normal(0,.49) if front else R.uniform(0,2*pi)
        kind=R.choice(3,p=((.52,.15,.33),(.2,.5,.3),(.3,.14,.56),(.37,.4,.23))[g])
        phase=R.uniform(0,2*pi)
        x,y=np.meshgrid(np.linspace(-1,1,29),np.linspace(0,1,44))
        blade=np.sin(y*pi)**(.46 if kind==0 else .71)
        lobes=(.24,.13,.39)[kind]*np.sin(y*(35,47,24)[kind]+phase+x*.7)
        broad=blade*(.018,.022,.012)[kind]*R.uniform(.72,1.22)*(1+lobes+.09*np.sin(61*y+phase+x))
        reach=R.uniform(.059,.089) if front else R.uniform(.043,.078)
        along=reach*y+.002*np.cos(13*x+phase)*blade
        across=x*broad+.005*np.sin(7*y+phase)+.009*np.sin(i*3+g)
        xx=cos(a)*along-sin(a)*across
        yy=sin(a)*along+cos(a)*across
        rho=np.hypot(xx,yy)
        curl=np.clip((rho-.044)/.021,0.,1.)
        curl=curl*curl*(3-2*curl)
        basal=.00135*np.sin(13*y+phase)*x+.0011*np.cos(6*x+phase)
        z=basal+.0017*np.sin(1.3*i+g)+curl*(R.uniform(.009,.028)+.009*np.sin(16*y+phase)*x+.004*np.cos(9*x+phase))
        z+=.00075*np.exp(-(x/.09)**2)
        w=np.stack([xx,yy,z],-1).reshape(-1,3)
        tone=palette[R.choice(((0,2,4,7),(5,5,6,0),(1,2,3,7))[kind])]
        vein=.54*np.exp(-(x/.075)**2)+.30*np.maximum(0,np.cos(y*45-abs(x)*5))**13
        c=mesh.tint(tone,len(w))*(.73+.31*y+vein+R.normal(0,.054,x.shape)).reshape(-1,1)
        c+=mesh.color([121,144,58])*np.exp(-(x/.065)**2-3*y).reshape(-1,1)
        leaves.append((w,mesh.grid(*x.shape,False),c))
    return mesh.merge(leaves)

def greens(m,g,p):
    v,f,c=rosette(g)
    # Leaves fan out of the cup and compact against the bread under load.
    v=v.copy()
    free=smooth(np.linalg.norm(p-m.sorig[0,g])/.12)
    v[:,:2]*=.43+.57*free
    v[:,2]*=.62+.38*free
    rel=v+p-bread[g]
    drape=np.clip((np.abs(rel[:,0])-.067)/.014,0,1)
    drape=np.maximum(drape,np.clip((rel[:,1]-.026)/.017,0,1))
    v[:,2]*=1.-.76*drape*free
    # Load-bearing veins touch both the floor and the patty. Let the
    # frills fall past the lip. Displace the salad around the olive pair.
    local=rel[:,:2]
    centre=pocket.seat[g]
    core=np.linalg.norm(local-centre,axis=1)
    if free>.95 and np.linalg.norm(p[:2]-bread[g,:2])<.11:
        # Compress the leaves laterally into the rising side and heel folds.
        # The projecting front frills stay free outside the lip.
        x,y=local.T
        outer=np.clip((y+.081)/.016,0,1)
        limit=.069-.024*np.clip((y+.013)/.043,0.,1.)
        v[:,0]+=outer*(limit*np.tanh(x/limit*1.36)-x)
        v[:,1]-=np.maximum(y-.023,0.)*.86
        local=v[:,:2]+p[:2]-bread[g,:2]
        core=np.linalg.norm(local-centre,axis=1)
        d=local-pocket.aim(g,3)
        d[:,1]-=np.clip(d[:,1],-.011,.011)
        dr=np.linalg.norm(d,axis=1)
        tuck=np.clip((.012-dr)/.004,0,1)
        v[:,:2]+=d*(tuck*np.maximum(0.,.012-dr)/np.maximum(dr,1.e-6))[:,None]
        local=v[:,:2]+p[:2]-bread[g,:2]
        core=np.linalg.norm(local-centre,axis=1)
        low=np.full(len(v),-pocket.bed/2)
        envelope=np.clip((core-m.half_width[g]-.001)/.012,0.,1.)
        # The wet front frill bends down under its own weight, away from
        # the torn chickpea edge. Keep the side salad curled and springy.
        tips=np.clip((-local[:,1]-.063)/.024,0,1)
        v[:,2]*=1.-.74*tips
        high=pocket.bed/2+envelope*(.026-.019*tips)
        v[:,2]=np.clip(v[:,2],low,high)
    return v,f,c

def matrix(m,g,j,bake=None):
    # Continuous paste binds coarse inclusions. Local compacted edge follows
    # the actual packed mass and only the two exterior skins get contact colour.
    R=np.random.default_rng(seed+67*g+13)
    n=187
    a=np.arange(n)*2*pi/n
    limit=m.half_width[g]-.0045
    rad=limit*(1+.037*np.cos(3*a+g)+.026*np.cos(7*a+g*2)
              +.014*np.sin(23*a+2*g)+.009*np.sin(43*a-g))
    fissure=(1-m.bond[g])*np.exp(-((a-4.78)/.117)**2)
    rad-=.019*fissure
    if j==1:
        z=np.linspace(-.004,.004,17)[:,None]
        r=np.broadcast_to(rad[None,:],(len(z),len(rad)))
    else:
        z=(j-1)*np.r_[np.linspace(.004,.0095,7),np.full(54,.0097)][:,None]
        r=np.broadcast_to(rad[None,:],(len(z),len(rad)))*np.r_[np.linspace(1,.94,7),np.linspace(.936,.00001,54)][:,None]
    x=r*np.cos(a)
    y=r*np.sin(a)
    points=np.stack(np.broadcast_arrays(x,y,z),-1)
    R=np.random.default_rng(2147+87*g+j)
    # Keep the boundary shared by neighbouring thermal cells continuous.
    interior=np.sin(np.pi*np.linspace(0,1,len(z)))[:,None,None]
    points+=R.normal(0,.00039,points.shape)*interior
    # Millimetre air cells on the fractured moist rim with an irregular
    # burnt lip. Depress geometry before computing the support hull.
    cell=pores(points.reshape(-1,3),g).reshape(x.shape)
    points[:,:,:2]*=(1.-.038*cell*interior[:,:,0])[:,:,None]
    if j!=1:
        points[:,:,2]+=(j-1)*np.clip((abs(z)-.004)/.005,0,1)*(
            .00048*np.sin(x*409+y*97+g)*np.cos(y*500)
            +R.normal(.00038,.0005,x.shape)-.00134*cell)
    points[:,:,2]=np.clip(points[:,:,2],-m.height_pat,m.height_pat)
    f=mesh.grid(*x.shape)
    v=points.reshape(-1,3)
    v[:,:2]*=np.minimum(1.,m.half_width[g]/np.maximum(1.e-8,np.linalg.norm(v[:,:2],axis=1)))[:,None]
    dose=.38*np.mean(m.brown[g]) if j==1 else m.brown[g,j//2]
    c=crust(v,dose,g,R,bake)
    if bake is not None:return v,None,mesh.color(c)
    return v,f if j else f[:,::-1],grain(v,mesh.color(c),g)

def crust(pos,dose,g,R,bake=None):
    x,y,z=pos.T
    # Differences in packing, curvature and local oil access modulate face conversion.
    coarse=np.sin(162*x+g*1.8+np.sin(353*y))*np.cos(202*y-1.7*g)
    islands=np.cos(90*(x+y)+g)*np.sin(97*x-27*y+g)
    pores=R.normal(0,.17,len(x))
    stain=.99+.36*coarse+.39*islands+pores+.16*np.sin(695*y+128*x)
    # On the vertical crumb faces the oil rises only a few millimetres.
    stain*=.39+.81*np.clip((np.abs(z)-.0025)/.006,0,1)
    stain*=1.14-.31*np.clip((np.hypot(x,y)-.032)/.016,0.,1.)
    if bake is not None:bake["power"].append(np.maximum(.14,stain))
    amount=np.clip(1-(1-dose)**np.maximum(.14,stain),0.,1.)[:,None]
    shade=np.clip(1.+.08*coarse+.07*islands+pores*.70,.58,1.27)[:,None]
    pale=np.array([179,165,111])
    amber=np.array([185,116,48])
    umber=np.array([92,37,12])
    return ((1-amount)**2*pale+2*(1-amount)*amount*amber+amount**2*umber)*shade

def pores(v,g):
    x,y,z=v.T
    a=np.sin(1430*x+389*y+g+.82*np.sin(428*y+311*z))
    b=np.cos(1251*y-830*z+g*2+.76*np.sin(691*x+g))
    c=np.sin(890*x+1413*z-97*y)
    return np.clip((a+b+.5*c-1.15)/1.12,0.,1.)**1.4

def grain(v,c,g,bake=None):
    x,y,z=v.T
    cell=pores(v,g)
    leaf=np.sin(637*x+g+1.2*np.cos(513*y+451*z))*np.cos(431*y+721*z)
    mix=np.clip((leaf-.68)*2.2,0.,.59)[:,None]
    herb=mesh.color([78,104,43])
    if bake is not None:
        bake["bias"].append(mix*herb*(1-.76*cell[:,None]))
        bake["scaled"].append(c*(1-mix)*(1-.76*cell[:,None]))
        # Dynamic pigment uses the two coefficient fields directly.
        return None
    return ((1-mix)*c+mix*herb)*(1-.76*cell[:,None])

def normals(v,faces):
    """Area-weighted normals, with separate islands on cut boundaries."""
    i,j,k=faces.T
    cross=np.cross(v[j]-v[i],v[k]-v[i])
    n=np.column_stack([sum(np.bincount(idx,weights=w,minlength=len(v)) for idx in (i,j,k))
                       for w in cross.T])
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-14)

def torn(m,g,j,v,c,bake=None):
    # A crack in the packed bed opens outward along the weak front grain
    # boundary. Carry the same field through all three thermal cells and
    # through the triangle contact calculation. No new pieces or lot.
    x,y,z=v.T
    axis=.008*np.sin(2.9*g+.7)+.0022*np.sin(530*z+g)+.0015*np.sin(831*y)
    front=np.clip((-y-.024)/.021,0,1)
    weak=np.exp(-((x-axis)/.010)**2)*front
    fine=np.sin(1460*y+718*z+g)*np.cos(1400*x+318*z)
    fracture=np.clip((1-m.bond[g])*3.1+.20*m.comp[g],0,1)
    v[:,1]+=(.009+.0019*fine)*weak*fracture
    # Mid-layer split centres stay moist, enclosed by oil-browned skins.
    core=np.clip(1.-abs(z)/.009,0,1)
    moisture=np.clip(1.-m.migration[g].sum()/(.10*m.group_mass[g]),0,1)
    vein=core*(.32+.67*weak)*(.7+.3*moisture)
    seed=np.clip(.55+fine*.65,0.,1.)[:,None]
    crumb=(mesh.color([193,145,75])*(1-seed)+mesh.color([246,208,128])*seed)
    if bake is not None:
        bake.update(vein=core*(.32+.67*weak),crumb=crumb,wet=.17*front*(.25+.75*weak))
        return v,None
    c+=vein[:,None]*(crumb-c)
    wet=front*(.25+.75*weak)*moisture
    c*=1.-.17*wet[:,None]
    return v,c

@lru_cache(maxsize=4)
def paste_fields(g):
    # Preserve each portion's groove, rim, pore texture and original
    # draw order. Shoulder displacement is evaluated at the live work.
    n=137
    r,a=np.meshgrid(np.linspace(0.,1.,59),np.arange(n)*2*pi/n,indexing='ij')
    R=np.random.default_rng(2841+g)
    phase=R.uniform(0.,2*pi)
    rim=1.+.039*np.cos(3*a+phase)+.024*np.sin(5*a-g)+.014*np.cos(13*a+g)
    groove=2*pi*r*1.72+a+phase+.42*np.sin(3*a)*r
    shoulder=.44+.52*np.exp(-((r-.65)/.215)**2)
    spoon=(.145*np.cos(groove)+.041*np.sin(groove*2.))*np.minimum(1.,r*4)
    texture=R.normal(0,.00017,r.shape)+.00028*np.sin(12*groove)*r
    tone=R.normal(1.,.052,r.size*2)
    tone[R.random(len(tone))<.011]*=.56
    c=mesh.tint([219,191,142],len(tone))*tone[:,None]
    f=np.ascontiguousarray(mesh.grid(len(r)*2,n)[:,::-1])
    return r,r*np.cos(a)*rim,r*np.sin(a)*rim,shoulder,spoon,texture*np.minimum(1.,r*6),f,c

def hummus(m,g):
    from .accel import kernel,ptr
    u=1.-exp(-m.smear_work[g]/.00024)
    r,x0,y0,shoulder,spoon,texture,f,c=paste_fields(g)
    x=x0*(.0174+.0147*u)
    y=y0*(.0173+.006*u)*(1-.36*u*x/.03)
    y+=u*(.0045*(x/.03)**2-.001)*(1 if g%2 else -1)
    edge=np.maximum(0.,1-r**(9.-4*u))**.42
    peak=(1-u)*.022*(1.-.11*r*r)+u*.0168*(shoulder*(1.-.62*x/.03)+spoon)
    high=edge*(peak+texture)
    v=np.empty((2,r.size,3))
    v[0,:,0]=x[::-1].ravel();v[0,:,1]=y[::-1].ravel();v[0,:,2]=high[::-1].ravel()
    v[1,:,0]=x.ravel();v[1,:,1]=y.ravel();v[1,:,2]=0.
    v=v.reshape(-1,3)
    # Re-integrate the same closed mesh at 1.06 g/mL on every deformation.
    terms=np.empty((len(f),3))
    kernel.volume_terms(len(f),ptr(f),ptr(v),ptr(terms))
    vol=abs(terms.sum()/6.)
    v[:,2]*=1.e-6*m.side_mass[5,g]/(1.06*vol)
    v[:,2]-=pocket.down[5]
    return spinxy(v,m.swipe[g]),f,c

def salsa(m,g):
    from .accel import kernel,ptr
    pressure=m.side_support[1,g]/(.05*9.81)
    travel=np.linalg.norm(m.spos[1,g]-m.sorig[1,g])
    spread=.87+.13*smooth(travel/.13)+.058*np.tanh(pressure*.34)
    packed=1-smooth(travel/.075)
    # Retain quadrant confinement, pickup and the two moving contact limits.
    p=np.array([spread,packed,*np.sign(rings[g]),*m.sorig[1,g,:2],*cups[1,:2],
                -pocket.down[1],pocket.up[1]+.0131*packed])
    v,f,c,_=salsa_seed(g)
    out=np.empty_like(v)
    kernel.tomato(len(v),ptr(v),ptr(out),ptr(p))
    return out,f,c

def cucumber(g,i,R):
    ctr=np.array([.019*(i-1),.004*sin(2*i+g),.0042*(i-1)])
    # Rolled edge of the rind, translucent pale cortex and seed locules
    # on both cut surfaces. Parameterise in a fresh local frame per slice.
    n=89
    rad=np.r_[np.linspace(.0001,.0179,22),.01845,.01885,.019,.0191]
    z=np.r_[np.full(22,-.0022),-.00212,-.00189,-.00153,-.0007]
    profile=list(zip(np.r_[rad,rad[::-1]],np.r_[z,-z[::-1]]))
    v,f,c=mesh.lathe(np.zeros(3),profile,[181,207,121],n)
    x,y,h=v.T
    a=np.arctan2(y,x)
    r=np.hypot(x,y)
    lobe=.5+.5*np.sin(3*a+.9*g+i*1.7)
    inside=np.clip((.0135+.002*lobe-r)/.005,0,1)
    rind=np.clip((r-.0174-.00025*np.sin(5*a+g))/.00125,0,1)
    c+=inside[:,None]*(mesh.color([205,218,150])-c)
    c+=rind[:,None]*(mesh.color([46,99,23])-c)
    c*=R.uniform(.91,1.08,(len(c),1))*(1-.24*rind*np.cos(17*a+i))[:,None]
    v[:,:2]*=(1+.023*np.cos(3*a+i)+.012*np.sin(8*a+g)+.007*np.sin(24*a))[:,None]
    v[:,:2]*=R.uniform(.945,1.042,2)
    # Preserve flush interfaces between overlapping sections.
    v[:,2]*=.979+.021*np.sin(151*x+g)*np.cos(124*y+i)
    v[:,2]=np.clip(v[:,2],-.0021,.0021)
    if i==0:v[:,2]-=.0001
    if i==2:v[:,2]+=.0001
    a=R.uniform(0,2*pi)+np.repeat(np.arange(3)*2*pi/3,5)+R.uniform(-.46,.46,15)
    r=R.uniform(.006,.012,len(a))
    seeds=mesh.lumps(np.c_[r*np.cos(a),r*np.sin(a),np.full(len(a),.00195)],
                     [.00175,.00094,.00024],[229,222,168],R,9,6,.05)
    seeds[0][:,2]=np.minimum(seeds[0][:,2],.0021)
    v,f,c=mesh.merge([(v,f,c),seeds])
    return v+ctr,f,c

def olive(g,i,R):
    centre=np.array([-.002+.003*i,.021*i-.011,0.])
    a=np.linspace(-1.41,1.18,19)
    profile=list(zip(.0092*np.cos(a),.0102*np.sin(a)))
    profile+=[(.0031,.00977),(.0026,.010),(.0023,.0097),(.0019,.0085),
              (.0018,-.007),(.0015,-.0099)]
    v,f,c=mesh.lathe(np.zeros(3),profile,[141+g*6,142,53],51)
    c[-51*4:]*=.26
    v[:,0]+=(.14+.09*sin(g+i))*v[:,2]
    v+=R.normal(0,.000063,v.shape)
    c*=R.uniform(.91,1.08,(len(c),1))
    c*=1-.33*np.clip(np.cos(672*v[:,0]+i)+np.sin(880*v[:,1]+g)+np.sin(750*v[:,2])-1.94,0.,1.)[:,None]
    return v+centre,f,c

@lru_cache(None)
def lip_noise(g,side):
        u=sheet(g,side)[0]
        k=u.shape[1]
        R=np.random.default_rng(176+g*2+side)
        vertices,tones=[],[]
        porefield=np.zeros((12,k))
        x,t=np.meshgrid(np.arange(k),np.arange(12))
        for _ in range(138):
            a,b=R.uniform(0,k),R.uniform(1.5,9.5)
            shape=((x-a)/R.uniform(.48,1.92))**2+((t-b)/R.uniform(.71,2.64))**2
            porefield=np.maximum(porefield,R.uniform(.54,1)*np.exp(-shape**1.45))
        for i in range(1,11):
            t=i/11
            q=np.zeros((k,3))
            q[1:-1,1]-=R.uniform(-.00036,.00061,k-2)
            q[1:-1,2]+=R.uniform(-.00012,.00012,k-2)
            q[1:-1,0]+=.00025*np.sin(54*u[0,1:-1]+3*t+g)*np.sin(t*np.pi)
            void=porefield[i]*(np.sin(t*np.pi)**.65)
            q[1:-1,1]+=.0032*void[1:-1]-.00048*np.sin(t*np.pi)

            vertices.append(q)

            pore=R.random((k,1))
            tones.append(mesh.tint([239,219,187],k)*(.67+.48*pore-.22*(pore<.075))*(1-.83*void[:,None]))
        return tuple(zip(vertices,tones))

@lru_cache(None)
def salsa_seed(g):
    R=np.random.default_rng(g+335)
    n=123
    phase=R.uniform(0,2*pi)
    def edge(a):
        return 1+.072*np.sin(3*a+phase)+.05*np.cos(7*a-2*g)+.037*np.sin(13*a+g)+.038*np.cos(22*a+phase)
    def plan(r,a):
        x=.035*r*np.cos(a)*edge(a)
        y=.028*r*np.sin(a)*edge(a)
        return x+.0025*np.sin(147*y+g)*r, y+.002*np.sin(129*x-g)*r+.005
    r,a=np.meshgrid(np.linspace(0,1,43),np.arange(n)*2*pi/n,indexing='ij')
    x,y=plan(r,a)
    noise=.51*np.sin(550*x+g)*np.cos(384*y)+.29*np.cos(993*y-423*x)+R.normal(0,.12,x.shape)
    h=(.010+.002*noise)*np.clip((1-r)*6,0,1)**.49
    v=np.c_[np.r_[x[::-1],x].ravel(),np.r_[y[::-1],y].ravel(),np.r_[h[::-1],0*h].ravel()-.008]
    c=mesh.tint([172,42,15],len(v))*(1+.34*np.r_[noise[::-1],noise].ravel()[:,None])
    pool=v,mesh.grid(len(r)*2,n)[:,::-1],c
    count=202
    a=R.uniform(0.,2*pi,count)
    r=np.sqrt(R.uniform(0.,.94,count))
    x,y=plan(r,a)
    sizes=R.uniform(.0019,.0052,(count,3))*[1.05,.88,1.09]
    ctr=np.c_[x,y,R.uniform(-.0025,.0037,count)]
    palette=np.array([[169,30,14],[208,60,19],[202,39,12],[224,89,36],
                      [143,26,11],[238,137,58],[112,114,39]])
    pigment=palette[R.choice(len(palette),count,p=[.19,.24,.2,.15,.13,.055,.035])]
    v,f,c=mesh.lumps(ctr,sizes,pigment,R,12,9,.093,.67)
    d=v.reshape(count,-1,3)-ctr[:,None,:]
    twist=R.uniform(-pi,pi,(count,1))
    # Sloping cut faces, torn edges and contrasting skin at a subset of rims.
    x,y,z=d.transpose(2,0,1).copy()
    d[:,:,0]=x*np.cos(twist)-y*np.sin(twist)+.23*z
    d[:,:,1]=y*np.cos(twist)+x*np.sin(twist)
    d[:,:,2]=z+x*R.uniform(-.53,.43,(count,1))
    v=(d+ctr[:,None,:]).reshape(-1,3)
    c.reshape(count,-1,3)[x>sizes[:,None,0]*.69]*=[.88,.46,.33]
    c*=R.uniform(.83,1.13,(len(c),1))
    # Embedded seeds and small flecks of pulp adhere to these same cut faces.
    sel=R.integers(0,len(v),1110)
    rr=R.uniform(.0003,.00165,(len(sel),1))*[1.21,.73,.57]
    cc=palette[R.integers(0,5,len(sel))].copy()
    cc[::17]=[250,184,90]
    cc[3::43]=[107,101,36]
    v,f,c=mesh.merge([pool,(v,f,c),mesh.lumps(v[sel],rr,cc,R,8,5,.14)])
    # Wet contact line. Keep the outer pulp in lobes of different depth.
    rad=np.hypot(v[:,0]/.035,(v[:,1]-.005)/.028)
    run=np.clip((rad-.61)*2.2,0.,1.)
    v[:,2]+=run*(.0011+.0013*np.sin(v[:,0]*380+g*3+v[:,1]*250))
    return v,f,c,R.bit_generator.state

@lru_cache(None)
def aperture_fields(g):
    # The lower leaflet, topology, lip noise and crumb albedo do not
    # depend on the contact gap. Keep the exact original material grid.
    rest,faces,colour=pitta(g,0.,0.)
    u,v,thick,spots,rough,edge=sheet(g,1)
    x,_,_=pocket.cross_section(g,u,v,0.,1)
    x0=pocket.width[g]*u
    curve=(.0052*np.sin(4*u+1.6*g)+.0022*np.cos(9*u-2*g))*np.sin(np.pi*v)
    bevel=edge[None,:]*np.exp(-v*34.)
    flank=np.clip((1-abs(u))/.354,0.,1.)
    flank=flank*flank*(3.-2.*flank)
    sag=np.clip((-x-.021)/.061,0.,1.)
    sag=sag*sag*(3-2*sag)
    free=np.clip((x-.053)/.032,0.,1.)
    curl=.353*sag+.18*free*free*(3-2*free)
    curl*=1+.16*np.sin(13*v+g+3*u)
    dome=np.sin(np.pi*v)*(1-u*u)
    dome0=104*x+g
    crown=np.exp(-v*21)*(.001+.00105*np.sin(29*u+g)+.00062*np.cos(64*u+3*g))
    spread=.0051+.00091*np.sin(8*v+g+u)+.00063*np.cos(19*v-4*u+g)
    spread+=.00035*np.sin(40*v+g+u)*np.cos(u*67)
    bend=np.clip((v-.49)/.39,0.,1.)
    dy=spread*(bend**2*(3-2*bend))
    origin=np.asarray(pocket.front(g,x0,0.,1))
    delta=(1-(x0/pocket.width[g])**4)
    r=x0/pocket.width[g]
    fringe=.022+.005*np.cos(4*r+g)+.003*np.sin(13*r+g)
    return rest,faces,colour,v,thick,origin,delta,fringe,curve,flank,curl,bevel,dome,dome0,crown,dy

def loaded_loaf(g,gap,geometry):
    rest,f,c,v,thick,origin,delta,fringe,curve,flank,curl,bevel,dome,dome0,crown,dy=aperture_fields(g)
    if not geometry:return None,f,c
    y=(origin+delta*min(1.,gap/.055)*fringe)*(1-v)+pocket.heel[g]*v
    y+=curve
    back=np.clip((pocket.heel[g]-y)/.034,0.,1.)
    back=back*back*(3.-2.*back)
    gathered=np.clip((y+.001)/.063,0.,1.)
    drape=.28*gathered*gathered*(3-2*gathered)
    z=pocket.floor+gap*flank*back*(1.-curl)*(1.-drape)
    y+=bevel
    outer=z+thick
    outer+=dome*min(1,gap/.035)*(.0023+.0014*np.sin(dome0+68*y)+.0016*np.cos(y*163+g*3))
    outer+=crown
    outer=np.maximum(outer,z+.00365)
    points=rest.copy()
    side=points[len(points)//2:]
    n=v.size
    side[:n,1]=y.ravel()
    side[n:2*n,1]=(y+dy).ravel()
    side[:n,2]=z.ravel()
    side[n:2*n,2]=outer.ravel()
    width=v.shape[1]
    for i,(noise,_) in enumerate(lip_noise(g,1)):
        a=2*n+i*width
        t=(i+1)/11
        side[a:a+width,1:]=side[:width,1:]*(1-t)+side[n:n+width,1:]*t+noise[:,1:]
    side[:,1:]+=bread[g,1:]
    return points,f,c
