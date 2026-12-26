"""Whole fruit and aubergine profiles on the original contact actors."""
import math
import numpy as np
from . import visual as v

def fruit_shape(kind,u,angle):
    """Radius factors and normalized height, including a shallow blossom recess."""
    pear=kind=='pear'
    q=np.clip(u,0.,1.)
    lateral=.018*math.cos(5*angle+q)+.016*math.sin(3*angle-q)
    if pear:
        radius=np.interp(q,[0,.036,.12,.22,.32,.43,.50,.61,.71,.79,.91,.978,1.],
                                [.42,.68,.897,.977,.994,.96,.89,.746,.57,.465,.39,.313,.189])
        z=q-.5+.009*math.sin(4.*angle)*q**3
    else:
        radius=np.interp(q,[0,.031,.104,.235,.425,.609,.74,.86,.951,.993,1.],
                                [.32,.49,.683,.85,.972,1.,.978,.909,.758,.525,.30])
        z=q-.5+.03*math.cos(5.*angle)*q**5-.043*q**30
    return radius*(1.+lateral),z


def rind(kind,angle,u,ripe):
    pear=kind=='pear'
    side=.5+.5*math.cos(angle-.23)
    speck=.08*math.sin(13*angle+1.4*math.cos(u*5))+.047*math.sin(51*angle+u*3)
    shade=.934+speck
    if ripe:
        c=(.52+.199*side,.518-.216*side**6,.042) if pear else (.503+.275*side,.008+.061*side**5,.007)
    else:
        c=(.126+.096*side,.287+.078*side,.038) if pear else (.284+.182*side,.469+.085*side,.034)
    return tuple(x*shade for x in c)


def stem(m,pear,height,leaves=True):
    z=height*(.49 if pear else .439)
    d=.014 if pear else .011
    for i in range(9):
        u=i/8
        m.lump(((.004*u+.003*u*u) if leaves else .0033*u,.002*u,z+u*d),(.0021-.00057*u,.00186,.0027),
               (.114+.027*u,.053,.014),10,5)
    if not leaves:return
    m.lump((.013,.005,z+d*.77),(.009,.0037,.00124),(.048,.17,.022),14,6,yaw=.45)
    m.lump((.014,.005,z+d*.79),(.009,.0004,.00131),(.16,.22,.047),10,6,yaw=.45)


def spare(stage,root,index,envelope=None):
    kind='pear' if index else 'apple'
    height=.078 if index else .068
    origin=-.034+height*.5
    edge=.031 if index else .0361
    m=v.Surface()
    total=72
    for j,t in enumerate(np.linspace(0.,1.,36)):
        for i in range(total):
            a=math.tau*i/total
            r,z=fruit_shape(kind,t,a)
            m.pts.append((r*edge*math.cos(a),r*edge*math.sin(a),origin+z*height))
            m.colours.append(rind(kind,a,t,False))
            if j:
                k=j*total+i
                nb=j*total+(i+1)%total
                m.faces.append((k-total,nb-total,nb,k))
    for i in (0,35):
        seq=tuple(range(i*total,(i+1)*total))
        m.faces.append(seq if i else seq[::-1])
    rng=np.random.default_rng(511+index)
    for _ in range(128):
        a,t=rng.uniform([0.,.12],[math.tau,.911])
        r,z=fruit_shape(kind,t,a)
        m.lump((r*edge*math.cos(a),r*edge*math.sin(a),origin+z*height),
               (.00046,.00043,.00041),(.431,.404,.119),6,4)
    stem(m,index,height+.0 if not index else height+.01)
    if envelope is not None:
        # Pressed bottom keeps a finite resting patch on a real counter.
        from .cargo import fit_buds
        from pxr import UsdPhysics as P
        fit_buds(m,envelope)
        skin=m.emit(stage,root,'Skin')
        P.CollisionAPI.Apply(skin.GetPrim()).CreateCollisionEnabledAttr(True)
        P.MeshCollisionAPI.Apply(skin.GetPrim()).CreateApproximationAttr('convexHull')
    else:m.emit(stage,root,'Skin')


def core(stage,root,p):
    m=v.Surface()
    r=p.size[0]*.5
    h=p.size[-1]
    m.lump((0,0,-.00085),(r,r,.468*h),(.723,.601,.298),24,16,exponent=.43)
    m.lump((0.,0.,.432*h),(r*.887,r*.887,.052*h),rind(p.kind,1.,1.,True),24,6)
    for j in range(5):
        a=math.tau*j/5
        m.lump((.948*r*math.cos(a),.948*r*math.sin(a),.001*math.sin(j)),
               (.0015,.0018,.0038),(.096,.039,.011),9,5,yaw=a)
    stem(m,p.kind=='pear',h,leaves=False)
    end=h*(.49 if p.kind=='pear' else .439)+(.014 if p.kind=='pear' else .011)+.0027
    start=.478*h
    v.rect(stage,root,'Stalk',(.00167,.00096,(end+start)/2),(.0035,end-start),None)
    m.emit(stage,root,'StemAndSeeds')


def wedge(stage,root,p):
    """Ripe half-profiles swept over each physical wedge. Matching edges on seams."""
    ri,ro,arc=p.shape
    h=p.size[2]
    rho=(ri+ro)*.5
    kind=p.kind
    a=p.angle
    def xyz(u,r,z):
        return (r*math.cos(u)-rho*math.cos(a),r*math.sin(u)-rho*math.sin(a),z*h)
    flesh=(.831,.721,.428) if kind=='apple' else (.879,.826,.589)
    m=v.Surface()
    angles=np.linspace(a-.502*arc,a+.502*arc,22)
    def chart(t,u):
        r,z=fruit_shape(kind,t,u)
        q=max(.0007,ro*r-ri)
        # Slightly flattened blossom end provides a bearing surface after cutting.
        return max(ri+q,ro*(.742 if kind=='pear' else .682)) if t<.09 else ri+q,z
    for i,u in enumerate(angles):
        edge=[]
        for t in np.linspace(0.,1.,34):
            radius,z=chart(t,u)
            edge.append((xyz(u,radius,z),rind(kind,u,t,True)))
        edge.extend([(xyz(u,ri,.454 if kind=='apple' else .49),flesh),(xyz(u,ri,-.483),flesh)])
        size=len(edge)
        for j,(pt,c) in enumerate(edge):
            m.pts.append(pt)
            m.colours.append(c)
            if i:
                k=i*size+j
                nb=i*size+(j+1)%size
                m.faces.append((k-size,k,nb,nb-size))
    for side in (0,len(angles)-1):
        seq=[]
        for i in range(size):
            seq.append(len(m.pts))
            m.pts.append(m.pts[side*size+i])
            m.colours.append(flesh)
        m.faces.append(seq if side==0 else seq[::-1])
    rng=np.random.default_rng(51+int(10*a))
    for _ in range(33):
        u,t=rng.uniform([a-arc*.46,.13],[a+arc*.46,.823])
        radius,z=chart(t,u)
        m.lump(xyz(u,radius,z),(.00037,.00036,.00048),(.773,.512,.145),6,3)
    m.emit(stage,root,'OuterSkin').CreateDoubleSidedAttr(True)


def aubergine(stage,root,p):
    """An asymmetric purple berry with longitudinal streaks and paired seed beds."""
    j,n=p.shape
    h=p.size[0]*.5
    r=p.size[1]*.5
    serial=int(p.lot[-1])
    angle0=.73*serial
    mesh=v.Surface()
    def profile(x,a):
        t=(j+1+(x+h)/(2*h))/(n+2.)
        # Calyx end, tapered neck, broad belly, blossom end.
        factor=np.interp(t,[0.,.046,.119,.241,.348,.484,.6,.73,.827,.918,.976,1.],
                           [.417,.642,.789,.885,.933,.985,.991,1.,.971,.908,.563,.038])
        wave=.018*math.sin(5*a+.91*t+angle0)+.008*math.cos(3*a-t)
        r0=r*factor*(1.+wave)
        dz=-.64*r*(1.-factor)
        curve=.003*math.sin(math.pi*t+.4)*(1 if serial==1 else -1)
        return t,curve,dz,r0
    count=56
    for k,x in enumerate(np.linspace(-h,h,9)):
        for i in range(count):
            a=math.tau*i/count
            t,y,z,r0=profile(x,a)
            shade=.83+.145*math.cos(11*a+.83*t)**2+.053*math.sin(31*a+2*t)
            light=.5+.5*math.sin(a-2.*t+angle0)
            c=(.083+.041*light,.009+.005*light,.071+.029*light)
            mesh.pts.append((x,y+math.cos(a)*r0,z+math.sin(a)*r0))
            mesh.colours.append(tuple(q*shade for q in c))
            if k:
                idx=k*count+i
                nx=k*count+(i+1)%count
                mesh.faces.append((idx-count,nx-count,nx,idx))
    rng=np.random.default_rng(931+serial*100+j)
    for side in (-1,1):
        x=side*h
        t,y,z,r0=profile(x,0)
        skin=t<.0001 or t>.9999
        center=len(mesh.pts)
        mesh.pts.append((x,y,z))
        mesh.colours.append((.046,.016,.031) if skin else (.749,.686,.439))
        for i in range(count):
            a=math.tau*i/count
            *_,rr=profile(x,a)
            mesh.pts.append((x,y+rr*.973*math.cos(a),z+rr*.973*math.sin(a)))
            mesh.colours.append((.046,.016,.031) if skin else (.859,.801,.494))
            mesh.faces.append((center,center+1+i,center+1+(i+1)%count))
            e=8*count if side>0 else 0
            mesh.faces.append((center+1+i,center+1+(i+1)%count,e+(i+1)%count,e+i))
        if skin:continue
        for lobe in range(4):
            a=math.tau*lobe/4+t*1.4+angle0
            for k in range(13):
                angle=a+(k-6)*.081
                frac=.45+.102*math.sin(k*.52)+rng.uniform(-.088,.088)
                radius=r0*frac
                w=rng.uniform(.00055,.00087)
                mesh.lump((x+side*.00020,y+radius*math.cos(angle),z+radius*math.sin(angle)),
                          (.00024,w,w*1.32),(.513,.319+.12*rng.random(),.118),7,4)
    if j==-1:
        # Five irregular sepals and a woody stem on the discarded crown.
        _,yc,zc,_=profile(-h,0.)
        for i in range(5):
            a=math.tau*i/5+angle0
            for k in range(9):
                f=k/8
                x=-h+1.69*h*f
                _,y,z,rad=profile(x,a)
                w=.0067*(1.-f)+.0017
                mesh.lump((x,y+rad*math.cos(a),z+rad*math.sin(a)),
                          (.00188,w*.66,w*.66),(.119+.056*f,.206-.034*f,.037),8,5)
        mesh.lump((-h-.002,yc,zc),(.008,.014,.013),(.137,.199,.048),12,8)
        for i in range(9):
            mesh.lump((-h-.004-.0025*i,yc+.0002*i,zc+.0009*i),
                      (.004,.0051-.00016*i,.0053-.00016*i),(.084+.004*i,.149,.034),11,7)
    # The berry and flexible calyx settle at a common tangent to the board.
    mesh.pts=[(x,y,max(z,-r+.00009)) for x,y,z in mesh.pts]
    mesh.emit(stage,root,'Aubergine').CreateDoubleSidedAttr(True)
