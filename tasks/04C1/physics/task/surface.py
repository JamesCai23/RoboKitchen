"""Material coordinates of the visible solids and the mobile pan film."""
import numpy as np
from pocket import *
import utensils as tools

def extrude(idx,nx,ny):
    a=np.arange(nx*ny).reshape(nx,ny)
    rim=np.r_[a[:,0],a[-1,1:],a[-2::-1,-1],a[0,-2:0:-1]]
    adjacent=np.roll(rim,-1)
    n=nx*ny
    return np.vstack([idx[:,::-1],idx+n,np.column_stack((rim,adjacent,adjacent+n,rim+n))])

def curd_field(x):
    # Shared volumetric coordinates keep both sides of the quarter cuts paired.
    def irregular(freq,seed):
        rng=np.random.default_rng(seed)
        return np.sin(x@(rng.normal(size=(3,7))*freq)+rng.random(7)*6.28).sum(axis=1)*.535
    granular=irregular(1670,182)
    cellular=irregular(705,719)
    fleck=irregular(3448,50)
    sponge=irregular(312,613)
    # Pressed curds have dense patches and rounded air pockets on several
    # scales. The same volumetric field continues through the slit.
    pits=np.clip((granular+.31*cellular+.22*fleck+.26*sponge-1.32)*1.4,0,1.)
    voids=pits*pits*(3.-2.*pits)+.51*np.clip(fleck+.40*granular-1.25,0.,1.)
    base=np.clip(.973+.028*cellular+.022*fleck+.024*sponge-.238*voids,.51,1.07)
    return base,voids,cellular

def curd_shape(i,axis,side,p):
    xyz=p.copy()
    if axis==3:xyz[:,2]=SZ/2
    g=xyz+OFF[i]
    base,voids,grain=curd_field(g)
    if axis<3:
        # Soft corners are calculated in the parent block before quartering.
        core=np.clip(g,[-SX+.0016,-SY+.0016,-SZ/2+.0016],[SX-.0016,SY-.0016,SZ/2-.0016])
        d=g-core
        length=np.linalg.norm(d,axis=1)
        decay=np.minimum(1.,.0016/np.maximum(length,.00001))
        xyz=core+decay[:,None]*d-OFF[i]
        edge_distance=np.delete(np.array([SX,SY,SZ])*.5-abs(p),axis,axis=1).min(axis=1)
        fade=np.clip(edge_distance/.0015,0.,1.)
        indent=(.00038*voids+.000046*grain)*fade
        # Internal boundaries use a common signed displacement at matching points.
        xyz[:,axis]-=np.where(abs(g[:,axis])<.00001,indent*.45,side*indent)
    return xyz,base

def mouth(u):
    # Round the hinge at the lower crease, with nearly parallel upper walls.
    return np.sqrt(np.maximum(0.,1.-np.maximum(0.,1.-4.25*u)**2))

def plies(m,i,x,y,ripple,free=False):
    """Fold about the same bight throughout. Creep at each unsupported
    end is in material coordinates, including the tips attached to the dish."""
    q=m.fold[i].q/2
    r=FILLET/2
    s=abs(y)
    phi=np.minimum(s/r,q)
    run=np.maximum(0.,s-r*q)
    yy=np.sign(y)*(r*np.sin(phi)+run*np.cos(q))
    zz=r*(1.-np.cos(phi))+run*np.sin(q)
    state=m.inserts
    melt=m.food.melt[i]
    outside=np.clip((abs(x)-SX/2)/END,0.,1.)
    front=x<0.
    h=state.ceiling[i]
    width=FILLET*DEPTH/h
    top_room=state.bottom_gap[i]-.00010
    upright=max(0.,float(m.rot[i].as_matrix()[2,2]))
    sag=state.sag[i]
    draw=state.draw[i]*front
    floor=PLATE[2] if np.linalg.norm(m.pos[i,:2]-PLATE[:2])<.1 else (
        PAN[2] if np.linalg.norm(m.pos[i,:2]-PAN[:2])<.09 else BOARD[2])
    room=m.cheese[i].p[2]-floor-.00008
    # The bending radius grows from the inside to the outside of each
    # ply. Offset the neutral axis as paste feeds the extended bridge.
    mobile=melt*upright
    angle=.5*np.pi*outside**1.13
    arc=np.sin(angle)
    bend=1.-np.cos(angle)
    bridge=np.sin(np.pi*outside**2)**2
    neck=1./np.sqrt(1.+draw*bridge/.00135)
    length=sag+draw
    if upright>.992 and m.seated[i]:
        length=np.minimum(length,max(0.,room))
    layers=[]
    for sign in (-1,1):
        ply=r-.00005*(1.-melt)
        yp=yy-sign*ply*np.sign(y)*np.sin(phi)
        zp=zz+r+sign*ply*np.cos(phi)
        if m.seated[i]:
            zeta=np.clip(zp/DEPTH,0.,1.)
            relative=yp/FILLET
            rim=2*zeta-1.
            side=np.sign(x)
            # Hot overhang rounds into a pendant lobe with a narrow neck.
            # Axial extension thins both transverse dimensions. The cold
            # cavity and the inverted pan keep their own pressure stops.
            phase=2.68*i+1.88*side
            shoulder=mobile*arc
            # The exposed fold broadens outside the compressed lip. Let
            # the outer material lead the flow, rolling off across its width
            # and rounding the skirt at the ceramic contact.
            radial=.00325+.00276*rim*neck
            radial*=1.+.073*np.sin(phase+bend*3.)-.28*relative**2
            xx=x+side*mobile*(radial*arc-outside*END)
            spread=state.end_width[i]*(1.21+.22*np.cos(phase)+.20*np.sin(4.*bend+phase))
            spread*=1.-.30*rim**4
            # Heat spreads the sides even during inverted pan contact.
            sideflow=melt*arc*(.58+.42*upright)
            span=width+(spread*neck-width)*sideflow
            tongue=relative+.18*np.sin(phase+.61*rim)
            lag=.0078*tongue**2+.0014*np.sin(phase+4.7*relative)**2
            lag*=1.-np.clip(draw/.020,0.,.84)
            zp=h*zeta*(1.-mobile*bend)-length*bend
            zp+=mobile*bend*(lag+.0018*rim**2-.0016)
            zp-=.0012*shoulder*relative**2*np.maximum(0.,1.-bend)
            # The unsupported crest rounds over in the last few mm.
            zp-=mobile*.0007*np.clip((abs(x)-.025)/.007,0.,1.)*zeta**3*relative**2
            pinch=(0. if free else state.pinched[i])*front*arc*np.exp(-((xx+.0351)/.0026)**2)
            span=np.maximum(.00036,span-pinch*np.exp(-((zp-state.lobe_z[i])/.005)**2))
            yp=relative*span+sideflow*(.0009*np.sin(phase+3.7*bend+zeta*1.2)+.00029*side)
            xx+=side*.19*pinch
            zp+=ripple*.16*np.sin(np.pi*zeta)*(1.-shoulder)
            zp=np.minimum(zp,top_room)
            if upright>.992:zp=np.maximum(zp,-room)
        else:
            xx=x
            # The contacting underside lies on the worktop at rest.
            zp+=ripple*.21*(.5+.5*sign)
        layers.append(np.column_stack([xx,yp,zp]))
    pts=np.vstack(layers)
    if m.seated[i]:
        if not free and m.probe==i and m.exposed_force>0.:
            # Local compliant surface stop around both spherical ends.
            inv=m.rot[i].inv()
            tips=inv.apply(np.array([h.p for h in m.tips])-m.cheese[i].p)
            for tip,d in zip(tips,inv.apply(tools.axes(m))):
                delta=pts-tip
                u=np.clip((delta*d).sum(axis=1),0.,.009)
                centre=tip+u[:,None]*d
                r=tools.TIP+u*(tools.HEEL-tools.TIP)/tools.LENGTH
                dist2=np.sum((pts[:,[0,2]]-centre[:,[0,2]])**2,axis=1)
                limit=abs(centre[:,1])-r*np.exp(-dist2/(2.4*r*r))-.00008
                w=np.exp(-dist2/.000014)
                side=np.sign(tip[1])
                lateral=side*pts[:,1]
                softened=lateral-w*np.maximum(0.,lateral-limit+.0006)
                pts[:,1]=side*np.minimum(np.maximum(softened,0.)+np.minimum(lateral,0.),limit)
        pts=m.rot[i].apply(pts)
    return pts+m.cheese[i].p

def probe_depth(m,i,tips):
    # Query the actual exposed plies in material coordinates before tip
    # compression. Both opposed tips must be supported by warm paste.
    x,y=np.meshgrid(np.linspace(-.038,-.032,25),np.linspace(-.0185,.0185,67))
    world=plies(m,i,x.ravel(),y.ravel(),np.zeros(x.size),free=True)
    p=m.rot[i].inv().apply(world-m.cheese[i].p)
    values=[]
    for tip in tips:
        d2=((p[:,[0,2]]-tip[[0,2]])**2).sum(axis=1)
        reach=np.sqrt(np.maximum(0.,tools.TIP**2-d2))
        overlap=(p[:,1]-tip[1])*np.sign(tip[1])+reach
        values.append(float(np.maximum(0.,np.where(reach>0.,overlap,0.).max())))
    return min(values)


def band(m,i,x,y,ripple):
    sign=np.sign(y)
    angle=np.where(y<0.,m.wrap[i].q,m.inserts.far[i].q)
    reach=abs(y)
    wall=np.minimum(np.maximum(0.,reach-WRAP_W),WRAP_H)
    tail=np.maximum(0.,reach-WRAP_W-WRAP_H)
    # Route the surplus down the far side, outside the first ply.
    top=np.minimum(tail,2*WRAP_W+.00035)
    return_len=tail-top
    a=np.minimum(angle,math.pi/2)
    b=angle+np.clip((angle-2.7)/(math.pi-2.7),0,1)*math.pi/2
    side=np.minimum(reach,WRAP_W)+wall*np.cos(a)+top*np.cos(angle)+return_len*np.cos(b)
    z=wall*np.sin(a)+top*np.sin(angle)+return_len*np.sin(b)
    outer=(y>0)*np.clip(tail/.003,0.,1.)*np.maximum(0.,-np.cos(angle))
    z+=.00024*outer
    normal=np.where(wall==0.,0.,np.where(tail>0.,np.where(return_len>0.,b,angle),a))
    closed=m.inserts.bearing[i]
    # Both cut edges coincide before the blade completes the interface.
    seam_noise=np.sin(1540*y+65*np.sin(27*y))*.000041
    if not closed:
        xx=x+seam_noise*(abs(x)/.023)**10
    else:
        xx=x+ripple*(.12+.82*(abs(x)/.023)**9)
    yy=sign*(side+np.clip(ripple,-.00011,.00012)*np.sin(normal))
    relief=np.clip(ripple,-.000075,.000075) if closed else .4*ripple
    zz=z-relief*np.cos(normal)
    if closed:
        zz=np.maximum(zz,-.000027)
        # Under pan pressure the two thin sheets compress against the curd.
        if m.rot[i].as_matrix()[2,2]<-.99 and m.pan_touch[i]:
            zz-=np.clip((zz-SZ+.001)/.001,0,1)*(.000224+.00019*outer)
            zz=np.minimum(zz,SZ+.000152)
    pts=np.column_stack([xx,yy,zz])
    if closed:
        shift=UNDER+m.inserts.tuck[i]
        pts=m.rot[i].apply(tools.seat(m,i,pts+shift)-shift)
    return pts+m.nori[i].p
