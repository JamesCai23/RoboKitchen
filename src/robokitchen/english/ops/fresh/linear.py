"""Long vegetables. Bonds connect the actual food bodies until a supported press."""
import math
import numpy as np
from . import visual as v,room,surfaces,courgette,solid
from .stock import Part,Press,COLOUR
from .handling import Hold, Group, transfer

FLAT=np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])


def rounds(parts,tools,kind,k,center,n,diam,thickness,grams,each_dest,home=None,trim=True):
    x,y=center
    lot=kind+str(k+1)
    names=[]
    for i in range(-int(trim),n+int(trim)):
        offset=(i-(n-1)/2)*thickness
        p=(x+offset,y,room.BOARD+.0005+diam/2)
        d=diam
        if kind=='carrot':
            d=.034-.0095*(min(n,max(0,i+.5))/n)**1.52
            p=(p[0],y,room.BOARD+.0005+d*.5)
        if i in (-1,n):
            item=f'End{k}_{i+1}'
            length=thickness
            if kind=='carrot':
                length=.017 if i<0 else .034
                p=(x+(-1 if i<0 else 1)*(.5*thickness*n+.5*length),y,p[2])
            parts.append(Part(item,lot,kind,grams*.045,(length,d,d),p,-1,0.,'end',(i,n)))
        else:
            item=f'Round{k}_{i:02d}'
            fraction=1./n
            if kind=='carrot':
                fraction=d*d/sum((.034-.0095*((j+.5)/n)**1.52)**2 for j in range(n))
            parts.append(Part(item,lot,kind,grams*(.91 if trim else 1.)*fraction,
                              (thickness,d,d),p,each_dest[i],0.,'round',(i,n)))
        names.append(item)
    length=thickness*len(names)
    tools.append(Press('Knife'+str(k),lot,center,home or (x,.248),'coins',
                       (length/2,len(names),thickness,diam),tuple(names),diam))
    return length


def batons(parts,tools,kind,k,center,nrow,ncol,length,width,grams,dest,home=None):
    x,y=center
    lot=kind+str(k+1)
    names=[]
    height=nrow*width
    for row in range(nrow):
        for col in range(ncol):
            name=f'Baton{k}_{row}{col}'
            p=(x,y+width*(col-(ncol-1)*.5),room.BOARD+.0005+width*(row+.5))
            parts.append(Part(name,lot,kind,grams*.92/(ncol*nrow),(length,width,width),p,
                              dest,0.,'baton',(row,col,nrow,ncol)))
            names.append(name)
    for j,s in enumerate((-1,1)):
        name=f'BatonEnd{k}_{j}'
        trim=(.018 if s<0 else .049) if kind=='carrot' and nrow==4 else .012
        p=(x+s*(length*.5+trim*.5),y,room.BOARD+.0005+height*.5)
        parts.append(Part(name,lot,kind,grams*.04,(trim,width*ncol,height),p,-1,0.,'end',(j*2-1,1)))
        names.append(name)
    tools.append(Press('Knife'+str(k),lot,center,home or (x,.248),'batons',
                       (length/2,ncol,width,nrow),tuple(names),height))
    return length


def peel(parts,tools,k,lot,center,length,width,h):
    x,y=center
    p=(x,y,room.BOARD+.0005+h+.0014)
    name='Ribbon'+str(k)
    parts.append(Part(name,lot,'carrot',3.,(length,width,.0025),p,-1,0.,'peel'))
    home=((1 if x>0 else -1)*.405,.228)
    tools.append(Press('Peeler'+str(k),lot,center,home,'peel',(length/2,width),
                       (name,),h+.0027))


def catalog(key,parts,tools):
    if key in ('01P','02E'):
        carrot=key=='02E'
        kind='carrot' if carrot else 'courgette'
        a=(-.119,-.022)
        b=(.119,-.022)
        w=.00765 if carrot else .0104
        diam=.034 if carrot else .043
        nr=4 if carrot else 2
        l=rounds(parts,tools,kind,0,a,12,diam,.012,147. if carrot else 222.,[0]*12)
        m=batons(parts,tools,kind,1,b,nr,4,.116 if carrot else .15,w,147. if carrot else 145.,1)
        if carrot:
            peel(parts,tools,0,'carrot1',a,l-.012,.012,diam)
            peel(parts,tools,1,'carrot2',b,m,.016,nr*w)
    elif key=='05E':
        for k in range(2):
            rounds(parts,tools,'aubergine',k,((k-.5)*.226,-.03),8,.056,.014,289.,[1-k]*8)
    elif key in ('06P','08P','10P'):
        n=9 if key=='06P' else 8
        for k in range(2):
            dest=[1-k]*n if key!='06P' else [1]*6+[0]*3
            rounds(parts,tools,'cucumber',k,((k-.5)*.231,-.104),n,.034,.013,112.,dest,
                   home=((k-.5)*.365,.309),trim=key=='06P')
    return parts,tools


def knife(stage,root,u):
    half=u.shape[0]
    if u.mode=='coins':
        _,n,w,d=u.shape
        for j in range(n-1):
            x=(j+1-n*.5)*w
            v.rect(stage,root,'blade'+str(j),(x,0,.010),(.0026,d+.019,.020),v.SILVER)
        v.rect(stage,root,'bar',(0.,0.,.023),(2*half+.01,.008,.006),v.SILVER)
    if u.mode=='batons':
        _,cols,w,rows=u.shape
        for j in range(cols-1):
            y=(j+1-cols*.5)*w
            v.rect(stage,root,'blade'+str(j),(0,y,.010),(2*half,.0024,.02),v.SILVER)
        for i,s in enumerate((-1,1)):
            v.rect(stage,root,'end'+str(i),(s*half,0,.010),(.0026,w*cols+.013,.02),v.SILVER)
        v.rect(stage,root,'bar',(0.,0.,.023),(2*half+.01,.008,.006),v.SILVER)
    if u.mode=='peel':
        for j in (-1,1):
            v.rect(stage,root,f'razor{j+1}',(0.,j*.004,.003),(2*half,.002,.006),v.SILVER)
        v.rect(stage,root,'bar',(0.,0.,.019),(2*half+.01,.008,.006),v.SILVER)
        for j in (-1,1):
            v.rect(stage,root,f'neck{j+1}',(j*half,0.,.011),(.006,.014,.022),v.SILVER)
    for i,s in enumerate((-1,1)):
        v.rect(stage,root,'handle'+str(i),(s*(half+.003),0,.029),(.017,.056,.017),v.INK)
        for j in (-1,1):
            v.rect(stage,root,f'rivet{i}_{j+1}',(s*(half+.003),j*.015,.0375),(.002,.001),v.SILVER,False)


def cross_section(stage,obj,p):
    if p.kind=='aubergine':
        from .orchard import aubergine
        return aubergine(stage,obj,p)
    x,y,z=p.size
    h=x/2
    rt=y/2
    rz=z/2
    rind,flesh=COLOUR[p.kind]
    if p.kind=='carrot':
        rind=tuple(.26*a+.74*b for a,b in zip(rind,flesh))
    m=v.Surface()
    count=90 if p.kind=='courgette' else 40
    first=p.form=='end' and p.shape[0]<0
    last=p.form=='end' and not first
    taper=.40 if p.kind=='carrot' else .65
    # Preserve a common cross-section between adjacent slices.
    stations=[(-h,taper if first else 1.),(0.,.9 if first or last else 1.),(h,taper if last else 1.)]
    for j,(dx,r) in enumerate(stations):
        for i in range(count):
            a=i*math.tau/count
            dy=math.cos(a)
            dz=math.sin(a)
            r0=r*(1+.009*math.sin(7*a))
            m.pts.append((dx,r0*dy*rt,r0*dz*rz))
            if p.kind=='courgette':
                m.colours.append(courgette.skin(a,p.p[0]+dx))
            else:
                m.colours.append(tuple(t*(.892+.09*math.cos(9*a+dx)**2) for t in rind))
            if j:
                k=j*count+i
                nb=j*count+(i+1)%count
                m.faces.append((k-count,nb-count,nb,k))
    for dx,r in (stations[0],stations[-1]):
        skin=first and dx<0 or last and dx>0
        centre=len(m.pts)
        m.pts.append((dx,0.,0.))
        m.colours.append(rind if skin else flesh)
        for i in range(count):
            a=i*math.tau/count
            m.pts.append((dx,rt*r*math.cos(a),rz*r*math.sin(a)))
            m.colours.append(rind if skin else tuple(c*.904 for c in flesh))
            nxt=(i+1)%count
            m.faces.append((centre,centre+1+i,centre+1+nxt))
        if skin:continue
        if p.kind=='carrot':
            m.lump((dx,0,0),(.00015,rt*.47,rz*.47),(.913,.153,.002),18,7)
        else:
            for j in range(12):
                t=j*math.tau/12
                rseed=.45+.173*math.sin(j*5.1)
                m.lump((dx,rseed*rt*math.cos(t),rseed*rz*math.sin(t)),
                       (.00022,.0012,.0022),tuple(c*.94 for c in (.809,.709,.345)),6,4)
    if p.kind=='courgette' and first:courgette.stem(m,x,rt,rz)
    mesh=m.emit(stage,obj)
    mesh.CreateDoubleSidedAttr(True)


def food(stage,obj,p):
    x,y,z=p.size
    if p.form in ('round','end'):
        if p.kind=='carrot' and p.form=='end' and p.size[0]>.0125:
            surfaces.carrot_end(stage,obj,p)
            solid.skin_hull(stage,obj,'Taper',(-x*.5+.00021,None) if p.shape[0]>0 else (None,x*.5-.00021))
        elif p.kind=='aubergine':
            cross_section(stage,obj,p)
            solid.skin_hull(stage,obj,'Aubergine',
                    (None if p.shape[0]<0 else -x*.5+.00022,x*.5-.00022))
        else:
            cross_section(stage,obj,p)
            if p.kind=='courgette' and p.form=='end' and p.shape[0]<0:
                solid.skin_hull(stage,obj,'Produce',(None,x*.5-.00023))
            else:solid.coin(stage,obj,p)
    elif p.form=='baton':
        if p.kind=='courgette':return courgette.baton(stage,obj,p)
        v.rect(stage,obj,'hull',(0,0,0),(x-.00044,y-.00027,z-.00022),None)
        m=v.Surface()
        m.lump((0.,0.,0.),(x/2,y/2,z/2),COLOUR[p.kind][1],22,12,exponent=.163)
        m.emit(stage,obj)
    elif p.form=='peel':
        if p.kind=='carrot' and p.size[2]<.003 and p.lot in ('carrot1','carrot2') and (abs(p.size[0]-.116)<.001 or abs(p.size[0]-.156)<.001):
            v.rect(stage,obj,'strip',(0,0,0),p.size,None)
            surfaces.carrot_peel(stage,obj,p)
            return
        if p.kind=='carrot' and abs(x-.122)<.0005:
            v.rect(stage,obj,'strip',(0,0,0),p.size,None)
            m=v.Surface()
            for j,s in enumerate(np.linspace(-1,1,63)):
                for i,t in enumerate(np.linspace(-1,1,9)):
                    dz=.0009+.0003*math.cos(s*22+t)+.0016*s**18-.00056*t*t
                    m.pts.append((s*x*.5+.00162*math.sin(s*11)*t,t*y*.48+.0005*math.sin(s*7),dz))
                    m.colours.append((.714+.065*math.cos(s*65+t*3),.108,.009))
                    if i and j:
                        q=j*9+i
                        m.faces.append((q-10,q-9,q,q-1))
            m.emit(stage,obj,'CarrotPeel').CreateDoubleSidedAttr(True)
            return
        v.rect(stage,obj,'strip',(0,0,0),p.size,(.694,.118,.004))
        m=v.Surface()
        for j in (-1,1):
            m.lump((j*.47*x,0,.001),(.005,.48*y,.0027),COLOUR[p.kind][0],9,7)
        m.emit(stage,obj)
    else:
        raise ValueError(p.form)


def scraps(t,a,items):
    if not items:return
    dest={}
    holds=[]
    for i,p in enumerate(items):
        if p.form=='peel':
            off=np.array([(-.121 if p.p[0]<0 else .121),.051,.007])
        elif p.form=='core':
            off=np.array([(-.056 if p.p[0]<0 else .056),.046,.009+p.size[2]/2])
        else:
            j=sorted(items,key=lambda s:s.p[0]).index(p)
            off=np.array([.073*(j-.5*(len(items)-1)),-.022,.008+p.size[2]/2])
        dest[p.name]=a.base+[0.,-.291,0]+off
        holds.append(Hold(p.name,p.g*.001,(p.size[0]*.238,p.size[1]*.22),4.))
    transfer(t,holds,dest,a.base[2]+.186,'scrap',durations=(.71,1.1,.75))


def coins(t,a,parts,destinations,phase):
    """Lift with original axis, fan out laterally, then roll onto a cut face."""
    for batch,jobs in enumerate(parts):
        if not jobs:continue
        holds=[Hold(p.name,p.g*.001,(p.size[0]*.236,p.size[1]*.195),3.8) for p in jobs]
        t.grip=g=Group(t.k,holds)
        z=a.base[2]+.192
        start={p.name:[*t.k.read(p.name)[0][:2],z] for p in jobs}
        target={p.name:destinations[p.name] for p in jobs}
        above={p.name:[*target[p.name][:2],z] for p in jobs}
        g.route(t,phase+'_lift',start,.58)
        g.route(t,phase+'_space',above,1.13)
        g.turn={p.name:FLAT for p in jobs}
        g.route(t,phase+'_turn',above,.63)
        g.route(t,phase+'_place',target,.72)
        t.tick(phase+'_place',3)
        t.grip=None
        t.tick(phase+'_release',5)


def place(t,a,*,leave_on_board=None):
    from .produce import ORDERS,section_load
    rounds_by_lot={}
    goals={}
    for p in a.parts:
        if p.form=='round':
            rounds_by_lot.setdefault(p.lot,[]).append(p)
    groups=[]
    for items in rounds_by_lot.values():
        for j,p in enumerate(items):
            cols=4
            row,col=divmod(j,cols)
            count=len(items)/cols
            spacing=.067 if p.kind=='aubergine' else .060
            off=[spacing*(col-1.5),spacing*(row-(count-1)/2),p.size[0]/2+.007]
            goals[p.name]=np.asarray(t.k.read(ORDERS[p.dest])[0])+off
        groups.extend([[p for p in items[j:j+4] if p.name!=leave_on_board] for j in range(0,len(items),4)])
    coins(t,a,groups,goals,'lay_rounds')
    ordered=sorted((p for p in a.parts if p.form=='baton'),key=lambda p:-p.shape[0])
    for row in sorted(set(p.shape[0] for p in ordered),reverse=True):
        items=[p for p in ordered if p.shape[0]==row]
        holds=[section_load(p) for p in items]
        dest={}
        for p in items:
            idx=ordered.index(p)
            spacing=.0165 if len(ordered)==16 else .027
            dest[p.name]=np.asarray(t.k.read(ORDERS[p.dest])[0])+[0.,(idx-(len(ordered)-1)/2)*spacing,p.size[2]/2+.006]
        transfer(t,holds,dest,a.base[2]+.184,'lay_batons',durations=(.54,1.13,.67))
