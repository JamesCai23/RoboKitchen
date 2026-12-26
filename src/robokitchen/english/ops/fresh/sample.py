"""04P. Distinct chilled lots, sealed leftovers and measured mat cleaning."""
import math
import numpy as np
from . import room,visual as v,chill
from .stock import Part,Press
from .handling import Hold,Group,transfer,impulse,loads

SOURCES=('ChickenPackA','ChickenPackB')
COVERS=('SourceCapA','SourceCapB')
DIMS=(.166,.117)
LIP=.044
BASE_KG=.109
LID_KG=.047
SHELF=tuple(np.array([1.921,y,1.366]) for y in (-2.59,-2.867))
CENTRES=(.124,-.124)
WIPE='MatCloth'
NAMES=SOURCES+COVERS+(WIPE,)
DEPTH=.026


def catalog(parts,tools):
    for i,x in enumerate(CENTRES):
        name='pack_'+'ab'[i]
        p=(x,-.027)
        labels=[]
        for j,m in enumerate((80.,115.+10*i)):
            n=('Sample' if not j else 'Remainder')+str(i)
            labels.append(n)
            parts.append(Part(n,name,'chicken',m,(.0595 if not j else .084,.079,DEPTH),
                              (x+(-.042 if not j else .0305),p[1],room.BOARD+.004+DEPTH*.5),
                              i if not j else -1,form='fillet'))
        tools.append(Press('PortionKnife'+str(i),name,(p[0]-.012,p[1]),(x,.242),
                          'chicken',(.018,),tuple(labels),DEPTH+.004))


def start(p):
    i=int(p.name[-1])
    return SHELF[i]+[p.p[0]-CENTRES[i],0.,.005+DEPTH*.5]


def cutter(stage,obj,i):
    from .peninsula import brick
    # Two physical knives are deliberate here. Each closed source lot
    # has a separate indexed handle, with no shared cutting surface.
    v.rect(stage,obj,'edge',(0,0,.019),(.004,.098,.038),v.SILVER)
    brick(stage,obj,'Spine',(0,0,.041),(.012,.099,.007),.005,v.SILVER,'alloy')
    brick(stage,obj,'Grip',(0,0,.054),(.023,.107,.021),.011,v.TICKETS[i],'rubber')
    v.number(stage,obj,'BatchMark',(0.,0.,.065),i+1,.010,v.IVORY)
    for side in (-1,1):
        v.rect(stage,obj,'pin'+str(side+1),(0.,.039*side,.065),(.004,.0008),v.SILVER,False)


def fillet(stage,obj,p):
    v.rect(stage,obj,'mass',(0.,0.,0.),p.size,None)
    x,y,z=p.size
    m=v.Surface()
    # One continuous irregular loin before portioning. The join is broad,
    # while the free end tapers. Fibres follow the long muscle direction.
    side=1. if p.dest>=0 else -1.
    seed=int(p.name[-1])*4+int(side>0)
    rng=np.random.default_rng(970+seed)
    n=42
    for i in range(23):
        u=i/22
        f=1-u if p.dest>=0 else u
        scale=.995-.24*f**3-.27*f**11
        for j in range(n):
            a=math.tau*j/n
            sy=math.copysign(abs(math.cos(a))**.63,math.cos(a))
            sz=math.copysign(abs(math.sin(a))**.66,math.sin(a))
            yy=sy*scale*(.482+.008*math.sin(6*a+u*9+seed))*y+.0019*f
            zz=sz*scale*z*.498+.0027*(scale-.97)
            saturation=.952+.057*math.sin(14.*a+f*5)+.028*math.cos(j*24+u*24)+.051*rng.random()
            m.pts.append(((u-.5)*x,yy,zz))
            m.colours.append((.757*saturation,.399*saturation,.317*saturation))
            if i:
                h=i*n+j
                q=i*n+(j+1)%n
                m.faces.append((h-n,q-n,q,h))
    m.faces.extend([tuple(reversed(range(n))),tuple(range(22*n,23*n))])
    for i in range(14):
        u=rng.uniform(-.25,.27)
        yy=rng.uniform(-.024,.024)
        z0=z*(.473-.095*abs(yy/.024)**2)-.00043
        m.lump((u*x,yy,z0),(.0152,.00062,.00064),
               (.774,.415,.341) if i%5 else (.888,.647,.502),11,5,yaw=.123+.117*math.sin(i))
    m.emit(stage,obj)


def build(a,stage):
    from ..finishes import bevel
    from .surfaces import receiver
    from pxr import UsdGeom as G
    a.residue=[]
    board=stage.GetPrimAtPath('/World/Board')
    rng=np.random.default_rng(215)
    for j,x in enumerate(np.linspace(-.18,.18,15)):
        wet=v.Surface()
        for h in range(12):
            wet.lump((x+rng.uniform(-.011,.011),rng.uniform(-.046,.032),.01625),
                     (rng.uniform(.002,.011),rng.uniform(.002,.008),.00019),(.492,.161,.091),8,4)
        a.residue.append(wet.emit(stage,board,'Fluid'+str(j)))
        a.residue[-1].MakeInvisible()
    for i,n in enumerate(SOURCES):
        base=v.body(stage,n,SHELF[i]+[0,0,.0004],BASE_KG)
        v.box(stage,base,DIMS,LIP,tuple(.47+c*.51 for c in v.TICKETS[i]))
        receiver(stage,base,DIMS,LIP,tuple(.47+c*.51 for c in v.TICKETS[i]),'rubber')
        lid=v.body(stage,COVERS[i],SHELF[i]+[0.,0.,LIP+.00065],LID_KG)
        v.lid(stage,lid,DIMS,v.TICKETS[i])
        from pxr import UsdPhysics as P
        for q in lid.GetChildren():
            if q.GetName().startswith('release'):
                P.CollisionAPI.Apply(q).CreateCollisionEnabledAttr(True)
        G.Imageable(lid.GetChild('shell')).MakeInvisible()
        bevel(stage,lid,'DatedCap',(0.,0.,.003),(DIMS[0]+.013,DIMS[1]+.013,.006),.012,.001,v.TICKETS[i],'rubber')
        bevel(stage,lid,'Label',(0.,0.,.0062),(.119,.067,.0004),.009,.00011,v.IVORY,'rubber')
        sample=stage.GetPrimAtPath('/World/Cover'+str(i))
        bevel(stage,sample,'LotLabel',(0.,.029,.00622),(.119,.051,.00044),.007,.00018,v.IVORY,'rubber')
        # Dated day/month and lot digit on the same cap.
        for j,digit in enumerate([2,4+i,1,2,i+1]):
            v.number(stage,lid,'stamp'+str(j),((2-j)*.02,0.,.0066),digit,.011,v.INK)
            v.number(stage,sample,'stamp'+str(j),((2-j)*.02,.029,.00665),digit,.011,v.INK)
        v.number(stage,base,'batch',(0.,0.,.0043),i+1,.016,v.INK)
    cloth=v.body(stage,WIPE,a.base+[0.,.257,.009],.165)
    v.rect(stage,cloth,'fibre',(0,0,0),(.075,.172,.016),(.173,.302,.284))
    for i in range(9):
        v.rect(stage,cloth,'weave'+str(i),(.008*(i-4),0,.0082),(.0013,.168,.0004),v.IVORY,False)


def stock_move(a,t,returning):
    if returning:chill.door(a,t,True)
    groups=[]
    for i,n in enumerate(SOURCES):
        kg=.115+.01*i+LID_KG+(.0 if returning else .080)
        groups.append(Hold(n,BASE_KG,(.043,.032,.022),10.5,kg))
    t.grip=g=Group(t.k,groups)
    above={n:q+[0,0,.064] for n,q in zip(SOURCES,SHELF)}
    outside={n:q-[1.059,0,0] for n,q in above.items()}
    # Splay in X while the two packs are still safely separated in Y. A single
    # diagonal transition would intersect the opposite raised lip near mid-route.
    splay={n:[.652+.258*(.5-i),p[1],1.426] for i,(n,p) in enumerate(zip(SOURCES,SHELF))}
    path={n:[.393+.24*(.5-i),-2.06,1.418] for i,n in enumerate(SOURCES)}
    at_mat={n:a.base+[x,-.027,room.BOARD+.0016] for n,x in zip(SOURCES,CENTRES)}
    high={n:[*p[:2],1.396] for n,p in at_mat.items()}
    if returning:
        a.cam='travel'
        a.follow=SOURCES[0]
        g.route(t,'lift_remainders',high,1.61)
        g.route(t,'carry_back',path,1.98)
        g.route(t,'split_lane',splay,1.82)
        g.route(t,'approach_shelf',outside,1.16)
        a.cam='fridge'
        g.route(t,'replace',above,2.04)
        g.route(t,'reseat_pack',{n:p+[0.,0.,.0016] for n,p in zip(SOURCES,SHELF)},.71)
    else:
        g.route(t,'retrieve',above,.71)
        g.route(t,'withdraw',outside,2.1)
        a.cam='travel'
        a.follow=SOURCES[0]
        g.route(t,'span_lane',splay,1.16)
        g.route(t,'carry',path,1.87)
        g.route(t,'approach_mat',high,1.97)
        a.cam='wide'
        g.route(t,'on_mat',at_mat,1.62)
    t.tick('steady',4)
    t.grip=None
    t.tick('free_package',11)
    chill.door(a,t,False)
    a.cam='wide'


def cap(a,t,close):
    if close:
        dest={n:t.k.read(p)[0]+[0.,0.,LIP+.002] for n,p in zip(COVERS,SOURCES)}
    else:
        dest={n:a.base+[x,-.291,.015] for n,x in zip(COVERS,CENTRES)}
    transfer(t,[Hold(n,LID_KG,(.040,.027),4.) for n in COVERS],dest,
             a.base[2]+.181,'reseal' if close else 'unseal',durations=(.77,.97,.83),settle=.52)


def serve(a,t):
    from .produce import ORDERS,section_load
    items=[p for p in a.parts if p.dest>=0]
    goals={p.name:t.k.read(ORDERS[p.dest])[0]+[0.,0.,.021] for p in items}
    transfer(t,[section_load(p) for p in items],goals,a.base[2]+.162,
             'retain',durations=(.62,1.22,.76),settle=.69)
    t.mark('net80')
    cap(a,t,True)


def clean(a,t):
    a.cam='knife'
    t.grip=g=Group(t.k,[Hold(WIPE,.165,(.019,.046),6.)])
    for phase,x,y,h,dt in [
        ('lift_cloth',0,.257,.156,.6),('aim_cloth',-.186,-.026,.128,.81),
        ('press_cloth',-.186,-.026,.008,.61),('wipe_mat',.186,-.026,.008,1.77),
        ('remove_cloth',.186,-.026,.128,.57),('return_cloth',0,.257,.153,.89),
        ('stow_cloth',0,.257,.010,.6)]:
        g.route(t,phase,{WIPE:a.base+[x,y,h]},dt)
    t.grip=None
    t.tick('inspect_clean_mat',8)
    a.cam='wide'


def support(row,u):
    i=int(u.name[-1])
    base=SOURCES[i]
    return min(impulse(row,'Board',base),sum(impulse(row,n,base) for n in u.targets))/.05


def update(a,row):
    from .produce import ORDERS,LIDS
    xyz=row['xyz_m']
    m=row['metrics']
    contact=impulse(row,WIPE,'Board')/.05
    force=sum(impulse(row,'Board',n) for n in SOURCES)/.05
    if not hasattr(a,'soil'):a.soil=np.zeros(15)
    if force>.5:
        a.soil[:]=.011
    if contact>.05:
        d=np.subtract(xyz[WIPE],a.base)
        if abs(d[1]+.027)<.04:
            mask=abs(np.linspace(-.18,.18,len(a.soil))-d[0])<.036
            a.soil[mask]*=math.exp(-min(1.,contact*.48))
    out=dict(mat_load_N=force,wipe_N=contact,soil_g=float(a.soil.sum()),pack_count=len(SOURCES))
    cross=0.
    for i,letter in enumerate('ab'):
        n=SOURCES[i]
        dish=ORDERS[i]
        cap=COVERS[i]
        h=LIDS[i]
        off=np.array(row['rot'][dish]).T@(np.subtract(xyz[h],xyz[dish]))
        r=np.array(row['rot'][n]).T@np.subtract(xyz[cap],xyz[n])
        out.update({
            'pack_'+letter+'_g':row['mass_g']['Sample'+str(i)]+row['mass_g']['Remainder'+str(i)],
            'sample_seam_'+letter+'_mm':1000*max(abs(off[2]-room.SAMPLE_RIM),max(abs(off[:2]))-.0035),
            'pack_seam_'+letter+'_mm':1000*max(abs(r[2]-LIP),max(abs(r[:2]))-.0035),
            'label_error_'+letter+'_mm':1000*np.linalg.norm(off[:2]),
            'shelf_offset_'+letter+'_mm':1000*math.dist(xyz[n],SHELF[i]),
            'remainder_'+letter+'_g':row['mass_g']['Remainder'+str(i)] if impulse(row,n,'Remainder'+str(i))>0 else 0.,
        })
        cross+=sum(row['mass_g'][p.name] for p in a.parts if p.lot!='pack_'+letter and
                   any(impulse(row,p.name,body)>0 for body in (dish,n)))
    return dict(out,cross_lot_g=cross)


def audit(rows,parts,base):
    from types import SimpleNamespace
    a=SimpleNamespace(parts=parts,base=base)
    replay=all(all(abs(float(r['metrics'][k])-float(v))<1.e-6 for k,v in update(a,r).items()) for r in rows)
    final=rows[-16:]
    m=[r['metrics'] for r in rows]
    return dict(package_replay=replay,blade_isolation=all(
                    impulse(r,'PortionKnife'+str(i),n)==0 for r in rows for i in (0,1)
                    for n in ('Sample'+str(1-i),'Remainder'+str(1-i),SOURCES[1-i])),
                pack_support=all(
                    impulse(r,n,COVERS[i])>0 and any(impulse(r,n,k)>0 for k in ('ColdWall','Panel_1155'))
                    for i,n in enumerate(SOURCES) for r in final),
                remainders=all(r['metrics']['remainder_'+i+'_g']>=25 for i in 'ab' for r in final),
                clean_mat=max(q['soil_g'] for q in m)>.1 and m[-1]['soil_g']<=.02 and max(q['wipe_N'] for q in m)>.05,
                cold_door=max(q['door_deg'] for q in m)>70 and max(q['door_deg'] for q in m[-16:])<=2.,
                stock_shelved=all(r['metrics']['shelf_offset_'+i+'_mm']<15. for i in 'ab' for r in final),
                separate_lots=all(q['cross_lot_g']==0 for q in m),
                pack_closed=all(r['metrics']['pack_seam_'+i+'_mm']<1. for i in 'ab' for r in final))


def inspect(a,t):
    chill.door(a,t,True)
    a.cam='lots'
    t.tick('identify_sources',7)
    t.mark('dates')
    a.cam='wide'


def publish(a):
    if not hasattr(a,'soil'):return
    for mesh,qty in zip(a.residue,a.soil):
        if qty>.001:mesh.MakeVisible()
        else:mesh.MakeInvisible()
