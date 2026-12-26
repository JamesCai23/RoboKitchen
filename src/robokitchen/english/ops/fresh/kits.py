"""07P spear-length kits and 08P individually halved tomatoes."""
import math
import numpy as np
from .stock import Part,Press
from . import room,visual as v,linear,solid
from .handling import Hold,Group,transfer


def asparagus(parts,tools):
    for k in range(2):
        x=(k-.5)*.231
        c=(x,-.103)
        lot='carrot'+str(k+1)
        length=linear.batons(parts,tools,'carrot',k,c,2,4,.122,.0095,114.,1-k,
                             home=(x,.327))
        linear.peel(parts,tools,k,lot,c,length,.014,.019)
        names=[]
        for i in range(4):
            j=k*4+i
            y=.061+(i-1.5)*.029
            root='Root'+str(j)
            tip='Spear'+str(j)
            source='stalk'+str(j)
            z=room.BOARD+.0005+.007
            parts.append(Part(tip,source,'asparagus',18.,(.122,.014,.014),(x,y,z),1-k,0.,'spear'))
            parts.append(Part(root,source,'asparagus',4.,(.028,.014,.014),(x-.075,y,z),-1,0.,'root'))
            names.extend((root,tip))
        tools.append(Press('Trimmer'+str(k),'stalk'+str(k*4),(x-.061,.061),(x,.224),
                           'trim',(.013,.118),tuple(names),.014))


def tomatoes(parts,tools):
    names=[]
    for i in range(12):
        x=(i%6-2.5)*.066
        y=.056+(i//6-.5)*.056
        lot='Tomato'+str(i)
        for side in (-1,1):
            n=f'Half{i}_{int(side>0)}'
            p=(x+side*.0071,y,room.BOARD+.0135)
            parts.append(Part(n,lot,'tomato',6.7,(.014,.026,.026),p,1 if x<0 else 0,
                              0.,'half',(side,)))
            names.append(n)
    tools.append(Press('CherryKnife','Tomato0',(0.,.056),(0.,.205),'cherry',
                       (.191,.057),tuple(names),.026))


def knife(stage,obj,u):
    if u.mode=='cherry':
        for i in range(6):
            v.rect(stage,obj,'blade'+str(i),((i-2.5)*.066,0,.013),(.0035,.095,.026),v.SILVER)
        v.rect(stage,obj,'rail',(0.,0.,.032),(.38,.016,.012),v.SILVER)
        for sign in (-1,1):
            v.rect(stage,obj,'grip'+str(sign+1),(sign*.18,0,.039),(.023,.064,.021),v.TEAL)
    else:
        v.rect(stage,obj,'blade',(0.,0.,.012),(.0038,.119,.024),v.SILVER)
        v.rect(stage,obj,'spine',(0.,0.,.026),(.012,.123,.006),v.SILVER)
        v.rect(stage,obj,'grip',(0.,0.,.041),(.025,.096,.026),v.INK)


def food(stage,obj,p):
    x,y,z=p.size
    m=v.Surface()
    if p.form=='half':
        side=p.shape[0]
        solid.tomato(stage,obj,p)
        for i in range(16):
            angle=i*math.pi/30
            for j in range(32):
                u=math.tau*j/32
                m.pts.append((side*(.014*math.sin(angle)-.007),.013*math.cos(angle)*math.cos(u),
                              .013*math.cos(angle)*math.sin(u)))
                m.colours.append((.502+.083*math.sin(u)**2,.015,.004))
                if i:
                    prev=(i-1)*32+j
                    nxt=(i-1)*32+(j+1)%32
                    m.faces.append((prev,nxt,nxt+32,prev+32))
        m.lump((-side*.007,0.,0.),(.00025,.013,.013),(.761,.056,.008),16,12)
        for i in (-1,1):
            m.lump((-side*.0071,i*.0052,0),(.0005,.0042,.009),(.39,.132,.017),12,8)
            for j in range(4):
                m.lump((-side*.0076,i*.0052,.0035*(j-1.5)),(.0004,.0017,.00091),(.855,.702,.143),8,5)
    else:

        shade=(.118,.244,.053) if p.form=='spear' else (.433,.518,.209)
        m.lump((0.,0.,0.),(x*.5,.007,.007),shade,18,12,exponent=.42,jitter=.037)
        if p.form=='spear':
            for i in range(13):
                ang=i*2.32
                m.lump((x*.37+i*.0011,.0047*math.cos(ang),.0047*math.sin(ang)),(.0055,.0027,.003),
                       (.103+.006*i,.201,.094),8,5,yaw=ang*.04)
        else:
            m.lump((-.014,0.,0.),(.0007,.0064,.0064),(.675,.649,.332))
    m.emit(stage,obj).CreateDoubleSidedAttr(True)
    if p.form=='spear':solid.skin_hull(stage,obj,'Produce',(-x*.5+.0002,None))
    if p.form=='root':solid.skin_hull(stage,obj,'Produce',(None,x*.5-.0002))


def deliver_07(a,t,*,leave_on_board=None):
    from .produce import section_load,ORDERS
    for form in ('spear','baton'):
        parts=[p for p in a.parts if p.form==form and p.name!=leave_on_board]
        queue=[parts] if form=='spear' else [[p for p in parts if p.shape[0]==i] for i in (1,0)]
        for u,group in enumerate(queue):
            goals={}
            for p in group:
                tray=t.k.read(ORDERS[p.dest])[0]
                j=[q for q in group if q.dest==p.dest].index(p)
                y=.051+.023*j if form=='spear' else -.122+.018*(u*4+j)
                goals[p.name]=tray+[0.,y,p.size[2]/2+.007]
            transfer(t,[section_load(p) for p in group],goals,a.base[2]+.179,'match_'+form,durations=(.52,1.01,.64))


def deliver_08(a,t):
    from .produce import section_load,ORDERS
    items=[p for p in a.parts if p.form=='half']
    for row in range(2):
        group=items[row*12:row*12+12]
        goals={}
        for p in group:
            tray=t.k.read(ORDERS[p.dest])[0]
            j=[q for q in group if q.dest==p.dest].index(p)
            goals[p.name]=tray+[(j-2.5)*.038,.048+.054*row,.0135]
        # Raise the paired halves first. Only roll them cut-side up once
        # the independent corners have separated in space over the boxes.
        t.grip=g=Group(t.k,[section_load(p) for p in group])
        z=a.base[2]+.184
        above={n:[*q[:2],z] for n,q in goals.items()}
        g.route(t,'lift_tomatoes',{n:[*t.k.read(n)[0][:2],z] for n in goals},.58)
        g.route(t,'fan_tomatoes',above,1.09)
        g.turn={p.name:linear.FLAT if p.shape[0]<0 else linear.FLAT.T for p in group}
        g.route(t,'turn_tomatoes',above,.57)
        g.route(t,'box_tomatoes',goals,.72)
        t.tick('seat_tomatoes',4)
        t.grip=None
        t.tick('release_tomatoes',6)
    deliver_cucumber(a,t)


def deliver_cucumber(a,t):
    from .produce import ORDERS
    waves=[]
    dest={}
    for j in range(2):
        group=[p for p in a.parts if p.form=='round' and p.shape[0]//4==j]
        waves.append(group)
        for p in group:
            tray=t.k.read(ORDERS[p.dest])[0]
            if a.key=='08P':
                off=[.05*(p.shape[0]%4-1.5),-.105+.053*j]
            else:
                off=[-.112+.058*j,.053*(p.shape[0]%4-1.5)]
            dest[p.name]=tray+[*off,.0065+p.size[0]/2]
    linear.coins(t,a,waves,dest,'box_rounds')


def scrap_roots(a,t):
    from .produce import section_load
    group=[p for p in a.parts if p.form=='root']
    targets={p.name:a.base+[(1 if p.p[0]>0 else -1)*.209,-.052+.031*(i%4)-.291,.014] for i,p in enumerate(group)}
    transfer(t,[section_load(p) for p in group],targets,a.base[2]+.184,'collect_roots',durations=(.52,1.27,.62))


def set_guide(a,t):
    """One measured, trimmed spear beside each intact carrot before pressing."""
    from .produce import section_load
    stems=[p for p in a.parts if p.name in ('Spear0','Spear4')]
    goals={p.name:a.base+[p.p[0],-.046,room.BOARD+.008] for p in stems}
    transfer(t,[section_load(p) for p in stems],goals,a.base[2]+.083,
             'length_guide',durations=(.42,.58,.44),settle=.38)
    t.mark('trimmed_guides')


def aligned(row):
    """Both ends of each spear must line up with the active carrot length."""
    from .handling import impulse
    x=row['xyz_m']
    for i,name in enumerate(('Spear0','Spear4')):
        if impulse(row,name,'Board')<1.e-6:return False
        center=np.mean([x[f'Baton{i}_0{j}'] for j in range(4)],axis=0)
        off=np.subtract(x[name],center)
        if abs(off[0])>.009 or not .038<off[1]<.072:return False
        if row['rot'][name][0][0]<.984:return False
    return True


def guide_audit(rows):
    start=next((i for i,r in enumerate(rows) if
        all('Trimmer'+str(j) in r['metrics']['released'] for j in range(2))),None)
    end=next((i for i,r in enumerate(rows) if
        any(r['metrics']['cutting']['Knife'+str(j)]['fracture_m']>0 for j in range(2))),None)
    if start is None or end is None or start>=end:return False
    return sum(aligned(r) for r in rows[start:end])>=5
