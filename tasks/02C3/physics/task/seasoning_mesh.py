"""Visible rotor, spice grains registered to material faces, tasting teaspoon."""
from functools import lru_cache
from .model import np, m, A, Z, SALS, POT

def tool(view,c):
    from .surface import move,lathe,combine,blob,scatter,inox,yaw,rot,STEEL,DARK,WARM,TEAL
    p=c.d.p
    if c.tool=='mill':
        # Stator and grooved nut turn relative to one another. An eccentric
        # metal peg and inset flutes make the motion readable from above.
        oak=(.247,.091,.026)
        view.put('mill_body',move(lathe([(.006,0),(.022,0),(.024,.003),(.024,.010),
            (.022,.014),(.021,.023),(.016,.053),(.017,.068),(.021,.078),
            (.021,.082),(.005,.082),(.005,0)]),p),oak,21,.34)
        view.put('mill_ring',move(lathe([(.021,.006),(.0242,.006),(.0242,.009),(.021,.009)]),p),STEEL,21,.26,.86)
        R=yaw(c.mill_a)
        rotor=[lathe([(0,.082),(.017,.082),(.022,.086),(.024,.092),(.024,.102),(.019,.11),
                      (.011,.113),(0,.114)])]
        for a in np.arange(9)*m.tau/9:
            rotor.append(move(blob(A(.023*m.cos(a),.023*m.sin(a),.096),(.002,.002,.008)),Z*0))
        view.put('mill_rotor',move(combine(*rotor),p,R),(.136,.043,.016),21,.32)
        view.put('mill_peg',move(combine(blob(A(.012,0,.112),(.003,.003,.002)),
                  inox(Z*.115,(.006,.002,.002)),lathe([(0,0),(.004,0),(.004,.085),(0,.085)])),p,R),STEEL,21,.24,.91)
        if c.falling:
            view.put('ground_pepper',scatter(np.array([q[1] for q in c.falling]),(.00069,.00061,.00051),191),DARK,21,.58)
        return True
    if c.tool=='teaspoon':
        bowl,f=lathe([(0,0),(.004,.0002),(.006,.001),(.0085,.0035),(.0086,.0042),
                  (.008,.0043),(.006,.0016),(.004,.0009),(0,.00065)],64)
        bowl[:,1]*=1.51
        view.put('taste_bowl',(p+bowl,f),STEEL,c.spoon_C,.18,.95)
        handle=combine(move(inox(A(0,0,0),(.00185,.034,.00083)),A(0,-.024,.035),rot(-1.21)),
                move(blob(Z*0,(.0036,.049,.00142),.43),A(0,-.061,.107),rot(-1.02)))
        view.put('taste_stem',move(handle,p),STEEL,c.spoon_C,.22,.94)
        if c.tasting and c.tasting['g']>.0001:
            r=(c.tasting['g']/.5)**(1/3)
            view.put('taste_mash',blob(p+Z*(.0008+r*.0029),(.0069*r,.0099*r,.003*r),
                     .72,noise=.061,seed=58),(.87,.72,.507),c.tasting['C'],.36)
        return True
    return False

def fish(view,c,i,k,vertices,T):
    from .surface import scatter, filet
    grains=[s[2:] for s in c.specks if s[:2]==[i,k]]
    if not grains:return
    # A material-space top vertex is the fixed anchor through tearing,
    # folding, pressing and turning. No pepper drive after impact.
    a=23*23
    idx=sites(i,k,tuple(map(tuple,grains)))
    xyz=vertices[a+idx]
    view.put('pepper_%d_%02d'%(i,k),scatter(xyz,(.00068,.00053,.00052),71+12*i+k),(.042,.020,.008),T,.63)

def dressing(view,c,p,pts,R,T,sign):
    from .surface import move,scatter,blob,HERB
    i=p.i
    # Only the portion of each deposited lot actually worked through the
    # starch is visible on both faces. Loose dressing stays on the upper face.
    for k,n,r,color in [('chives',82,(.0026,.00094,.00078),HERB),
                     ('mash_parsley',44,(.0022,.00157,.00061),(.092,.302,.026)),
                     ('lemon_zest',32,(.0016,.00052,.00038),(.96,.628,.038)),
                     ('black_pepper',39,(.00072,.00055,.00059),(.05,.028,.009))]:
        scale=.11 if k=='black_pepper' else c.total(k)
        ratio=c.bound[k][i]*4/scale
        count=min(len(pts),round(n*ratio*(1 if sign>0 else .53)))
        if count:
            herbs=pts[np.linspace(0,len(pts)-1,count,dtype=int)]+sign*Z*(.00065+.001*p.press)
            view.put(k+'_%d_%d'%(i,sign>0),move(scatter(herbs,r,34+i+n,.58),p.b.p,R),color,T,.39)
        if sign<0 or c.free[k][i]<.005*scale:continue
        loose=pts[np.linalg.norm(pts[:,:2]+p.b.p[:2]-POT[:2],axis=1)<.031]
        if not len(loose):continue
        count=min(len(loose),round(n*c.free[k][i]*4/scale))
        if count:view.put('loose_'+k+str(i),move(scatter(loose[:count]+Z*.0007,r,26+i+n),p.b.p,R),color,c.spice_C[i],.4)
    g=sum(c.free[k][i] for k in SALS)
    if sign>0 and g>.045:
        center=(1-2*(i%2))*.020,(1-2*(i//2))*.020
        z=p.bed.height(*(p.b.p[:2]-POT[:2]+center))-p.b.h
        r=(g/4.5)**(1/3)
        view.put('dollop'+str(i),blob(p.b.p+A(*center,z+.002*r),(.017*r,.018*r,.005*r),
                              .76,noise=.077,seed=21+i),(.854,.765,.604),c.spice_C[i],.25)

@lru_cache(256)
def sites(i,k,grains):
    from .surface import filet
    raw=filet(i)[k][0]
    a=23*23
    v=raw[a:2*a,:2]-raw.mean(axis=0)[:2]
    idx=np.argmin(((v[None]-np.array(grains)[:,None])**2).sum(axis=2),axis=1)
    return idx
