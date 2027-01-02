"""Deformed material-coordinate surfaces. Geometry, part labels and temperature
travel together, including in-flight and deposited material."""
from .batch import *
from functools import lru_cache
TAU=2*pi
CREAM=np.array([.89,.73,.42])
RAW=np.array([.78,.541,.271])
BROWN=np.array([.44,.157,.032])
IRON=np.array([.11,.131,.152])
STEEL=np.array([.49,.53,.56])
WOOD=np.array([.46,.211,.083])
WHITE=np.array([.92,.898,.835])
JAM=np.array([.116,.026,.007])
GOLD=np.array([.96,.39,.046])
TEAL=np.array([.072,.31,.284])
@lru_cache(None)
def faces(m,n,loop=True):
    i=np.arange((m-1)*n).reshape(m-1,n)
    j=np.roll(i,-1,axis=1)
    if not loop:i=i[:,:-1];j=j[:,:-1]
    return np.concatenate((np.stack((i,j,i+n),-1),np.stack((i+n,j,j+n),-1))).reshape(-1,3).astype(np.int32)
def xyz(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z),-1)
def ramp(c,u):
    return np.asarray(c)*np.asarray(u)[...,None]
def noise(x,y,i):
    return (.32*np.sin(7*x+3*y+i)+.25*np.sin(3*x-8*y+7*i)+.18*np.sin(19*x+14*y-i)
           +.12*np.sin(53*x-45*y+7*i)+.13*np.cos(33*y+i+x*46))
def orient(v,a):
    if abs(a)<1e-8:return v
    c,s=cos(a),sin(a)
    return v@np.array([[c,0,-s],[0,1,0],[s,0,c]])
class Scene:
    def __init__(self):self.parts={};self.fields={};self.left=None;self.masks={}
    def add(self,key,v,f,c,T=21,finish='dry',field=None):
        if field is not None:
            self.fields.setdefault(key+'_'+finish,[]).append(field)
        v=np.asarray(v)
        if self.left is not None:
            self.masks.setdefault(key+'_'+finish,[]).append(np.broadcast_to(self.left,(v.size//3,)))
        c=np.broadcast_to(c,v.shape).reshape(-1,3)
        T=np.broadcast_to(T,v.shape[:-1]).reshape(-1)
        self.parts.setdefault((key,finish),[]).append((v.reshape(-1,3),f.reshape(-1,3),c,T))
    def out(self):
        out={}
        for (key,finish),items in self.parts.items():
            vs,fs,cs,ts=zip(*items)
            offsets=np.cumsum([0]+[len(v) for v in vs])
            out[key+'_'+finish]=(np.concatenate(vs).astype('f'),np.concatenate([f+int(j) for f,j in zip(fs,offsets)]).astype('i'),
                                np.clip(np.concatenate(cs),.001,1.).astype('f'),np.concatenate(ts).astype('f'),finish)
        return out
    def lathe(self,k,o,profile,c,T=21,mat='dry',n=48,axis=0,angle=0,ys=1.,bump=0,seed=0):
        r,h=np.asarray(profile).T[:,:,None]
        a=np.arange(n)[None,:]*TAU/n
        w=noise(np.cos(a)*r*68,np.sin(a)*r*68,seed)
        rr=r*(1+bump*w)
        v=xyz(rr*np.cos(a),ys*rr*np.sin(a),h+bump*.002*w)
        if axis:v=np.roll(v,axis,axis=-1)
        if mat=='wood':c=ramp(c,1+.072*np.sin(24*a+81*h+2*np.sin(5*a))+.04*np.cos(37*a+73*h))
        elif bump:c=ramp(c,1+w*.23)
        self.add(k,o+orient(v,angle),faces(len(r),n),c,T,mat)
    def rod(self,k,a,b,r,c,mat='metal',T=21,n=12):
        d=b-a
        u=d/norm(d)
        e=np.cross(u,V(0,1,0) if abs(u[1])<.9 else up(1))
        e=e/norm(e)
        f=np.cross(u,e)
        t=np.arange(n)*TAU/n
        p=(np.cos(t)[:,None]*e+np.sin(t)[:,None]*f)*r
        v=a+np.array([0,0,.05,.95,1,1])[:,None,None]*d+np.array([0,.88,1,1,.88,0])[:,None,None]*p
        self.add(k,v,faces(6,n),c,T,mat)
    def tile(self,k,o,ext,c,mat='dry',T=21):
        # Rounded shoulders and eased corners of a butcher block or handle.
        x,y,z=np.asarray(ext)*.5
        r=min(x*.14,y*.14,z*.45,.009)
        a=np.arange(48)*TAU/48
        xx=(x-r)*np.sign(np.cos(a+.000001))+r*np.cos(a)
        yy=(y-r)*np.sign(np.sin(a+.000001))+r*np.sin(a)
        edge=np.array([0,.996,1,1,.996,0])[:,None]
        v=xyz(xx*edge,yy*edge,np.array([-z,-z,-z+r,z-r,z,z])[:,None])
        self.add(k,v+o,faces(6,48),c,T,mat)
    def cloud(self,k,centres,rad,c,T,seed,mat='dry',power=1.,n=8):
        m=len(centres)
        if not m:return
        rng=np.random.default_rng(173+seed)
        a=np.arange(n)[None,None,:]*TAU/n
        t=np.linspace(-pi/2,pi/2,6)[None,:,None]
        v=xyz(np.cos(t)*np.cos(a),np.cos(t)*np.sin(a),np.sin(t))
        v=np.sign(v)*abs(v)**power
        v=v*(1+rng.normal(0,.081,(m,6,n,1)))
        phi=rng.random((m,1,1))*TAU
        x,y,z=v.transpose(3,0,1,2)
        v=xyz(x*np.cos(phi)-y*np.sin(phi),x*np.sin(phi)+y*np.cos(phi),z)
        v=np.asarray(centres)[:,None,None,:]+v*np.broadcast_to(rad,(m,3))[:,None,None,:]
        f=faces(6,n)+np.arange(m)[:,None,None]*6*n
        C=np.broadcast_to(c,(m,3))[:,None,None,:]*rng.uniform(.74,1.09,(m,6,n,1))
        self.add(k,v,f,C,np.broadcast_to(T,(m,))[:,None,None],mat)
def bench(s,b):
    s.tile('Marble',V(.231,-1.55,Z-.014),(2.13,.94,.028),[.478,.444,.393],'stone')
    for x in (-.565,1.11):
        for y in (-1.15,-1.955):
            s.lathe('foot',V(x,y,.932),[(0,0),(.034,0),(.032,.075),(0,.075)],TEAL)
    for i in range(12):
        p=b.tin.p+grid(i,.105)
        a=np.arange(96)[None,:]*TAU/96
        r=np.array([0,.0247,.026,.027,.034,.036,.037,.039])[:,None]
        z=np.array([.002,.002,.0027,.004,.020,.022,.022,.022])[:,None]
        r=r*(1+np.cos(a*21)*.013)
        r=np.concatenate([r,.0525/np.maximum(abs(np.cos(a)),abs(np.sin(a)))])
        z=np.concatenate((z,[[.022]]))
        s.add('Tin',p+xyz(r*np.cos(a),r*np.sin(a),z),faces(len(z),96)[:,::-1],IRON,b.heat.metal,'metal')
        s.lathe('Tin',p,[(0.,0),(.026,0),(.028,.002),(.036,.020),(.038,.021),(.038,.022)],IRON*.82,b.heat.metal,'metal')
    for y in (-.1575,.1575):
        s.rod('Tin',b.tin.p+V(-.211,y,.022),b.tin.p+V(.211,y,.022),.002,STEEL,'metal',b.heat.metal)
    for x in (-.21,.21):s.rod('Tin',b.tin.p+V(x,-.1575,.022),b.tin.p+V(x,.1575,.022),.002,STEEL,'metal',b.heat.metal)
    for x in np.linspace(-.27,.27,46):
        s.rod('Grid',RACK+V(x,-.18,-.0011),RACK+V(x,.18,-.0011),.0011,STEEL)
    for y in (-.177,0,.177):
        s.rod('Grid',RACK+V(-.27,y,-.0045),RACK+V(.27,y,-.0045),.0023,STEEL)
        for x in (-.259,.259):s.rod('Grid',RACK+V(x,y,-.029),RACK+V(x,y,-.0065),.004,IRON)
def fruit(s,k,o,r,h,T,mix=1,seed=0,count=60,kind='fruit',angle=0,crack=0):
    rng=np.random.default_rng(SEED+seed)
    a=rng.random(count)*TAU
    q=rng.random(count)**.5
    points=xyz(.86*q*np.cos(a)*r,.86*q*np.sin(a)*r,h+rng.uniform(-.002,.001,count))
    sort=rng.random(count)
    fruitkind=np.select([sort<.53,sort<.7,sort<.85,sort<.98],[0,1,2,3],4)
    if kind!='fruit':fruitkind[:]=dict(apple=2,lemon=4,satsuma=3)[kind]
    elif mix<1:fruitkind=np.where(sort>.71+.29*mix,0,fruitkind)
    dye=np.array([[.067,.012,.005],[.185,.052,.009],[.91,.69,.341],[.86,.245,.022],[.93,.65,.051]])[fruitkind]
    radii=rng.uniform(.002,.004,(count,3))
    radii[fruitkind==4]*=[1.3,.3,.36]
    if crack:
        points[:,0]-=crack*(points[:,0]<0)
    for j in range(5):
        mask=fruitkind==j
        if not mask.any():continue
        xyz0=o+orient(points[mask],angle)
        rad=radii[mask]
        s.cloud(k+('raisin','peel','apple','citrus','zest')[j],xyz0,rad,dye[mask],T,seed+j,'wet',.44 if j==2 else .92,9)
        if j in (2,3):
            s.cloud(k+'peel',xyz0+rad*[0,.83,.1],rad*[.81,.23,.8],GOLD if j==3 else [.59,.233,.04],T,seed+j+97,'wet',.49,7)
def vessels(s,b,airborne=True):
    for k in b.cups:
        t=b.tools[k]
        r,h=size(k)
        a=t.a
        p=t.p
        s.lathe(k,p,[(0.,0),(.62*r,0),(.76*r,.002),(.94*r,.01),(r,h-.003),(r+.0006,h),(r-.002,h+.0008),(r-.004,h-.002),
                    (r-.005,.012),(r-.009,.005),(0,.005)],TEAL if k in ('mix','fruit') else [.77,.802,.703],21,'china',64,angle=a)
        g=b.bowlmass(k)
        if g<.0001:continue
        height=min(h-.002,poolheight(k,g))
        rad=r-.006
        c={'mix':WHITE*(1-b.crumb)+CREAM*b.crumb*(1-b.hydrate)+RAW*b.hydrate,
            'fruit':JAM,'apple':CREAM,'satsuma':GOLD,'lemon':GOLD,'egg':GOLD,'glazing_egg':GOLD,'caster_sugar':WHITE}[k]
        T=21 if k!='mix' else b.heat.chill[0]
        s.lathe('contents_'+k,p,[(0,.005),(rad,.005),(rad,height+.0005),(.96*rad,height),(.76*rad,height),(.48*rad,height+.001),(0,height)],c,T,
            'wet' if k not in ('mix','caster_sugar') else 'dry',56,angle=a,bump=.013)
        if k in ('fruit','apple','satsuma','lemon'):
            fruit(s,'bowl_'+k,p,rad,height,T,b.blend,17+len(k),230 if k=='fruit' else 105,k,a)
        if k=='mix':
            rng=np.random.default_rng(SEED)
            m=235
            alpha=rng.uniform(0,TAU,m)+b.crumb*1.75
            rr=rng.uniform(0,1,m)**.5*.88*rad
            rad0=rng.uniform(.003,.01,(m,3))
            pos=xyz(rr*np.cos(alpha),rr*np.sin(alpha),height+rad0[:,2]*(1-b.crumb)*.76)
            s.cloud('butter',p+orient(pos,a),rad0*(1-.72*b.crumb),[.955,.693,.247] if b.crumb<.5 else c,T,5,'dry',.67)
    if airborne:flights(s,b)

@lru_cache(128)
def grain_shape(j):
    # Same irregular grain, draw order and seed as the individual cloud.
    scene=Scene()
    scene.cloud('grain',np.zeros((1,3)),[1,1,1],WHITE,21,31+j)
    v,f,c,_=scene.parts['grain','dry'][0]
    return v,c

def flights(s,b):
    if b.flights and all(x['kind']=='icing_sugar' for x in b.flights):
        unit,color=map(np.stack,zip(*(grain_shape(j) for j in range(len(b.flights)))))
        radius=np.array([(x['m']*1e-6*3/(4*pi))**(1/3) for x in b.flights])
        centers=np.array([x['x'] for x in b.flights])
        v=centers[:,None,:]+unit*(radius[:,None,None]*[1.,1.,1.1])
        f=faces(6,8)+48*np.arange(len(v))[:,None,None]
        s.add('drop_icing_sugar',v,f,color)
        return
    for j,f in enumerate(b.flights):
        m=f['m']
        k=f['kind']
        c={'filling':JAM,'apple':CREAM,'lemon':GOLD,'satsuma':GOLD,'mix':RAW,'egg':GOLD}.get(k,WHITE)
        r=(m*1e-6*3/(4*pi))**(1/3)
        s.cloud('drop_'+k,np.array([f['x']]),[r,r,r*1.1],c,21,31+j,'wet' if k in ('filling','egg') else 'dry')


def sheet(s,b):
    if b.stock['board_flour']>.01:
        rng=np.random.default_rng(SEED)
        s.cloud('flour_dust',BOARD+rng.uniform([-.195,-.13,.0002],[.195,.13,.00025],(600,3)),[.0011,.0011,.00021],WHITE,21,12)
    if b.dough<=0:return
    T=b.heat.chill[0]
    if not b.sheet or b.scrap>0 and not b.reroll or b.reroll and b.thick>B:
        h=b.thick or .032
        r=sqrt(b.dough*1e-6/(pi*1.15*h))
        if b.turn and not b.sheet:
            b.turn.draw(s,b,BOARD,T)
        else:
            s.lathe('Dough',BOARD,[(0,0),(.95*r,0),(1.03*r,h*.22),(r,h*.85),(.9*r,h),(.66*r,1.02*h),(.3*r,h),(0,h)],
            RAW,T,'dry',120,ys=.94,bump=.066,seed=b.folds)
        if b.film>.002:
            s.lathe('Cling',BOARD,[(r*1.095,.0006),(r*1.094,h),(r*.89,h+.0013),(0,h+.0014)],
                   WHITE,T,'film',100,bump=.026)
        return
    # Web has a through boundary wherever a punch has fully traversed the parent sheet.
    a=np.arange(96)[None,:]*TAU/96
    dx,dy=np.cos(a),np.sin(a)
    extra=(sqrt(b.sheetarea/12)-b.pitch)
    for p in b.pies:
        i=p.i
        center=BOARD+grid(i,b.pitch)
        cut=p.lid if b.reroll else p.shell
        limx=b.pitch*.5+np.where(((i%4==0)&(dx<0))|((i%4==3)&(dx>0)),2*extra,0)
        limy=b.pitch*.5+np.where(((i//4==0)&(dy<0))|((i//4==2)&(dy>0)),1.5*extra,0)
        edge=np.minimum(limx/(abs(dx)+1e-12),limy/(abs(dy)+1e-12))
        inner=(.035 if b.reroll else .05) if cut else 0.
        r=np.concatenate((edge,edge,np.full_like(dx,inner),np.full_like(dx,inner)))
        v=xyz(r*dx,r*dy,np.array([0,B,B,0])[:,None])+center
        s.add('Web',v,faces(4,96),ramp(RAW,1+.044*noise(v[...,0]*39,v[...,1]*39,4)),T)
from .pastry import crust,filling,plate,sealed_syrup,dust,RAW as CRUST_RAW,BROWN as CRUST_BROWN
from .mesh import pigment
TINT=(CRUST_BROWN-CRUST_RAW).astype("f")

def tools(s,b):
    for n in ('big','small'):
        r=.05 if n=='big' else .035
        s.lathe(n,b.tools[n].p,[(r,0),(r+.0006,.0002),(r+.0009,.031),(r+.002,.032),(r+.002,.034),
                   (r,.035),(r-.0005,.034),(r,.031),(r,0)],STEEL,21,'metal',96)
    o=b.tools['pin'].p+up(.027)
    profile=[(.0,-.299),(.011,-.297),(.013,-.29),(.012,-.251),(.01,-.242),(.024,-.24),(.027,-.235)]
    s.lathe('RollingPin',o,profile+[(r,-x) for r,x in profile[::-1]],WOOD*1.37,21,'wood',64,axis=1)
def tools0(s,b):
    ring=b.tools['press'].p
    s.lathe('SealRing',ring,[(.030,.0),(.034,.0),(.034,.006),(.0338,.007),(.030,.007),(.030,0)],TEAL,n=96)
    s.lathe('PressStem',ring,[(0,.013),(.029,.008),(.031,.0069),(.034,.007),(.033,.011),(.008,.019),
            (.007,.052),(.009,.054),(.009,.059),(0,.06)],STEEL,21,'metal',64)
def tools1(s,b):
    o=b.tools['brush'].p
    # Same elliptical footprint as the load and capillary transfer solver.
    rng=np.random.default_rng(91)
    for j in range(101):
        r=.985*sqrt((j+.3)/101)
        x,y=r*contact.TIP*np.array([cos(j*2.4),sin(j*2.4)])
        off=V(x,y,0)
        tip=o+off
        if b.tool=='brush' and b.tools['brush'].N>0 and b.name.startswith(('edge','glaze')):
            p=b.pies[b.focus]
            dx,dy=(tip-p.pos(b))[:2]
            if b.name.startswith('glaze') and np.hypot(dx,dy)<.0357:
                h=.022+contact.crown(p,dx,dy)
            elif .029<np.hypot(dx,dy)<.035:
                h=contact.lip_height(p,dx,dy)
            else:h=0.
            tip[2]=max(tip[2],p.pos(b)[2]+h)
        tint=clip(b.wash/.58)
        s.rod('Brush',tip,o+off*.79+up(.027),.00074,rng.uniform(.6,1.)*(GOLD*tint+CREAM*(1-tint)),'wet',n=6)
    s.lathe('Brush',o,[(0,.023),(.011,.024),(.011,.044),(.009,.048),(0,.048)],STEEL,21,'metal',28)
    s.rod('Brush',o+up(.046),o+up(.178),.007,WOOD,'wood')
def tools2(s,b):
    t=b.tools['spoon']
    o=t.p
    s.lathe('Spoon',o,[(0,0),(.009,.0015),(.015,.004),(.022,.011),(.024,.016),(.024,.017),(.022,.014),
                  (.014,.0046),(.009,.0023),(0,.0007)],STEEL,21,'metal',42,angle=t.a,ys=.88)
    s.rod('Spoon',o+rotate(V(-.021,0,.014),t.a),o+rotate(V(-.078,0,.148),t.a),.0044,STEEL)
    if b.pickup>.001:
        h=.016*sqrt(b.pickup/(1.105*22.5))
        s.lathe('Scoop',o,[(0,.001),(.014,.005),(.021,h),(.016,h+.003),(0,h+.004)],JAM,21,'wet',angle=t.a,ys=.86)
        fruit(s,'Scoop',o,.019,h,21,1,8,33,angle=t.a)
def tools3(s,b,metal=True):
    for n,lot in [('sifter','icing_sugar'),('caster','sprinkling_sugar'),('flour','dusting_flour')]:
        o=b.tools[n].p
        if metal:
            s.lathe(n,o,[(.022,0),(.023,.0005),(.029,.024),(.031,.028),(.030,.029),(.028,.027),(.021,0)],STEEL,21,'metal')
            s.rod(n,o+V(0,.027,.023),o+V(0,.059,.115),.003,STEEL)
            for i in np.arange(-.021,.022,.002):
                l=sqrt(max(.000001,.022**2-i*i))
                s.rod(n,o+V(i,-l,0),o+V(i,l,0),.00025,STEEL,n=5)
                s.rod(n,o+V(-l,i,0),o+V(l,i,0),.00025,STEEL,n=5)
        if b.stock[lot]>.001:
            s.lathe(lot,o,[(0,.00025),(.02,.0003),(.019,.0003+.00075*b.stock[lot]),(0,.001+.0012*b.stock[lot])],WHITE)
def tools4(s,b):
    o=b.tools['fork'].p
    from .fork import PROFILE,OFFSETS
    for y in OFFSETS:
        path=PROFILE
        r,x,z=PROFILE.T[:,:,None]
        a=np.arange(12)*TAU/12
        v=xyz(x+r*np.cos(a),y+r*np.sin(a),z)
        s.add('Fork',o+v,faces(len(path),12),STEEL,21,'metal')
    s.tile('Fork',o+V(-.022,0,.028),(.006,.0165,.0033),STEEL,'metal')
    s.rod('Fork',o+V(-.022,0,.028),o+V(-.042,0,.036),.0029,STEEL)
    s.rod('Fork',o+V(-.042,0,.036),o+V(-.084,0,.148),.0041,STEEL)
def tools5(s,b):
    o=b.tools['blade'].p
    s.tile('Knife',o+up(.017),(.0014,.016,.034),STEEL,'metal')
    s.rod('Knife',o+up(.033),o+up(.129),.006,IRON,'dry')
def tools6(s,b):
    o=b.tools['palm'].p
    for i in range(4):
        x=(i-1.5)*.008
        s.lathe('PressurePads',o+V(x,0,0),[(0,0),(.003,.0003),(.0039,.003),(.004,.027),(.003,.033),(0,.034)],TEAL,21,'dry',18,ys=1.55)
    s.tile('PadBridge',o+up(.035),(.035,.014,.01),TEAL)
def tools7(s,b):
    o=b.tools['film'].p+V(0,.006,0)
    s.lathe('WrapRoll',o+up(.013),[(0,-.086),(.013,-.086),(.013,.086),(0,.086)],WHITE,21,'china',32,axis=2)
def all_tools(s,b):
    for fn in (tools,tools0,tools1,tools2,tools3,tools4,tools5,tools6,tools7):fn(s,b)

class CrustCache:
    """Reuse one unchanged set of XYZ, triangles and colour per base/lid.
    Temperature is derived afresh from the current well even on a cache hit.
    All spatial controls are in the key. Fork holes follow the measured tool coordinates.
    """
    def __init__(self):
        self.parts={}
        self.groups={}
        self.patch={}
        self.shifted={}
        self.offsets={}
        self.tin_origin=None
        self.baked={}
        self.sealed_display={}
        self.pigment_display={}
        self.sieves=None
        self.syrup=None
    def emit(self,tag,stamp,build):
        last=self.groups.get(tag)
        if last is None or last[0]!=stamp:
            scene=Scene()
            build(scene)
            last=self.groups[tag]=(stamp,scene.out())
        return last[1]
    def pierced(self,p,data,initial,origin,masks):
        from .crumb import tine_distance2
        from .fork import OFFSETS
        probe=p.probe
        stamp=(tuple(probe.peak),probe.last_indent if probe.holes is None else probe.holes.tobytes())
        if self.patch.get('stamp')==stamp:return self.patch['loaded']
        # Coordinates here already belong to the unloaded left half. Apply
        # the gap only later, when both material finishes have been cut.
        sheet=self.patch['sheet'].reshape(-1,3)
        r2=tine_distance2(probe,sheet[:,0],sheet[:,1])
        z=initial[2]+(sheet[:,2]-np.exp(-r2/.0000025)*min(.00155,.6*probe.peak.max()))
        n=len(sheet)
        out={}
        # Re-anchor a loaded lid at its current support in float64 before
        # converting to USD points. This also keeps nearest-surface thermal
        # queries consistent on the two sides of a narrow fracture.
        for key,(_,f,c,t,mat) in data.items():
            points=self.patch['rest'][key].copy()
            if key in ('Crown0_dry','Crown0_glazed'):
                points[:n,2]=z
                if probe.holes is not None:
                    left=f[:,0]<n
                    keep=~left
                    keep[left]=r2[f[left]].mean(axis=1)>=.001**2
                    f=f[keep]
            elif key in self.patch.get('grains',{}):
                centers=self.patch['grains'][key]
                dsq=(centers[:,0]+.012)**2+np.min((centers[:,1,None]-OFFSETS)**2,axis=1)
                points[:,2]-=np.repeat(.0015*np.exp(-dsq/.0000035),30)
            points+=origin-initial
            points[masks[key],0]-=p.crack
            out[key]=(points.astype('f'),f,c,t,mat)
        self.patch.update(stamp=stamp,loaded=out,origin=origin.copy(),gap=p.crack)
        return out

    def get(self,p,b,cap,paint=None):
        i=p.i
        zone=2 if cap else 1
        h=b.heat
        origin=p.cap_pos(b) if cap else p.pos(b)
        if not cap and p.draw>0 and p.slot=='lift' and not p.lid:
            origin=b.tin.p+well(i)+up(.020*(1-p.draw))
        # Translation of the fixture and fracture half are independent
        # of surface topology. Only the fork indentation can open holes.
        key=(p.cap,p.top,p.thick,p.draw,p.seal if cap else None,p.vent if cap else None,p.edge,
             p.fruit,p.compact.tobytes(),p.film.tobytes() if cap else p.rim.tobytes(),
             tuple(p.sprays) if cap and i==0 else ())
        rise=h.lift[i] if cap else 0.
        setting=h.structure[zone,i]
        factor=h.brown[zone,i]
        # Fully set pastry resting in the tin. Use a 2 um threshold in the moving oven and 1 um elsewhere
        # for cumulative rise, one ppm for setting. Pigment and temperature
        # fields are continuous. Handling and contact always use full detail.
        baked=p.slot=='tin' and p.cap=='joined' and setting>.99999 and not p.half
        if baked:
            height,solid,_,_=self.baked.get((i,cap),(rise,setting,None,None))
            if abs(height-rise)<(2.e-6 if b.name in ("unload","bake") else 1.e-6) and abs(solid-setting)<1.e-6:
                rise,setting=height,solid
        key+=(rise,setting,None if baked else factor)
        probe=getattr(p,'probe',None) if cap else None
        loaded=probe is not None and probe.peak.any()
        last=self.parts.get((i,cap))
        # A first exposure after fracture has no unloaded material cache.
        # In that case build directly from the current probe as before.
        if loaded and (not self.patch or last is None or last[0]!=key):
            key+=(tuple(probe.peak),probe.last_indent if probe.holes is None else probe.holes.tobytes())
        if last is None or last[0]!=key:
            sc=Scene()
            if cap and not i:self.patch={}
            pigments={} if baked else None
            crust(sc,p,b,cap,self.patch if cap and not i and not loaded else None,pigments,separate_dust=bool(i))
            data=sc.out()
            if baked:
                # Per-vertex Maillard coefficients, including glaze and
                # pore shading, on the same material coordinates as the skin.
                for name,parts in pigments.items():
                    gain,bias,light=[np.concatenate(a).ravel().astype('f') for a in zip(*parts)]
                    pigments[name]=(gain,bias,light,np.clip(factor*gain+bias,0,1))
                # Glazed and dry faces have distinct index lists and shaders.
                # Where they partition exactly the same vertex field, one
                # solve supplies both. Recheck on every retessellation.
                if cap:
                    a,bkey=f'Crown{i}_glazed',f'Crown{i}_dry'
                    if (a in pigments and bkey in pigments
                            and np.array_equal(data[a][0],data[bkey][0])
                            and np.array_equal(data[a][2],data[bkey][2])
                            and all(np.array_equal(u,v) for u,v in zip(pigments[a],pigments[bkey]))):
                        pigments[bkey]=pigments[a]
                        v,f,c,t,m=data[bkey]
                        data[bkey]=(data[a][0],f,data[a][2],t,m)
                self.baked[i,cap]=rise,setting,factor,pigments
            if cap and not i and self.patch:
                self.patch['rest']={k+'_'+m:np.concatenate([part[0] for part in parts])
                                    for (k,m),parts in sc.parts.items()}
            masks={n:np.flatnonzero(np.concatenate(m)) for n,m in sc.masks.items()} if i==0 else {}
            self.parts[i,cap]=(key,data,sc.fields,origin.copy(),p.crack,masks)
            return data
        _,data,fields,initial,crack,masks=last
        if loaded and self.patch:
            data=self.pierced(p,data,initial,origin,masks)
            initial,crack=self.patch['origin'],self.patch['gap']
        delta=origin-initial
        moved=delta.any()
        diff=p.crack-crack
        if diff:
            prior=self.shifted.get(cap)
            if prior is None or prior[0] is not data or prior[1]!=diff:
                shifted={}
                for name,(v,f,c,t,mat) in data.items():
                    v=v.copy()
                    v[masks[name],0]-=diff
                    shifted[name]=(v,f,c,t,mat)
                self.shifted[cap]=(data,diff,shifted)
            data=self.shifted[cap][2]
        T=h.T[:,i]
        fresh={}
        colors={}
        temperatures={}
        constant=np.float32(T[zone])
        for name,(v,f,c,_,finish) in data.items():
            if baked:
                _,_,base,pigments=self.baked[i,cap]
                if base!=factor and name in pigments:
                    params=pigments[name]
                    if id(params) not in colors:
                        # Sub-sample chromatic shifts only below display precision.
                        # Pigments are material coefficients. Thermal state, moisture,
                        # dough shape and lighting still update at their native rate.
                        old=self.pigment_display.get((i,cap,name))
                        if (paint is not None and old is not None and old[0] is params
                                and abs(old[1]-factor)<.00025):
                            colors[id(params)]=old[2]
                        elif paint is None:
                            colors[id(params)]=pigment(c,factor,params,TINT)
                        else:
                            colors[id(params)]=np.empty_like(c)
                            self.pigment_display[i,cap,name]=(params,factor,colors[id(params)])
                            paint.append((c,factor,params,TINT,colors[id(params)]))
                    c=colors[id(params)]
            if moved:self.offsets[name]=delta
            if name in fields:
                # The two finishes can share the same interpolation closures.
                # Assign a row-strided field directly to the float32 result,
                # without expanding it into two temporary float64 slabs.
                funcs=tuple(fields[name])
                temp=temperatures.get(funcs)
                if temp is None:
                    temp=temperatures[funcs]=np.empty(len(v),'f')
                    start=0
                    for func in funcs:
                        a=func(T)
                        temp[start:start+a.size].reshape(a.shape)[:]=a
                        start+=a.size
                    assert start==len(v)
            else:
                temp=np.broadcast_to(constant,(len(v),))
            fresh[name]=(v,f,c,temp,finish)
        return fresh
    def grains(self,p,b):
        i=p.i
        cap=p.cap_pos(b)
        # Use the current tessellation even during the micron-scale reuse
        # of the set skin. Contact pie 0 keeps its original pressure patch.
        rise,solid=self.parts[i,True][0][-3:-1]
        stamp=(tuple(p.sprays),rise,solid,p.cap,p.top,p.seal,p.compact.tobytes())
        before=self.parts.get((i,'dust'))
        if before is None or before[0]!=stamp:
            scene=Scene()
            dust(scene,'Crown'+str(i),cap,p,SEED+131*i,b.heat.T[2,i],rise,solid)
            before=self.parts[i,'dust']=(stamp,scene.out(),cap.copy())
        _,parts,origin=before
        delta=cap-origin
        if delta.any():self.offsets.update(dict.fromkeys(parts,delta))
        return {k:(v,f,c,np.broadcast_to(np.float32(b.heat.T[2,i]),(len(v),)),m)
                for k,(v,f,c,_,m) in parts.items()}

    def sealed_key(self,p):
        return (p.thick,p.fruit,p.juice,p.crack,p.slot,p.cap,p.lid,tuple(p.compact))
    def refresh_liquid(self,b):
        # In an intact seated pie, the fruit moves with its well plus a small
        # decrease of fill depth as water evaporates.  A 4 mg change gives
        # 2.03 um at the top surface (1.105 g/mL, 17.9 cm^2). Keep the current
        # fine tessellation below this scale. Never quantize the mass or the
        # temperature of any ingredient, and invalidate after cutting.
        for p in b.pies:
            prev=self.sealed_display.get(p.i)
            if prev is None or prev[0]!=self.sealed_key(p) or abs(prev[1]-b.heat.ev[3:,p.i].sum())>.004:return True
        return False
    def seated_food(self,p,b,fresh):
        i=p.i
        if fresh:
            data=self.food(p,b)
            anchor={k:self.offsets.get(k,0.) for k in data}
            self.sealed_display[i]=(self.sealed_key(p),b.heat.ev[3:,i].sum(),p.pos(b).copy(),data,anchor)
            return data
        _,_,origin,data,anchor=self.sealed_display[i]
        delta=p.pos(b)-origin
        from .fruit import packing
        sample,radii,kinds,_=packing(i)
        t,c=b.heat.T[3:,i]
        temp=c+(t-c)*np.clip((sample[:,2]/.012-.59)/.36,0.,1.)
        prefix='Mince'+str(i)
        current={}
        for k,(vertices,faces,colors,prev,mat) in data.items():
            name=k[len(prefix):].split('_')[0]
            if name in ('','core'):
                T=np.broadcast_to(np.float32(c if name else t),(len(vertices),))
            else:
                part=('raisin','peel','apple','satsuma','zest').index(name)
                T=np.repeat(temp[kinds==part].astype('f'),336 if i==0 else 60)
            assert len(T)==len(vertices)
            self.offsets[k]=delta+anchor[k]
            current[k]=(vertices,faces,colors,T,mat)
        return current

    def food(self,p,b):
        # Once loaded, a filling can translate with its well. Its material
        # frame changes only on evaporation, fracture or inclusion motion.
        i=p.i
        name='Mince'+str(i)
        h=b.heat
        loss=h.ev[3:,i].sum()
        key=(p.thick,p.fruit,p.juice,p.crack,p.slot=='tin')
        mobile=i==0 and p.inclusions is not None
        if mobile:
            # Crack, drainage and evaporation change the liquid. Fruit can
            # continue to deform after those interfaces have settled.
            key+=(loss,)
        last=self.parts.get((i,'fruit'))
        if last is None or last[0]!=key:
            part=Scene()
            filling(part,p,b)
            data=part.out()
            self.parts[i,'fruit']=(key,data,p.pos(b).copy(),loss)
            return data
        _,data,origin,original=last
        delta=p.pos(b)-origin
        if delta.any():self.offsets.update(dict.fromkeys(data,delta))
        t,c=h.T[3:,i]
        result={}
        from .fruit import packing
        sample,radii,kinds,_=packing(i)
        if mobile:
            from .crumb import skin
            stretch=1-p.inclusions.strain
            radii=radii*np.column_stack((stretch**-.5,stretch**-.5,stretch))
        temp=c+(t-c)*np.clip((sample[:,2]/.012-.59)/.36,0.,1.)
        if loss!=original:
            # Re-solve the irregular syrup boundaries and move each piece
            # according to its own packed depth, as in fruit.rest.
            if self.syrup is None:self.syrup=sealed_syrup(b)
            shell,core,color=self.syrup
            for suffix,points,temperature in (('',shell[i],t),('core',core[i],c)):
                k=name+suffix+'_wet'
                _,f,C,_,mat=data[k]
                result[k]=(points,f,color[i] if suffix else C,
                           np.broadcast_to(np.float32(temperature),(len(points),)),mat)
            dz=(original-loss)/1.105*1.e-6/.00179*sample[:,2]/.012
        for k,(v,f,C,_,mat) in data.items():
            suffix=k[len(name):].split('_')[0]
            if suffix in ('','core'):
                if loss!=original:
                    self.offsets.pop(k,None)
                    continue
                T=np.broadcast_to(np.float32(c if suffix else t),(len(v),))
            else:
                j=('raisin','peel','apple','satsuma','zest').index(suffix)
                T=np.repeat(temp[kinds==j].astype('f'),336 if i==0 else 60)
                if mobile:
                    mask=kinds==j
                    unit=skin(int(mask.sum()),j,j)[0]
                    centers=p.pos(b)+p.inclusions.x[mask]
                    v=(centers[:,None,None,:]+unit*radii[mask,None,None,:]).reshape(-1,3).astype('f')
                    self.offsets.pop(k,None)
                elif loss!=original:
                    v=v.copy()
                    v[:,2]+=np.repeat(dz[kinds==j],336 if i==0 else 60)
                assert len(T)==len(v)
            result[k]=(v,f,C,T,mat)
        return result

def paint_skin(jobs):
    for args in jobs:pigment(*args)

def make(b,cache=None,local=False,pool=None):
    if cache is None:
        s=Scene()
        bench(s,b);plate(s,b);vessels(s,b);sheet(s,b);all_tools(s,b)
        for p in b.pies:
            if p.shell:crust(s,p,b,False)
            if p.fruit:filling(s,p,b)
            if p.lid:crust(s,p,b,True)
        return s.out()
    cache.offsets={}
    cache.syrup=None
    # Read only the current, stationary-in-time batch. The liquid rings
    # depend on the well positions and evaporated mass, not the crust.
    # Join before publishing any USD or starting the mechanical solve.
    liquid=None
    if (pool is not None and b.name in ('bake','unload') and b.heat.loaded
            and all(p.slot=='tin' and p.fruit and not p.half and p.inclusions is None for p in b.pies)):
        liquid=pool.submit(sealed_syrup,b) if cache.refresh_liquid(b) else False
    else:
        cache.sealed_display.clear()
        cache.pigment_display.clear()
    def positions(*names):
        return tuple((tuple(b.tools[n].p),b.tools[n].a) for n in names)
    # The steel tray translates as a unit. Keep its room, grid and original
    # tessellation stable and transform thermal rays by exactly the same delta.
    if cache.tin_origin is None:cache.tin_origin=b.tin.p.copy()
    data=dict(cache.emit('bench',(),lambda s:bench(s,b)))
    if not np.array_equal(b.tin.p,cache.tin_origin):
        cache.offsets['Tin_metal']=b.tin.p-cache.tin_origin
    def adjust(name,T):
        if name in data:
            v,f,c,_,mat=data[name]
            data[name]=(v,f,c,np.broadcast_to(np.float32(T),(len(v),)),mat)
    adjust('Tin_metal',b.heat.metal)
    d=b.dish
    data.update(cache.emit('plate',tuple(d.center),lambda s:plate(s,b,base_only=True)))
    for name in ('ServicePlate_china','StonewareSpeckle_china'):adjust(name,d.T)
    if d.film.any() or d.drops or d.crumbs:
        from .pastry import runoff
        s=Scene()
        runoff(s,b)
        data.update(s.out())
    vessels_key=(positions(*b.cups),tuple(b.bowlmass(n) for n in b.cups),b.crumb,b.hydrate,b.blend)
    data.update(cache.emit('vessels',vessels_key,lambda s:vessels(s,b,False)))
    if b.flights:
        s=Scene()
        flights(s,b)
        data.update(s.out())
    for name in ('contents_mix_dry','butter_dry'):adjust(name,b.heat.chill[0])
    sheet_key=(b.stock['board_flour'],b.dough,b.sheet,b.scrap,b.reroll,b.thick,b.folds,b.film,
               b.turn.dx if b.turn else None,getattr(b,'pitch',None),getattr(b,'sheetarea',None),
               tuple((p.shell,p.lid) for p in b.pies))
    data.update(cache.emit('sheet',sheet_key,lambda s:sheet(s,b)))
    for name in ('Dough_dry','Web_dry','Cling_film'):adjust(name,b.heat.chill[0])
    # The three rigid sieves translate. Rebuild only their remaining contents.
    if cache.sieves is None:
        s=Scene()
        tools3(s,b)
        meshes=s.out()
        cache.sieves={n+'_metal':(meshes[n+'_metal'],b.tools[n].p.copy()) for n in ('sifter','caster','flour')}
    for k,(part,o) in cache.sieves.items():
        data[k]=part
        delta=b.tools[k.split('_')[0]].p-o
        if delta.any():cache.offsets[k]=delta
    brushing=b.tool=='brush' and b.tools['brush'].N>0 and b.name.startswith(('edge','glaze'))
    for draw,k in (
       (tools,positions('big','small','pin')),(tools0,positions('press')),
       (tools1,(positions('brush'),b.wash,b.tick if brushing else None)),
       (tools2,(positions('spoon'),b.pickup)),
       (tools3,(positions('sifter','caster','flour'),b.stock['icing_sugar'],b.stock['sprinkling_sugar'],b.stock['dusting_flour'])),
       (tools4,positions('fork')),(tools5,positions('blade')),(tools6,positions('palm')),(tools7,positions('film'))):
        data.update(cache.emit(draw,k,lambda s:draw(s,b,False) if draw is tools3 else draw(s,b)))
    paint=[] if liquid is not None else None
    for p in b.pies:
        if p.shell:data.update(cache.get(p,b,False,paint))
        if p.fruit and liquid is None:data.update(cache.food(p,b))
        if p.lid:
            data.update(cache.get(p,b,True,paint))
            if p.i and p.sprays:data.update(cache.grains(p,b))
    if liquid is not None:
        # Only the frozen material coefficients and the current heat state
        # cross to the pigment worker. Writes target new arrays for this frame.
        painted=pool.submit(paint_skin,paint)
        cache.syrup=liquid.result() if liquid else None
        for p in b.pies:data.update(cache.seated_food(p,b,liquid is not False))
        painted.result()
    if not local:
        for name,delta in cache.offsets.items():
            v,f,c,t,mat=data[name]
            data[name]=((v+delta).astype('f'),f,c,t,mat)
    return data
