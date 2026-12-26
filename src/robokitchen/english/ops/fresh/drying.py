"""05E. Contact-constrained water ledger, slotted sieves and finite absorbent pads."""
from collections import defaultdict
import math
import numpy as np
from . import visual as v,room,linear
from .handling import impulse,Hold,Group,transfer
NAMES=tuple(prefix+str(i) for prefix in ('Sprinkle','Sheet','Sieve','DripBowl') for i in (0,1))
Y=.231
MESH=.052
STORAGE=[(.132,-.134,.033),(-.132,-.134,.033)]


def build(a,stage):
    a.pads=[]
    a.pools=[]
    a.layers={}
    from pxr import UsdGeom
    from ..finishes import bevel
    for i,x in enumerate(room.X):
        basin=v.body(stage,'DripBowl'+str(i),a.base+[x,Y,0])
        v.box(stage,basin,(.304,.253),.041,v.TEAL)
        for child in basin.GetChildren():
            if child.GetName().startswith(('rail','end')):
                UsdGeom.Gprim(child).CreateDisplayOpacityAttr([.33])
        # Eight unconnected puddles under the eight food seats. Full-scale
        # ellipsoid volume is four mL in aggregate before clipping the bottom.
        drops=v.Surface()
        for j in range(8):
            x0=.065*(j%4-1.5)
            y0=.086*(j//4-.5)
            drops.lump((x0,y0,.00445),(.021,.012,.000475),(.826,.522,.174),22,9,
                       jitter=.071,yaw=.25*j,seed=j)
        pool=drops.emit(stage,basin,'Runoff')
        pool.CreateDisplayOpacityAttr([.81])
        pool.MakeInvisible()
        a.pools.append((pool,np.asarray(pool.GetPointsAttr().Get()).copy()))
        sieve=v.body(stage,'Sieve'+str(i),a.base+[x,Y,0])
        for k in (-1,1):
            v.rect(stage,sieve,'rail'+str(k+1),(0,k*.1235,MESH-.003),(.299,.006,.016),v.SILVER)
        for j in range(36):
            v.rect(stage,sieve,'tine'+str(j),((j-17.5)*.0082,0,MESH-.0017),(.0056,.242,.0034),v.SILVER)
        shaker=v.body(stage,'Sprinkle'+str(i),a.base+[STORAGE[i][0],STORAGE[i][1],room.BOARD+.017],.196)
        v.rect(stage,shaker,'tank',(0,0,0),(.235,.031,.032),v.IVORY)
        v.rect(stage,shaker,'handle',(0,0,.022),(.14,.019,.014),v.TEAL)
        v.rect(stage,shaker,'lid',(0,0,-.015),(.236,.032,.0035),v.SILVER,False)
        for name in ('tank','handle','lid'):
            UsdGeom.Imageable(shaker.GetChild(name)).MakeInvisible()
        bevel(stage,shaker,'Porcelain',(0.,0.,0.),(.235,.031,.032),.012,.004,v.IVORY,'glaze')
        bevel(stage,shaker,'ThumbRest',(0.,0.,.022),(.14,.019,.014),.008,.0024,v.TEAL,'rubber')
        bevel(stage,shaker,'Holes',(0.,0.,-.015),(.236,.032,.0035),.012,.001,v.SILVER,'alloy')
        for j in range(21):
            v.rect(stage,shaker,'vent'+str(j),((j-10)*.0105,0,-.0168),(.0018,.0007),v.INK,False)
        pad=v.body(stage,'Sheet'+str(i),a.base+[STORAGE[i][0],.103,room.BOARD+.009],.176)
        obj=v.rect(stage,pad,'blotter',(0,0,0),(.221,.075,.016),v.IVORY)
        a.pads.append(obj.GetDisplayColorAttr())
        v.rect(stage,pad,'spine',(0,0,.013),(.197,.045,.010),(.378,.23,.084))
        for j in range(21):
            v.rect(stage,pad,'grain'+str(j),((j-10)*.0103,0,.0081),(.001,.074,.0003),(.71,.677,.58),False)
        UsdGeom.Imageable(pad.GetChild('spine')).MakeInvisible()
        bevel(stage,pad,'ThumbRest',(0.,0.,.013),(.197,.045,.010),.014,.0019,(.217,.102,.034),'rubber')
    a.ledger=Ledger(a.parts,a.base)


def film(a,stage,actor,p):
    if p.form!='round':return
    rng=np.random.default_rng(p.dest*80+p.shape[0])
    # Salt crystallites and condensate are drawn only after observed uptake.
    crystals=v.Surface()
    wet=v.Surface()
    for k in range(42):
        theta=math.tau*k*.618
        r=.019*math.sqrt((k+.5)/42.)
        y,z=r*math.cos(theta),r*math.sin(theta)-.002
        c=rng.uniform(.78,1.)
        crystals.lump((p.size[0]*.5+.0003,y,z),(.00047,.00058,.00054),
                      (c,c,.94*c),7,5,exponent=.45)
        if k%3==0:
            wet.lump((p.size[0]*.5+.00028,y+.0012,z),(.00076,.00191,.00186),
                     (.845,.691,.365),10,7)
    salt=crystals.emit(stage,actor,'Salt')
    drops=wet.emit(stage,actor,'Moisture')
    drops.CreateDisplayOpacityAttr([.68])
    for node in (salt,drops):node.MakeInvisible()
    a.layers[p.name]=[(node,np.asarray(node.GetPointsAttr().Get()).copy()) for node in (salt,drops)]



def run(a,t):
    a.cam='wide'
    items=[p for p in a.parts if p.form=='round']
    waves=[]
    for start in (0,4):
        waves.append([p for p in items if start<=p.shape[0]<start+4])
    goals={p.name:a.base+[room.X[p.dest]+.065*(p.shape[0]%4-1.5),Y+.086*(p.shape[0]//4-.5),
                         MESH+.003+p.size[0]*.5] for p in items}
    linear.coins(t,a,waves,goals,'rack')
    t.mark('dry_sieves')
    t.grip=g=Group(t.k,[Hold('Sprinkle'+str(i),.196,(.053,.011,.004),6.) for i in range(2)])
    def poses(prefix,y,h):
        return {prefix+str(i):a.base+[x,y,h] for i,x in enumerate(room.X)}
    home={n:np.asarray(t.k.read(n)[0]) for n in g.handles}
    high={n:[*p[:2],a.base[2]+.207] for n,p in home.items()}
    g.route(t,'lift_salt',high,.66)
    g.route(t,'aim_salt',poses('Sprinkle',Y-.096,.176),1.14)
    g.route(t,'season',poses('Sprinkle',Y-.096,.125),.36)
    g.route(t,'season',poses('Sprinkle',Y+.096,.125),1.69)
    g.route(t,'season',poses('Sprinkle',Y-.096,.125),1.37)
    g.route(t,'clear_salt',poses('Sprinkle',Y-.096,.177),.37)
    g.route(t,'return_salt',high,1.0)
    g.route(t,'return_salt',home,.64)
    t.grip=None
    a.cam='salt_detail'
    t.tick('exude',54)
    t.mark('collected')
    a.cam='wide'
    t.grip=g=Group(t.k,[Hold('Sheet'+str(i),.176,(.059,.019,.004),5.) for i in range(2)])
    home={n:np.asarray(t.k.read(n)[0]) for n in g.handles}
    high={n:[*p[:2],a.base[2]+.213] for n,p in home.items()}
    g.route(t,'lift_blotter',high,.68)
    for j in (-1,1):
        y=Y+j*.043
        g.route(t,'align_blotter',poses('Sheet',y,.138),.84)
        g.route(t,'absorb',poses('Sheet',y,MESH+.010),.48)
        t.tick('absorb',13)
        t.mark('blot'+str(j+1))
        g.route(t,'lift_blotter',poses('Sheet',y,.158),.55)
    g.route(t,'drain_sheet',high,.99)
    g.route(t,'drain_sheet',home,.59)
    t.grip=None
    t.tick('drain_sheet',6)
    for wave in waves:
        targets={p.name:a.base+[room.X[p.dest]+.065*(p.shape[0]%4-1.5),room.Y+.086*(p.shape[0]//4-.5),
                          room.SCALE+.008+p.size[0]*.5] for p in wave}
        transfer(t,[Hold(p.name,p.g*.001,(.006,.012),3.,0.,linear.FLAT) for p in wave],targets,
                 a.base[2]+.162,'serve_flat',durations=(.59,1.19,.69))


class Ledger:
    """Single 50 ms update from body positions, speeds and actual contacts.

    Accelerated benchmark transfer rates. Salt delivery requires moving over
    a supported round. Static inventory is finite. Only a solid contact can
    wick exudate into a pad, and total water includes the captured liquid.
    """
    def __init__(self,parts,origin):
        self.base=origin
        self.items=[p for p in parts if p.form=='round']
        self.salt={p.name:0. for p in self.items}
        self.surface=dict(self.salt)
        self.expelled=dict(self.salt)
        self.spice=[4.,4.]
        self.pool=[0.,0.]
        self.blots=[0.,0.]
        self.last={}

    def update(self,row):
        pressure=0.
        xy=row['xyz_m']
        dt=.05
        for p in self.items:
            n,i=p.name,p.dest
            sieve='Sieve'+str(i)
            pour='Sprinkle'+str(i)
            pad='Sheet'+str(i)
            offset=np.subtract(xy[pour],xy[n])
            speed=abs(xy[pour][1]-self.last.get(pour,xy[pour])[1])/dt
            supported=impulse(row,n,sieve)>1.e-5
            if (supported and abs(offset[0])<.116 and abs(offset[1])<.027 and
                .04<offset[2]<.078 and speed>.019 and row['rot'][pour][2][2]>.94):
                amt=min(self.spice[i],.151*dt)
                self.spice[i]-=amt
                self.salt[n]+=amt
            if supported and self.salt[n]>.01:
                amt=min(.73-self.expelled[n],1.33*self.salt[n]*dt)
                self.expelled[n]+=amt
                self.surface[n]+=amt
                drained=min(max(0.,self.surface[n]-.245),.0065)
                self.pool[i]+=drained
                self.surface[n]-=drained
            contact=impulse(row,n,pad)/dt
            if supported and contact>.025:
                pressure+=contact
                take=min(self.surface[n],dt*min(.64,contact*1.5),4.4-self.blots[i])
                self.blots[i]+=take
                self.surface[n]-=take
        self.last={n:xy[n] for n in ('Sprinkle0','Sprinkle1')}
        water=sum(self.surface.values())+sum(self.blots)+sum(self.pool)-sum(self.expelled.values())
        return dict(salt_g=self.salt.copy(),surface_g=self.surface.copy(),expelled_g=self.expelled.copy(),
                    shaker_g=self.spice.copy(),pad_g=self.blots.copy(),pool_ml=self.pool.copy(),
                    blot_N=pressure,liquid_ml=sum(self.pool),sheet_gain_g=sum(self.blots),
                    surface_water_g=sum(self.surface.values()),sheet_saturation_pct=max(self.blots)/4.4*100.,
                    min_salt_g=min(self.salt.values()),max_salt_g=max(self.salt.values()),
                    water_error_g=abs(water),salt_error_g=abs(sum(self.salt.values())+sum(self.spice)-8.))


def publish(a):
    from pxr import Vt
    for shade,weight in zip(a.pads,a.ledger.blots):
        shade.Set([tuple(c*(1.-.7*weight/4.4) for c in v.IVORY)])
    for (pool,coords),vol in zip(a.pools,a.ledger.pool):
        if vol>.02:
            pts=coords.copy()
            pts[:,2]=.00408+(pts[:,2]-.004)*min(vol*.25,1.)
            pool.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
            pool.MakeVisible()
    for n,layers in a.layers.items():
        amount=[a.ledger.salt[n]/.108,a.ledger.surface[n]/.245]
        for (node,coords),fraction in zip(layers,amount):
            if fraction<.011:node.MakeInvisible()
            else:
                pts=coords.copy()
                pts[:,0]=.007+(pts[:,0]-.007)*min(fraction,1.)
                node.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
                node.MakeVisible()


def audit(parts,base,rows):
    state=Ledger(parts,base)
    match=True
    onset=first_wick=None
    for i,r in enumerate(rows):
        signals=state.update(r)
        if any(signals[n]!=r['metrics'][n] for n in signals):
            match=False
        if signals['liquid_ml']>=3. and onset is None:onset=i
        if signals['sheet_gain_g']>.001 and first_wick is None:first_wick=i
    return dict(conservation=signals['water_error_g']<.001 and signals['salt_error_g']<.001,
                exudate=onset is not None and first_wick is not None and onset<first_wick,
                salted_all=signals['min_salt_g']>=.03 and signals['max_salt_g']<=.6,
                blot=signals['sheet_gain_g']>=1. and signals['surface_water_g']<=2. and signals['sheet_saturation_pct']<=95,
                independent_water=match)
