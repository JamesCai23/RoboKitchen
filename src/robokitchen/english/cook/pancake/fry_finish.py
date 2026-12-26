"""03C2. A contact-supported absorbent liner and gravity-fed milk drizzle."""
import math
import numpy as np
from scipy.spatial.transform import Rotation

PAPER='ENKitchenPaper'
BOTTLE='ENCondensedMilk'
PARK=(-1.667,-1.690,.961)
PLATE='ENDish'
TIP=.063
MASS=.237
CHARGE=18.75
MILK_G_ML=1.30
HEIGHT=.0024
NAMES=['ENFry%02d'%i for i in range(4)]


def impulse(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted([a,b])),0.)


def supported(row,i):
    return impulse(row,NAMES[i],PAPER)>1.e-9 and impulse(row,PAPER,PLATE)>1.e-9


class Finish:
    def __init__(self):
        self.absorbed_g=[0.]*4
        self.carry_g=[0.]*4
        self.carry_J=[0.]*4
        self.paper_J=self.cool_J=0.
        self.on_paper=[0.]*4
        self.drip=[0.]*4
        self.tracks=[[] for _ in range(4)]
        self.flights=[]
        self.reserve=4*CHARGE
        self.charge=0.
        self.lost=0.
        self.errors=set()
        self.prev=None
        self.previous=None
        self.flow=0.
        self.wetted=[]

    @property
    def drained(self):
        return sum(g>.10 and s>=.35 for g,s in zip(self.absorbed_g,self.on_paper))

    def drain(self,row,heat,dt):
        if heat.oil.wick_g:
            i=heat.food.index(heat.oil.wick_piece)
            self.carry_g[i]+=heat.oil.wick_g
            self.carry_J[i]+=heat.oil.wick_J
        for i in range(4):
            g=self.carry_g[i]
            if g<=0.:
                continue
            loss=self.carry_J[i]*(-math.expm1(-dt*.028))
            self.carry_J[i]-=loss
            self.cool_J+=loss
            if not supported(row,i) or row.get('seal_id')==i:
                continue
            self.on_paper[i]+=dt
            # A limited mobile fraction of the hot surface film can wick
            # into paper. The rest stays on the sandwich.
            dm=min(max(0.,.78-self.absorbed_g[i]),g*(-math.expm1(-.5*dt)))
            if dm<=0.:
                continue
            q=self.carry_J[i]*dm/g
            self.carry_J[i]-=q
            self.paper_J+=q
            self.absorbed_g[i]+=dm
            self.carry_g[i]-=dm
            origin=row['tools'][PAPER]
            a=Rotation.from_quat(origin['quat']).as_matrix()
            local=np.subtract(row['pieces'][1+i]['xyz'],origin['xyz_m'])@a
            self.wetted.append([float(local[0]),float(local[1]),dm])

    def land(self,row,dt):
        queue=[]
        for p in self.flights:
            old=p['pos']
            end=old+p['v']*dt+[0.,0.,-4.905*dt*dt]
            p['v'][2]-=9.81*dt
            accepted=False
            for i,x in enumerate(row['pieces'][1:5]):
                top=x['xyz'][2]+.032
                if not old[2]>=top>=end[2] or not supported(row,i) or x['nz']>-.96:
                    continue
                ratio=(old[2]-top)/max(1.e-7,old[2]-end[2])
                local=(old+ratio*(end-old)-x['xyz'])@Rotation.from_quat(x['quat']).as_matrix()
                if abs(local[0])<.030 and abs(local[1])<.030:
                    self.drip[i]+=p['ml']
                    self.tracks[i].append((float(local[0]),float(local[1]),p['ml']))
                    accepted=True
                    break
            if not accepted:
                if end[2]<row['plate_xyz'][2]-.004:
                    self.lost+=p['ml']
                else:
                    p['pos']=end
                    queue.append(p)
        self.flights=queue

    def advance(self,row,heat,dt):
        self.drain(row,heat,dt)
        if dt:
            self.land(row,dt)
        bottle=row['tools'][BOTTLE]
        rot=Rotation.from_quat(bottle['quat']).as_matrix()
        tip=bottle['xyz_m']+rot[:,2]*TIP
        speed=np.zeros(3) if not dt or self.prev is None else (tip-self.prev)/dt
        self.prev=tip
        if np.linalg.norm(speed)>1.2:
            self.errors.add('nozzle_jump')
        self.flow=0.
        if rot[2,2]>.90:
            refill=min(self.reserve,CHARGE-self.charge,dt*33.)
            self.reserve-=refill
            self.charge+=refill
        # The metering valve only opens when the outlet points down.
        # The bottle must refill upright before releasing another charge.
        if rot[2,2]<-.988 and self.charge>1.e-8 and dt>0.:
            fixture=row.get('fixture')
            if not fixture or fixture['body']!=BOTTLE or fixture['peak_N']<=.01:
                self.errors.add('uncontrolled_pour')
            if self.drained!=4:
                self.errors.add('milk_before_paper')
            flow=7.5*min(1.,(-rot[2,2]-.988)/.008)
            self.flow=min(self.charge,dt*flow)
            if self.flow>0.:
                self.charge-=self.flow
                self.flights.append(dict(ml=self.flow,pos=tip.copy(),v=speed+.089*rot[:,2]))
        if self.lost>.05:
            self.errors.add('milk_missed_toast')

    def snapshot(self,heat):
        oil=heat.oil
        source=getattr(heat,'pour',None)
        not_in_pan=(oil.d.oil_g-source.land*.92) if source is not None else 0.
        flight=sum(p['ml'] for p in self.flights)
        return dict(paper_contact_count=self.drained,paper_s=self.on_paper.copy(),
                    retained_oil_g=self.carry_g.copy(),paper_oil_g=self.absorbed_g.copy(),
                    oil_residual_g=oil.g+sum(self.carry_g)+sum(self.absorbed_g)+not_in_pan-oil.d.oil_g,
                    uptake_residual_J=oil.wicked_J-self.paper_J-self.cool_J-sum(self.carry_J),
                    milk_left_ml=self.reserve+self.charge,dose_ml=self.charge,drip_toast_ml=self.drip.copy(),
                    airborne_ml=flight,drizzle_ml=sum(self.drip),missed_ml=self.lost,
                    drizzled_count=sum(v>16. for v in self.drip),
                    milk_residual_ml=self.reserve+self.charge+flight+sum(self.drip)+self.lost-4.*CHARGE)


def install(stage,d,usd_only):
    from pxr import UsdGeom
    from robokitchen.english.cook.bridge.native import body
    from .kitchen import cylinder,loft
    from .fry_skin import configure
    from ..bodies import vectors
    from robokitchen.english.cook.bridge.mesh import _surface
    # A thin independent sheet on the plate. Eased edges and a shallow
    # embossed finish are render-only, support is the actual convex disk.
    theta=np.arange(64)*(2*np.pi/64)
    rs=np.linspace(1.,.015,23)[:,None]
    x,y=.113*rs*np.cos(theta),.113*rs*np.sin(theta)
    z=HEIGHT/2+.00011*np.cos(x*652.)*np.cos(y*652.)+.0005*rs**13*np.cos(theta*11.)
    rings=np.stack((x,y,z),axis=2)
    lower=np.c_[x[0],y[0],np.full(len(theta),-HEIGHT/2)]
    v,f=_surface(np.concatenate((lower[None],rings)))
    actor=body(stage,PAPER,np.asarray(d.plate)+[0.,0.,.0016],np.eye(3),.027,
               [cylinder(.113,-HEIGHT/2,HEIGHT/2)],(v,f))
    paper=UsdGeom.Mesh(actor.GetChild('surface')).CreateDisplayColorPrimvar('vertex')
    paper.Set(vectors(np.tile([.83,.852,.812],(len(v),1))))
    configure(actor,usd_only)
    mesh,faces=loft([(.023,-.047),(.028,-.044),(.028,.029),(.026,.035),
                     (.014,.042),(.013,.048),(.006,.051),(.004,.063)])
    dispenser=body(stage,BOTTLE,PARK,np.eye(3),MASS,[cylinder(.028,-.047,.035),
                   cylinder(.013,.035,.049),cylinder(.006,.049,TIP)],(mesh,faces))
    colors=np.tile([.881,.736,.46],(len(mesh),1))
    colors[mesh[:,2]>.041]=[.011,.245,.234]
    colors[np.abs(mesh[:,2])<.031]=[.987,.924,.791]
    UsdGeom.Mesh(dispenser.GetChild('surface')).CreateDisplayColorPrimvar('vertex').Set(vectors(colors))
    configure(dispenser,usd_only)
    if not usd_only:
        from pxr import PhysxSchema as X
        for ix in [1,2]:
            X.PhysxCollisionAPI.Apply(dispenser.GetChild(f'shape_{ix}')).CreateContactOffsetAttr(.0003)
    def material(path):
        m=UsdGeom.Mesh.Define(stage,path)
        m.CreateSubdivisionSchemeAttr().Set('none')
        m.CreateDoubleSidedAttr().Set(True)
        m.CreateDisplayColorPrimvar('vertex')
        m.MakeInvisible()
        return m
    pools=[material('/World/'+n+'/ENMilkDrizzle') for n in NAMES]
    stream=material('/World/'+BOTTLE+'/ENDrip')
    return dict(paper=paper,xy=v[:,:2],stain=np.zeros(len(v)),n=0,pools=pools,
                changed=[0]*4,stream=stream,visible=False)


def skin(t,cache,state):
    from ..bodies import vectors
    from ..surface import upload
    n=cache['n']
    if n<len(state.wetted):
        for x,y,dg in state.wetted[n:]:
            delta=cache['xy']-[x,y]
            radius=np.sum(np.abs(delta)**4,axis=1)**.25
            cache['stain']+=dg*np.exp(-((radius/.042)**4))
        cache['n']=len(state.wetted)
        alpha=np.minimum(1.,cache['stain']/.76)[:,None]
        cache['paper'].Set(vectors(np.array([.83,.852,.812])*(1.-alpha)+[.535,.453,.286]*alpha))
    tint=[.995,.879,.653]
    for i,track in enumerate(state.tracks):
        if cache['changed'][i]==len(track):
            continue
        cache['changed'][i]=len(track)
        from .toast_surface import milk
        film=milk(track,cache.get('depth',.032))
        if film is not None:
            mesh=cache['pools'][i]
            upload(mesh,*film[:3])
            mesh.MakeVisible()
            cache.setdefault('imbibed',[0.]*4)[i]=film[3]
    # The falling volume is rendered by charge, following its measured launch
    # position and velocity in SI coordinates, without a separate contact hull.
    if state.flights and t is not None:
        from robokitchen.english.cook.bridge.mesh import _surface
        p,r=t.k.read(BOTTLE)
        angle=np.linspace(-1.54,1.54,12)[:,None]
        theta=np.arange(20)*np.pi/10.
        sph=np.stack([np.cos(angle)*np.cos(theta),np.cos(angle)*np.sin(theta),
                      np.sin(angle)*np.ones_like(theta)],axis=2)
        vertices=[]
        faces=[]
        for packet in state.flights:
            qty=packet['ml']*1.e-6
            radius=(qty*3/(4*np.pi))**(1./3.)
            v,f=_surface(sph*radius*[.72,.72,1./.72**2])
            faces.append(f+sum(len(w) for w in vertices))
            vertices.append((v+packet['pos']-p)@r)
        v=np.vstack(vertices)
        upload(cache['stream'],v,np.vstack(faces),np.tile(tint,(len(v),1)))
        cache['stream'].MakeVisible()
        cache['visible']=True
    elif cache['visible']:
        cache['stream'].MakeInvisible()
        cache['visible']=False
    return dict(paper_oil_g=sum(state.absorbed_g),drizzle_ml=sum(state.drip),
                visual_milk_pores_ml=sum(cache.get('imbibed',[])))


def nozzle_offset(u):
    # Three lateral sweeps across the serving. All hit positions and losses
    # are computed from the actual outlet pose, velocity and paper support.
    return np.array([.017*math.sin(5.*math.pi*u),
                     .017*math.sin(1.5*math.pi*u),0.])


def drizzle(t):
    from ..plans.oven import TrayGrip
    from .fry_model import PLATE
    state=t.plan.model.finish
    if state.drained!=4:
        raise RuntimeError('paper drainage missing on one or more servings')
    g=TrayGrip(t,BOTTLE,MASS,.026)
    g.offset=np.array([[-.015,-.015,-.033],[.015,-.015,.033],[.015,.015,-.033],[-.015,.015,.033]])
    pos,r=t.k.read(BOTTLE)
    g.last=pos+g.offset@r.T
    # The native tray feedback is upright-only. Here the same bounded
    # point forces control all three orientation axes around a small bottle.
    import math
    class Inverter:
        ids=()
        def reset(self):
            g.reset()

        def record(self):
            return dict(body=BOTTLE,peak_N=g.peak,cap_N=g.cap,force_N=g.net/g.n,moment_Nm=g.torque/g.n)

        def __call__(self):
            p,r=t.k.read(BOTTLE)
            sites=p+g.offset@r.T
            v=(sites-g.last)*(60*t.k.substeps)
            g.last=sites
            force=.25*MASS*(478.*(self.target-sites)-36.*v+[0.,0.,9.81])
            strength=float(np.linalg.norm(force,axis=1).sum())
            force*=min(1.,g.cap/max(strength,1.e-9))
            g.peak=max(g.peak,min(g.cap,strength))
            g.net+=force.sum(axis=0)
            g.torque+=np.cross(sites-p,force).sum(axis=0)
            g.n+=1
            for pt,f in zip(sites,force):
                g.k.sim.apply_force_at_pos(g.k.sid,g.uid,g.carb.Float3(*f),g.carb.Float3(*pt),'Force')
    turn=Inverter()
    angle=0.
    def move(phase,dest,seconds,a=None):
        nonlocal pos,angle
        end=np.array(dest)
        a=angle if a is None else a
        n=math.ceil(seconds*20)
        for j in range(1,n+1):
            u=j/n
            q=u*u*(3.-2.*u)
            rotation=Rotation.from_rotvec([angle+(a-angle)*q,0.,0.]).as_matrix()
            turn.target=pos+(end-pos)*q+g.offset@rotation.T
            t.tick(phase,turn)
        pos,angle=end,a
    move('milk_lift',np.r_[pos[:2],1.155],1.7)
    for i,n in enumerate(NAMES):
        p=t.pos(n)
        if hasattr(t.plan,'slab'):
            from .toast_loaf import NAMES as slices
            p=(p+t.pos(slices[4+i]))*.5
        above=p+[0.,0.,.032+TIP+.024]
        move('milk_align',np.r_[above[:2],1.155],2.1)
        move('milk_lower',above,1.)
        move('milk_tip',above,2.5,math.pi)
        for j in range(80):
            if state.drip[i]>CHARGE-.03:
                break
            u=min(1.,(j+1)/50.)
            offset=nozzle_offset(u)
            move('drizzle',above+offset,.05)
            if j==19:
                t.capture('milk%02d'%i,'plate')
        if state.drip[i]<CHARGE-.05 or state.lost>.05:
            raise RuntimeError(f'missing covered drizzle {i}: {state.drip}')
        move('cap_nozzle',above+.0,2.5,0.)
        move('reset_meter',np.r_[above[:2],1.155],1.)
    move('milk_return',np.r_[PARK[:2],1.155],2.)
    move('milk_park',PARK,1.7)
    t.wait(.65,'bottle_released')
