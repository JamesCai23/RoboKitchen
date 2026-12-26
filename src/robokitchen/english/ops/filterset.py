"""Clogged mesh, detached scrub and hydraulic retest in the actual 02 basin."""
from .motion import *
from .faucet import Rinse
J='RinseJug'; B='BristleBrush'; F='Funnel'; D='FilterDisk'; E='RackResident'; W='WastePot'
Z=.890
P={J:np.array([-.735,-1.478,Z]),F:np.array([-.904,-2.221,Z]),E:np.array([-1.252,-2.236,Z]),B:np.array([-.776,-2.452,Z]),W:np.array([-1.105,-2.445,Z])}
M={J:.128,B:.098,F:.144,D:.037,E:.153}
def seated(p):return p+[0,0,.054]
class Action:
    names=[*P,D]
    complete=True
    limits=['Force-assisted removable filter and jug. Retained pulp and soil mass change with tangential bristle work and observed flow. Water through the filter has negligible residence time. Pore-scale flow and spray are unresolved.']
    def __init__(self,key,b,spec):
        self.flow=Rinse(b.plan['water'])
        self.res=.345;self.pulp=.72;self.waste=0.;self.lost=0.;self.rinse=0.;self.jug=0.;self.last=None
        self.tip=np.array(b.tap)
        self.caught=0.
        spec['parking_m']=[.21,-1.765,0.]
    def build(self,s):
        self.flow.build(s)
        for n,r,h,c in [(J,.045,.088,IVORY),(E,.041,.082,TEAL),(W,.083,.081,RUST)]:
            node=bowl(s,n,P[n]+[0.,0.,.001],M.get(n),r,h,c,n==W and .004 or .003,n==J)
            if n==J:
                from .graduations import paint
                paint(s,node,r,h)
        node=body(s,F,P[F]+[0.,0.,.001],M[F])
        f.lathe(s,node,'Spout',0,0,[(.029,.0),(.025,.012),(.016,.022),(.049,.056),(.049,.07),(.046,.069),(.046,.058),(.013,.022),(.022,.012),(.024,0)],BLUE,caps=False)
        for j in range(24):
            a=math.tau*j/24
            for i,(rad,h,z,w) in enumerate([(.025,.019,.0095,.006),(.035,.004,.052,.022),(.047,.018,.061,.003)]):
                solid(s,node,'seg%d_%d'%(i,j),(rad*math.cos(a),rad*math.sin(a),z),(w,.265*rad,h),None,a)
        disk=body(s,D,seated(P[F])+[0.,0.,.002],M[D])
        f.lathe(s,disk,'Collar',0,0,[(.041,0),(.044,0),(.044,.006),(.04,.006),(.041,0)],STEEL,'alloy',caps=False)
        solid(s,disk,'hull',(0,0,.003),(.043,.006),None)
        for j in range(-11,12):
            d=j*.00345
            span=2*math.sqrt(.042**2-d**2)
            for k in (0,1):
                solid(s,disk,'gauze%d_%d'%(j+11,k),(0,d,.004) if k else (d,0,.004),
                        (span,.0015,.001) if k else (.0015,span,.001),STEEL,contact=False)
        self.dirt=[]
        for i in range(17):
            a=i*2.39
            z=.007
            self.dirt.append(solid(s,disk,'pulp%d'%i,(.007*math.sqrt(i)*math.cos(a),.007*math.sqrt(i)*math.sin(a),z),
                            (.004,.002),(.54,.18,.021),contact=False))
        brush=body(s,B,P[B]+[0.,0.,.009],M[B])
        solid(s,brush,'bristles',(0,0,0),(.052,.027,.017),None)
        for i in range(12):
            for j in range(6):solid(s,brush,'toe%d_%d'%(i,j),((i-5.5)*.004,(j-2.5)*.004,0),(.00185,.017),IVORY,contact=False)
        f.bevel(s,brush,'Beech',(0,0,.013),(.064,.036,.012),.012,.003,OAK,'rubber')
        solid(s,brush,'palm',(0,0,.013),(.063,.035,.012),None)
        f.lathe(s,brush,'Knob',0,0,[(.018,.018),(.012,.025),(.013,.032),(.021,.043),(.020,.053),(.012,.059),(.002,.061)],TEAL)
        solid(s,brush,'neck',(0,0,.027),(.013,.019),None)
        solid(s,brush,'grip',(0,0,.045),(.020,.018),None)
        solid(s,brush,'crown',(0,0,.057),(.012,.006),None)
        # Three separate supports, one already occupied on reset.
        for i,n in enumerate([J,F,E]):
            foot=body(s,'DryingSlot%d'%i,P[n])
            for sign in (-1,1):solid(s,foot,'guide%d'%(sign+1),(sign*.061,0,.010),(.005,.080,.018),TEAL)
    def before(self,t):
        p,R=t.k.read(J)
        fp,fr=t.k.read(F)
        screen,_=t.k.read(D)
        self.flow.capture(t.model,p,R,fp,fr,math.dist(fp+fr[:,2]*.054,screen)<.0015,self.pulp)
        self.res*=math.exp(-self.flow.dose/46.)
    def after(self,t):
        self.flow.drain(t.model,*t.k.read(J))
        if getattr(t.grip,'name',None)==J:t.grip.payload_kg=self.flow.content*.001
    def publish(self,t):
        self.flow.publish(t,J,F)
    def measure(self,t,r):
        p=r['xyz_m'];dt=.05 if t.rows else 0.
        gap=math.dist(seated(np.array(p[F])),p[D])
        force=hit(r,D,B)/.05
        travel=np.subtract(p[B],p[D])
        if self.last is not None and force>.01:
            work=min(.035,float(np.linalg.norm((travel-self.last)[:2])))*force
            loss=self.pulp*(1.-math.exp(-work/.016))
            self.pulp-=loss
            if math.dist(p[D][:2],P[W][:2])<.05:self.waste+=loss
            else:self.lost+=loss
        self.last=travel
        for j,c in enumerate(self.dirt):
            if j>=round(17*self.pulp/.72):c.MakeInvisible()
        self.jug=self.flow.content
        self.rinse=self.flow.received
        self.caught=self.flow.filtered
        flow=self.flow.test*20
        out=self.flow.pass_flow*20
        r['water_ledger']=dict(captured_ml=self.rinse,returned_ml=self.flow.returned,spilled_ml=self.flow.counter,
             jug_ml=self.jug,filtered_ml=self.caught,bypass_ml=self.flow.bypass,
             supplied_ml=t.model.supplied,drained_ml=t.model.drained,basin_ml=t.model.volume,
             airborne_ml=sum(a+b for _,a,b in t.model.air),
             error_ml=t.model.supplied-t.model.volume-t.model.spill-t.model.drained-self.jug-self.flow.counter-sum(a+b for _,a,b in t.model.air))
        r['aliases']={J:'jug',F:'funnel',D:'screen',B:'brush'}
        r['pieces']={};r['zones']={}
        r['metrics']=dict(jug_residue_g=self.res,screen_pulp_g=self.pulp,rack_load_N=contact(r,E)/.05,screen_gap_mm=gap*1000,
              brush_N=force,waste_g=self.waste,escaped_pulp_g=self.lost,rinse_ml=self.rinse,test_in_ml_s=flow,test_out_ml_s=out,passed_ml=self.caught,
              residual_ml=self.jug,jug_slot_mm=1000*math.dist(p[J],P[J]),funnel_slot_mm=1000*math.dist(p[F],P[F]),
              slot_spacing_mm=1000*min(math.dist(p[a][:2],p[b][:2]) for a,b in [(J,E),(J,F),(F,E)]),
              existing_shift_mm=1000*math.dist(p[E],P[E]))
        r['temperature_C'].update({J:18.+4.*math.exp(-self.rinse/100),F:18.+4.*math.exp(-self.caught/80),D:18.+4.*math.exp(-self.caught/90),E:22.,B:22.})
    def execute(self,t):
        grip(t,D,M[D],.023,.024,.003)
        move(t,'extract',(*P[F][:2],1.064))
        move(t,'over_waste',(*P[W][:2],1.05))
        move(t,'hold',(*P[W][:2],.995))
        t.tick('hold',6)
        hold=t.grip
        brush=grip(t,B,M[B],.016,.010,.013)
        class Pair:
            def __call__(self):hold();brush()
            def report(self):return {'items':[hold.report(),brush.report()]}
        t.grip=Pair()
        def push(tag,p,d):
            n=round(20*d)
            brush.route(p,n/2,np.eye(3));t.tick(tag,n)
        x,y=P[W][:2]
        push('lift_brush',(*P[B][:2],1.09),.58)
        push('aim_brush',(x,y,1.076),.96)
        push('press',(x,y-.015,1.003),.44)
        # Continue until measured relative sliding work removes the pulp,
        # including the final ~20 mg. Never set the residue from stroke count.
        for j in range(1 if getattr(self,"mistake",None)=="02M" else 24):
            push('scrub',(x,y+(.017 if j%2==0 else -.017),1.003),.42)
            if self.pulp<.012:break
        push('clear_brush',(x,y,1.085),.44)
        push('over_rack',(*P[B][:2],1.085),.91)
        push('park_brush',P[B]+[0.,0.,.01],.59)
        t.grip=hold
        move(t,'align',(*P[F][:2],1.07))
        move(t,'replace',seated(P[F])+[0.,0.,.001])
        t.tick('seat',8);t.grip=None;t.tick('settle',5)
        for n in (J,F):
            grip(t,n,M[n],.022,.022,.037)
            way=(*P[n][:2],.911 if n==J else .927)
            move(t,'unrack',way)
            move(t,'under_tap',(*self.tip[:2],way[2]))
            t.tick('aim',6)
            tap(t,t.fn['tap'],.83,57)
            tap(t,t.fn['tap'],0.,17)
            if n==J:
                move(t,'lower',(*self.tip[:2],.844))
                move(t,'empty',(*self.tip[:2],.842),1.24,Rotation.from_rotvec([0,2.7,0]).as_matrix())
                t.tick('drain',19)
                move(t,'upright',(*self.tip[:2],.844),1.2)
                move(t,'raise',(*self.tip[:2],way[2]))
            move(t,'return',way)
            move(t,'drain_slot',P[n]+[0,0,.0017])
            t.tick('settle',5);t.grip=None;t.tick('release',6)
    def view(self,t):
        if t.last['phase'] in ('empty','drain','upright','lower') and t.last.get('held')==J:
            origin=np.asarray(t.last['xyz_m'][J])
            return origin+[.042,0.,-.025],[.291,-.201,.227],61.
        if t.last['phase']=='free_hold':return [-.956,-1.906,.913],[.64,0.,.79],71.
        if 'scrub' in t.last['phase'] or len(t.last['held_all'])>1:return [-1.104,-2.444,.996],[.124,.12,.228],56.
        return focus(t,P[F])+[0,0,.034],[.189,-.122,.262],58.
def score(key,rows):
    m=rows[-1]['metrics']
    return dict(water=all(abs(r['water_ledger']['error_ml'])<.01 and r['water_ledger']['spilled_ml']<.1 for r in rows),
       rinse_return=rows[-1]['water_ledger']['returned_ml']>=120,
       flow=m['passed_ml']>65 and m['residual_ml']<1,brush=m['screen_pulp_g']<=.02 and m['waste_g']>.68 and any(hit(r,B,D)>.001 for r in rows),
       balance=all(abs(r['metrics']['screen_pulp_g']+r['metrics']['waste_g']+r['metrics']['escaped_pulp_g']-.72)<1e-6 for r in rows),
       strainer_seated=any(hit(r,F,D)>0 for r in rows[-8:]),resident=m['existing_shift_mm']<.004*1000)
