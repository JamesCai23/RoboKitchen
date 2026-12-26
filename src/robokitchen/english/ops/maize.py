"""Tortillas from a ribbed comal. The fixture never applies force to food."""
import math
import numpy as np
from . import flap,finishes,griddle
from .shape import body,solid
from .common import hit,forces

X=-.453
Z=.932
GX=[X-.110,X,X+.110]
GY=[-1.502,-1.642]
PY=[-2.042,-1.836]
P=['CornPlateA','CornPlateB']
N=['Tortilla%d'%i for i in range(6)]
CR=['Crumb%d'%i for i in range(3)]
G='Comal'
T='SlottedBlade'
R='StoneRest'
C='LinenPad'
REST=np.array([X,-1.231,Z+.012])
WIPE=np.array([-.309,-1.207,Z+.009])
TEAL=(.035,.175,.146)


def rack(stage,name,y,dark):
    node=body(stage,name,(X,y,Z))
    griddle.deck(stage,node,np.subtract(GX,X),dark)


def engagement(row,n):
    # Measured longitudinal overlap with the blade land. End coordinates
    # follow each hinged leaf, even while it droops. No phase dependence.
    p=row['xyz_m']
    base=np.asarray(p[T])
    rel=np.asarray(p[n])-base
    if abs(rel[0])>.017 or abs(rel[1])>.1 or not .003<rel[2]<.014:
        return 0.
    d=np.asarray(row['rot'][T])[:,1]
    ends=[]
    for label,outline in zip((n,*flap.names(n)),flap.geometry(n)[0]):
        rotation=np.asarray(row['rot'][label])
        ends.extend((np.asarray(p[label])-base)@d+outline@(rotation.T@d)[:2])
    return max(0.,min(.040,max(ends))-max(-.048,min(ends)))


class Maize:
    substeps=4
    complete=True
    names=[*N,*P,*CR,G,T,R,C,'Catch',*[name for n in N for name in flap.names(n)]]
    limits=['Bounded external springs on the tool and cleaning pad, stationary grooved griddle and two fixed fluted ceramic plates.',
            'Each tortilla resolves two bending seams with force and torque limits, not arbitrary tears. Reported damage is opened seam length at 20Hz. Strength, thermal and cleaning parameters are proxy estimates without physical calibration.',
            'Grease transfer is a contact-slip proxy. Thermal states use lumped heat capacity and contact-dependent conductance.']
    def __init__(self):
        self.temp={**dict.fromkeys(N,65.),**dict.fromkeys(P,23.),G:86.,C:22.,R:23.,T:25.}
        self.soil={R:.35,T:.018,C:0.,**dict.fromkeys(N,.04)}
        self.gap=0.
        self.marked=set()
        self.last={}
    def build(self,stage):
        from pxr import UsdPhysics as U,Gf
        # Replace the legacy blunt paddle only in this task's session.
        stage.GetPrimAtPath('/World/Turner').SetActive(False)
        rack(stage,G,-1.555,True)
        for p,y in zip(P,PY):rack(stage,p,y,False)
        for i,n in enumerate(N):
            node=body(stage,n,(GX[i%3],GY[i//3],Z+.0251),.023)
            flap.sections(stage,node,(GX[i%3],GY[i//3],Z+.0251),n)
        catch=body(stage,'Catch',[-.570,-1.241,Z])
        solid(stage,catch,'sweep',(0,.049,.005),(.102,.144,.010),TEAL)
        solid(stage,catch,'pan',(0,-.057,.001),(.102,.068,.002),TEAL)
        solid(stage,catch,'stop',(0,-.091,.013),(.102,.005,.026),TEAL)
        for u in (-1,1):solid(stage,catch,'guard%d'%(u+1),(u*.050,-.034,.013),(.003,.108,.026),TEAL)
        # Debris on the counter below the front drainage lip.
        for i,n in enumerate(CR):
            node=body(stage,n,(-.570+(i-1)*griddle.CRUMB_PITCH,-1.230,Z+.0147),.0014)
            griddle.crumb(stage,node,i)
        self.crumb_masses={n:1000.*U.MassAPI(stage.GetPrimAtPath('/World/'+n)).GetMassAttr().Get() for n in CR}
        self.sheet_masses={n:1000.*sum(U.MassAPI(stage.GetPrimAtPath('/World/'+s)).GetMassAttr().Get() for s in [n,*flap.names(n)]) for n in N}
        rest=body(stage,R,REST-[0,0,.012])
        solid(stage,rest,'base',(0,.018,.004),(.124,.18,.008),TEAL)
        for i in range(9):
            solid(stage,rest,'rib%d'%i,(.013*(i-4),.006,.009),(.008,.134,.002),(.06,.217,.194))
        for i,s in enumerate((-1,1)):
            solid(stage,rest,'side%d'%i,(s*.060,.020,.011),(.004,.17,.008),TEAL)
        node=body(stage,T,REST,.16)
        # Balanced blade, bent shank and a riveted hollow grip.
        props=U.MassAPI.Apply(node)
        props.CreateCenterOfMassAttr(Gf.Vec3f(0,.031,.009))
        props.CreateDiagonalInertiaAttr(Gf.Vec3f(.00055,.000119,.00058))
        props.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        finishes.paddle(stage,node)
        cloth=body(stage,C,WIPE,.19)
        solid(stage,cloth,'terry',(0,0,0),(.097,.100,.016),(.72,.60,.40))
        for j in (-1,1):
            solid(stage,cloth,'woven%d'%(j+1),(j*.035,0,.0081),(.004,.100,.0003),(.56,.103,.045),contact=False)
        # Cloth bears against a solid stop during wiping.
        backing=body(stage,'TowelStop',WIPE-[0,0,.009])
        solid(stage,backing,'lip',(0,.055,.006),(.1,.007,.012),TEAL)

    def measure(self,t,row):
        row['griddle_revision']=griddle.REVISION
        xyz=row['xyz_m']
        dt=.05 if t.rows else 0.
        for n in N:
            for d in [G,T,*P]:
                if hit(row,n,d):
                    q=.77*(self.temp[d]-self.temp[n])*dt
                    self.temp[n]+=q/62.
                    self.temp[d]-=q/({G:1100.,T:88.}.get(d,390.))
        for n in self.temp:self.temp[n]+=(22.-self.temp[n])*dt/(270. if n==G else 165.)
        seams={}
        for n in N:
            seams.update(flap.observe(row,n))
            for name in flap.names(n):row['temperature_C'][name]=self.temp[n]
            if hit(row,T,n)>0 and n not in self.marked:
                self.marked.add(n)
                self.soil[n]-=.016
                self.soil[T]+=.016
        self.gap=max(self.gap,max(u['open_length_mm'] for u in seams.values()))
        row['flexures']=seams
        for n in [R,T]:
            v=np.subtract(xyz[n],xyz[C])
            if hit(row,C,n)>.0001:
                distance=min(.012,float(np.linalg.norm((v-self.last.get(n,v))[:2])))
                removed=self.soil[n]*(1.-math.exp(-distance/.020))
                self.soil[n]-=removed;self.soil[C]+=removed
            self.last[n]=v
        row['temperature_C'].update(self.temp)
        row['grease_g']=self.soil.copy()
        row['aliases']={G:'griddle',T:'turner',C:'cloth',P[0]:'plate_a',P[1]:'plate_b'}
        # One food identity per articulated sheet. Keep all measured poses.
        row['aliases'].update({piece:n for n in N for piece in flap.names(n)})
        row['pieces']={n:dict(kind='tortilla',source='griddle',mass_g=self.sheet_masses[n],dims_m=flap.geometry(n)[3]) for n in N}
        row['zones']={'plate_a':[.342,.12,.020],'plate_b':[.342,.12,.020],'griddle':[.35,.341,.030]}
        for name in (G,*P):xyz[row['aliases'][name]]=list(np.add(xyz[name],[0,0,.02475]))
        def count(name,hx,hy):
            return sum(abs(xyz[n][0]-xyz[name][0])<hx and abs(xyz[n][1]-xyz[name][1])<hy and abs(xyz[n][2]-Z-.02475)<.006 for n in N)
        rs=np.array(xyz[T]);rs[2]-=.0013
        collected=[n for n in CR if abs(xyz[n][0]+.570)<.047 and -1.328<xyz[n][1]<-1.268 and Z<xyz[n][2]<Z+.015 and hit(row,n,'Catch')>0]
        row['crumbs']=dict(mass_g=self.crumb_masses.copy(),inside=collected,min_m=[-.62,-1.330,Z+.002],max_m=[-.52,-1.264,Z+.026])
        row['edge_overlap_m']={n:engagement(row,n) for n in N}
        row['metrics']=dict(griddle_count=count(G,.172,.16),plate_a_count=count(P[0],.17,.060),plate_b_count=count(P[1],.17,.060),
          blade_oil_g=self.soil[T],rest_oil_g=self.soil[R],griddle_tilt_deg=math.degrees(math.acos(np.clip(row['rot'][G][2][2],-1,1))),
          largest_tear_mm=self.gap,hand_food_N=sum(v for k,v in row['contacts_Ns'].items() if 'Tortilla' in k and 'robot_' in k)/.05,wipe_N=max(hit(row,n,C) for n in [T,R])/.05,
          edge_under_mm=1000.*max(row['edge_overlap_m'].values()),
          blade_load_N=sum(hit(row,T,n) for n in N)/.05,crumbs_collected_g=sum(self.crumb_masses[n] for n in collected),
          rest_gap_mm=1000.*abs(rs[2]-Z-.010),rest_tilt_deg=math.degrees(math.acos(np.clip(row['rot'][T][2][2],-1,1))))
    def view(self,t):
        p=t.last['xyz_m'][T]
        if t.last['phase']=='reset':return [X,-1.596,.96],[.243,.012,.927],70.
        if t.last['phase']=='free_hold':return [X,-1.596,.96],[.243,.012,.927],70.
        if t.last['phase'].startswith(('slide','under','lift0')):
            return [p[0],p[1],.956],[.131,.151,.098],55.
        return [X,float(np.clip(p[1],-1.982,-1.247)),.958],[.066,.193,.56],58.
    def execute(self,t):
        def blade():
            t.grasp(T,.16,[[x,y,.009] for x in (-.026,.026) for y in (-.014,.076)],8.,1650.,69.)
        def go(label,x,y,h,duration):
            t.move(label,[x,y,Z+h],duration,np.eye(3))
        def wait(label,n=4):t.tick(label,n)
        blade()
        for i,n in enumerate(N):
            if i==5 and getattr(self,"mistake",None)=="06E":break
            x=GX[i%3];y=GY[i//3];dest=PY[i//3];tag=str(i)
            go('clear'+tag,*t.k.read(T)[0][:2],.089,.40)
            go('approach'+tag,x,y+.101,.089,.55)
            go('align'+tag,x,y+.101,griddle.ENTRY,.37)
            wait('aim'+tag)
            go('slide'+tag,x,y+.005,griddle.ENTRY,.65)
            wait('under'+tag)
            go('lift'+tag,x,y+.005,.084,.52)
            wait('support'+tag)
            go('carry'+tag,x,dest,.084,1.29)
            wait('settle'+tag)
            go('lower'+tag,x,dest,griddle.ENTRY,.48)
            wait('release'+tag)
            go('withdraw'+tag,x,dest+.103,griddle.ENTRY,.63)
            wait('free'+tag)
            if i in (0,2,5):t.mark('served_'+tag)
        # Sweep from the front lip into the bare counter collection strip.
        go('clear',x,dest+.103,.084,.4)
        go('over_edge',-.570,-1.151,.083,1.16)
        go('scrape_start',-.570,-1.151,.013,.48)
        go('scrape',-.570,-1.202,.013,.78)
        go('scrape',-.570,-1.252,.013,.78)
        wait('catch',8)
        go('lift_crumbs',-.570,-1.252,.072,.4)
        go('pad_above',WIPE[0],WIPE[1]-.027,.072,.46)
        go('pad_contact',WIPE[0],WIPE[1]-.027,.014,.4)
        for i in range(2):
            for d in (.027,-.027):go('wash_blade',WIPE[0],WIPE[1]+d,.014,.46)
        go('dry',WIPE[0],WIPE[1],.076,.36)
        # Keep the tool elevated while the pad crosses the rest.
        tool=t.grip
        cloth=t.grasp(C,.19,[[x,y,0.] for x in (-.029,.029) for y in (-.029,.029)],9.,1110.,57.)
        class Pair:
            def __call__(self):tool();cloth()
            def report(self):return {'items':[tool.report(),cloth.report()]}
        t.grip=Pair()
        for x,y,h,d in [(WIPE[0],WIPE[1],.045,.32),(X,REST[1]-.024,.045,.52),(X,REST[1]-.024,.015,.31),
                        (X,REST[1]+.036,.015,.5),(X,REST[1]-.024,.015,.5),(X,REST[1]+.036,.015,.5),
                        (X,REST[1],.045,.3),(WIPE[0],WIPE[1],.045,.53),(WIPE[0],WIPE[1],.01,.34)]:
            m=round(d*20)
            cloth.route([x,y,Z+h],m/2,np.eye(3));wait('wash_rest',m)
        t.grip=tool
        go('park_above',X,REST[1],.076,.53)
        go('park',X,REST[1],.012,.53)
        wait('park',8)
        t.grip=None

def make(key,b,spec):
    spec['parking_m']=[.62,-.577,0.]
    return Maize()

def score(key,rows):
    checks={}
    for i,n in enumerate(N):
        x=GX[i%3];y=GY[i//3];p=P[i//3]
        stages=0
        for r in rows:
            q=r['xyz_m'][n];w=r['xyz_m'][T]
            if stages==0 and hit(r,n,G) and w[1]-q[1]>.085:stages=1
            elif stages==1 and hit(r,n,G) and abs(w[0]-q[0])<.009 and abs(w[1]-q[1])<.013 and w[2]<q[2]-.003:stages=2
            elif stages==2 and hit(r,n,T) and q[2]>Z+.048:stages=3
            elif stages==3 and hit(r,n,p):stages=4
        checks[n+'_supported_transfer']=stages==4
        checks[n+'_served']=all(math.dist(r['xyz_m'][n],[x,PY[i//3],Z+.02475])<.025 and r['rot'][n][2][2]>.95 for r in rows[-10:]) and sum(hit(r,n,p)>0 for r in rows[-10:])>=5
        checks[n+'_no_overload']=max((hit(r,n,T) for r in rows),default=0)<.095
    if rows[0].get('griddle_revision')==griddle.REVISION:
        checks['swept_extent']=all(abs(r['metrics']['edge_under_mm']-1000.*max(engagement(r,n) for n in N))<.01 for r in rows)
        checks['food_dims']=all(np.allclose(r['pieces'][n]['dims_m'],flap.geometry(n)[3]) for r in rows for n in N)
        checks['edge_entered']=all(any(engagement(r,n)>.050 and hit(r,G,n)>0 for r in rows) for n in N)
    checks['tool_only']=all(f.get('body') in (T,C) for r in rows for f in forces(r))
    checks['scraped']=all(any(hit(r,n,T)>0 for r in rows) and n in rows[-1]['crumbs']['inside'] for n in CR)
    from .measure_replay import crumb_support,grease
    checks['supported_catch']=all(crumb_support(rows,n) for n in CR)
    checks['wipe_by_slip']=grease(rows)
    checks['crumb_mass']=abs(sum(rows[-1]['crumbs']['mass_g'][n] for n in CR)-rows[-1]['metrics']['crumbs_collected_g'])<1e-5
    checks['clean']=all(rows[-1]['grease_g'][n]<.01 and any(hit(r,n,C)>0 for r in rows) for n in (R,T))
    checks['parked']=sum(hit(r,T,R)>0 and math.dist(r['xyz_m'][T],REST)<.015 for r in rows[-10:])>=7
    checks['mass_closed']=all(abs(sum(r['grease_g'].values())-.608)<1e-7 for r in rows)
    checks['no_joint_fracture']=all(flap.observe(r,n)[s]['open_length_mm']<=2 for r in rows for n in N for s in flap.names(n))
    return checks
