"""01C5. Coupled granular, thermal and fixture integrator. SI internally except g and C."""
from pathlib import Path
from .assembly import Assembly, pocket
from . import turner, oil, rim, dose
import json, math, time
import numpy as np
from math import pi, sin, cos, sqrt, exp
A=np.array
D=.05
seed=1255
base=A([1.12,-2.42,.75])
data=json.loads((Path(__file__).resolve().parents[1]/'amounts.json').read_text())['lots']
M={k:v['total_g'] for k,v in data.items()}
col=A([-.415,.364,.037])
board=A([-.202,.338,.019])
mill=A([-.388,.094,.048])
pan=A([-.025,.061,.032])
hob=A([.300,.306,.010])
rings=A([[-1,-1],[1,-1],[-1,1],[1,1]])*.054
plates=hob+np.c_[rings,np.zeros(4)]
burn=pan+np.c_[rings,np.zeros(4)]
bread=pocket.origins
rest=A([-.218,-.194,.0011])
herbs=['parsley','cumin','coriander','harissa','plain_flour','salt']
sides=['salad','tomato_salsa','cucumber','green_olives','red_onion','hummus']
cups=A([[.242,.008,.010],[.419,.027,.010],[.263,-.137,.010],[.418,-.126,.010],[*board],[.467,.150,.010]])
dip=A([[-.154,-.182,.006],[-.056,-.174,.006],[.042,-.184,.006],[.140,-.177,.006]])
oilcup=A([-.155,.238,.01])
# x-interfaces cut through the two ellipsoids. Thin central slices go to service.
edges=[A([-30,-23,-15,-7,-5,-3,-1,1,8,16,23,30])*.001,np.linspace(-.011,.011,6)]
roots=[board+[0,0,.026],board+[.075,0,.009]]
dims=[A([.030,.029,.026]),A([.011,.008,.009])]
def js(q):
    return json.dumps(q,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),allow_nan=False)
def unit(x):
    return max(0.,min(float(x),1.))
def smooth(x):
    x=unit(x)
    return x*x*(3-2*x)
def path(u,*knots):
    a=A(knots[0][1],float)
    for (t,_),(t1,p) in zip(knots,knots[1:]):
        if u<=t1:return a+(A(p)-a)*smooth((u-t)/(t1-t))
        a=A(p,float)
    return a
def limit(v,cap):
    return v*np.minimum(1.,cap/np.maximum(1e-10,np.sqrt((v*v).sum(axis=-1,keepdims=True))))
def grip(p,v,target,m,h,peak=36.,w=31.):
    # Bounded external hand force, gravity compensated only while gripping.
    f=limit((target-p)*w**2-1.9*w*v+[0,0,9.81],peak)*m
    v+=h*(f/m-[0,0,9.81])
    p+=h*v
    return f
def prep_grip(p,v,target,m,h,peak,w):
    # Same capped gravity-compensated servo for a single tip. Use scalar
    # doubles for this 3-vector, keep the vectorized multi-parcel solver.
    x,y,z=map(float,p)
    u,b,c=map(float,v)
    i,j,k=map(float,target)
    a=w*w
    d=1.9*w
    fx=(i-x)*a-d*u
    fy=(j-y)*a-d*b
    fz=(k-z)*a-d*c+9.81
    scale=min(1.,peak/max(1e-10,sqrt(fx*fx+fy*fy+fz*fz)))
    fx=fx*scale*m
    fy=fy*scale*m
    fz=fz*scale*m
    u+=h*(fx/m)
    b+=h*(fy/m)
    c+=h*(fz/m-9.81)
    v[:]=u,b,c
    p[:]=x+h*u,y+h*b,z+h*c
    return A([fx,fy,fz])

def contact(p,v,z,h,held=None):
    # Perfectly inelastic unilateral contact, sliding friction.
    # With a stationary point exactly on its current support, the normal
    # impulse cancels this substep's gravity and tangential speed is zero.
    if p[2]==z and v[0]==v[1]==v[2]==0.:
        return 9.81*h
    v[2]-=9.81*h
    p+=v*h
    j=0.
    if p[2]<=z:
        j=max(0.,-v[2])
        p[2]=z
        v[2]=max(0.,v[2])
        v[:2]*=max(0.,1-.45*j/max(1e-8,np.linalg.norm(v[:2])))
    return j
def transport(t,a,b,height=.20):
    return path(t,(0,a),(.23,[*a[:2],height]),(.72,[*b[:2],height]),(.94,b))
def spinxy(v,ang):
    x,y,z=v.T
    return np.column_stack((x*cos(ang)-y*sin(ang),x*sin(ang)+y*cos(ang),z))
class Rotor:
    """Bench counterpart of the free spindle. Inertia as authored in native.py."""
    def __init__(self):self.a=self.w=0.
    def step(self,tau,h):
        self.w+=tau*h/.00030
        self.a+=self.w*h
    def idle(self):pass

class Prep:
    def __init__(self):
        r=self.rng=np.random.default_rng(seed)
        self.liquid=6.
        self.runoff=self.absorb=0.
        self.towel=col+[0,0,.124]
        self.tv=np.zeros(3)
        self.wick=0.
        self.knife=board+[-.037,0,.088]
        self.kv=np.zeros(3)
        self.planes=[]
        self.ids=[]
        self.slices=[]
        pos=[]; grams=[];lot=[]
        # Staggered close packing. Preserve per-bean mass through breakage.
        xy=np.array([[(x+.5*(y%2))*.0116,y*.01005] for x in range(-11,11) for y in range(-11,11)])
        xy=xy[np.argsort((xy*xy).sum(1))[:208]]
        for z in range(3):
            for x,y in xy:
                pos.append(col+[x+.0056*(z%2),y+.00335*(z%2),.0055+z*.0096]+r.normal(0,.00024,3))
                grams.append(r.uniform(.55,.72))
                lot.append('canned_chickpeas')
        self.n=len(pos)
        grams=list(np.array(grams)*394/sum(grams))
        self.garnish=[]
        for b,(name,e) in enumerate(zip(['red_onion','garlic_clove'],edges)):
            self.planes.extend((b,x) for x in e[1:-1])
            q=e/e[-1]
            mass=M[name]*np.diff(q-q**3/3)*.75
            for i,(left,right) in enumerate(zip(e,e[1:])):
                mid=.5*(left+right)
                if b==0 and 3<=i<7:self.garnish.append(len(pos))
                self.slices.append((len(pos),b,left,right))
                pos.append(roots[b]+[mid,0,0])
                grams.append(mass[i])
                lot.append(name)
        self.broken=np.zeros(len(self.planes))
        self.season=[];self.dose_r=[]
        for k,name in enumerate(herbs):
            q=32 if k in (0,4) else 12
            self.season.append(A(dose.specs[k+1][0]))
            points,radius=dose.seed_pos(k,q,r)
            self.dose_r.append(radius)
            for point in points:
                pos.append(point)
                grams.append(M[name]/q)
                lot.append(name)
        self.lot=np.array(lot)
        self.m=np.array(grams)
        self.P=np.array(pos);self.V=np.zeros_like(self.P)
        self.start=self.P.copy()
        self.core=np.ones(len(pos),bool);self.core[self.garnish]=False
        self.intact=np.isin(self.lot,['canned_chickpeas','garlic_clove','red_onion','parsley'])
        self.frac=np.zeros(len(pos))
        self.work=np.zeros(len(pos))
        # Colander, blade clearance and processor annular volume.
        n=len(pos)
        self.th=r.uniform(0,2*pi,n)
        self.rad=np.sqrt(r.uniform(.022**2,.088**2,n))
        self.phi=r.uniform(0,2*pi,n)
        self.height=r.uniform(.006,.043,n)
        self.sweep=0.
        self.angle=self.omega=self.motor=self.load=self.crush=0.
        self.press=np.zeros(4)
        self.palm_work=np.zeros((12,4))
        self.oil_touch=np.zeros((12,4))
        self.comp=np.zeros(4)
        self.groups=None
        self.pats=None
        self.off=None
        self.cut_j=0.
        self.cut_normal=0.
        self.g=self.m[self.garnish].copy()
        self.motions=[(['red_onion','garlic_clove'],12.8,1.8),(['canned_chickpeas'],14.7,2.)]+[([n],16.8+i*1.04,1.02) for i,n in enumerate(herbs)]
        self.feed=[]
        for names,t,dt in self.motions:
            ii=np.flatnonzero(np.isin(self.lot,names)&self.core)
            self.feed.append((ii,t,dt))
        self.measures=[dose.Measure(j,self,ii,t) for j,(ii,t,d) in enumerate(self.feed[1:])]
        self.group_mass=np.zeros(4)
    def tools(self,t,h):
        self.cut_normal=0.
        flow=self.liquid*1.45 if t<1.6 else 0.
        self.liquid-=flow*h;self.runoff+=flow*h
        target=path(t,(0,self.towel.copy() if t==0 else col+[0,0,.124]),(1.55,col+[0,0,.124]),(2.08,col+[0,0,.010]),(2.58,col+[0,0,.015]),(2.87,col+[0,0,.07]),(3.14,col+[0,0,.014]),(3.6,col+[0,0,.013]),(3.99,col+[0,0,.135]),(4.95,A([-.401,.515,.133])),(5.55,A([-.401,.515,.004])))
        if t<5.9:
            f=prep_grip(self.towel,self.tv,target,.032,h,245,56)
            if np.linalg.norm((self.towel-col)[:2])<.054 and self.towel[2]<=col[2]+.03:
                self.wick=max(0,-f[2]+.032*9.81)
                self.towel[2]=col[2]+.03;self.tv[2]=max(0,self.tv[2])
                water=self.liquid*(1-exp(-self.wick*h*1.18))
                self.absorb+=water;self.liquid-=water
            else:self.wick=0.
            self.force('paper',self.towel,f,self.tv,h)
        if t<12.8:
            u=(t-4.3)/.53
            k=max(0,min(len(self.planes)-1,math.floor(u)))
            b,x=self.planes[k]
            center=roots[b]+[x,0,0];center[2]=board[2]
            dest=center+[0,0,path(u-k,(0,.083),(.30,.083),(.57,-.024),(.75,-.027),(1.,.083)).item()]
            if u>=len(self.planes):dest=path(t,(11.72,center+[0,0,.083]),(12.22,[-.071,.366,.09]),(12.62,[-.071,.366,.001]))
            before=self.knife.copy()
            f=prep_grip(self.knife,self.kv,dest,.156,h,240,63)
            high=dims[b][2]*(1+sqrt(max(0.,1-(x/dims[b][0])**2)))
            if abs(self.knife[0]-center[0])<.0016 and 0<=u<len(self.planes) and self.knife[2]<board[2]+high and self.kv[2]<0:
                fn=5.2 if b==0 else 2.7
                self.cut_normal=fn
                self.kv[2]+=fn/.156*h
                self.knife[2]+=fn/.156*h*h
                work=max(0.,before[2]-max(board[2],self.knife[2]))*fn
                self.cut_j+=work;self.broken[k]+=work
            if self.knife[2]<=board[2]:
                self.impact+=max(0,-self.kv[2])*.156
                self.knife[2]=board[2];self.kv[2]=max(0.,self.kv[2])
            self.force('knife',self.knife,f,self.kv,h)
        if 4<t<12.8:
            for i,b,l,r in self.slices:
                cuts=[self.broken[j] for j,(bb,x) in enumerate(self.planes) if bb==b and (x==l or x==r)]
                if min(cuts)>.022:
                    # Lateral wedge separation under the passed edge.
                    dst=self.start[i]+[.23*(l+r)*.5,.0015*sin(i*4),0.]
                    grip(self.P[i],self.V[i],dst,self.m[i]*.001,h,28.,32.)
        self.flow=flow
    def tip(self,t,h):
        for cup in self.measures:cup.advance(self,t,h)
        # Carry only the opened allium slices by hand.
        for j,(ii,start,dur) in enumerate(self.feed[:1]):
            u=(t-start)/dur
            if u<0 or u>1.08:continue
            if j==0 and min(self.broken)<.022:continue

            p=self.P[ii];v=self.V[ii]
            a=self.start[ii]
            dx=a-a.mean(0)
            b=mill+np.column_stack((self.rad[ii]*np.cos(self.th[ii]),self.rad[ii]*np.sin(self.th[ii]),self.height[ii]))
            lift=a.copy();lift[:,2]+=.201
            level=b.copy();level[:,2]=.218+dx[:,2]-.25*dx[:,0]
            q=path(u,(0,a),(.29,lift),(.57,level))
            mask=u<.765+.048*np.sin(self.phi[ii])
            if mask.any():
                v0=v[mask].copy();p0=p[mask].copy()
                f=grip(p0,v0,q[mask],self.m[ii[mask],None]/1000,h,75.,57.)
                self.force('dose'+str(j),p0.mean(0),f.sum(0),v0.mean(0),h)
                p[mask]=p0;v[mask]=v0
            free=~mask
            if free.any():
                v[free,2]-=h*9.81;p[free]+=h*v[free]
                hit=free&(p[:,2]<b[:,2])
                self.impact+=float(np.sum(np.maximum(0,-v[hit,2])*self.m[ii[hit]]*.001))
                v[hit]*=[.35,.35,0];p[hit,2]=b[hit,2]
            self.P[ii]=p;self.V[ii]=v
    def pulse(self,t,h,rotor):
        if getattr(self,'circulation',None) is None:
            from .accel import Circulation
            self.circulation=Circulation(self,mill)
        if not self.circulation.transferred():raise RuntimeError("incomplete transfer into processor")
        on=any(l<=t<l+1.63 for l in (23.6,25.65,27.70,29.75))
        drive=min(.46,max(0.,(105.-rotor.w)*.011)) if on else 0.
        drag=min(max(0,rotor.w*.00030/h),.0017*rotor.w+self.load)
        rotor.step(drive-drag,h)
        self.angle=rotor.a;self.omega=rotor.w;self.motor=drive
        if rotor.w<.15:
            self.load=0.;return
        self.sweep+=h*rotor.w
        self.load=self.circulation.solve(self,h)
        self.crush+=self.load*rotor.w*h
        # Move the sign to the constant divisor. Keep the rounded division
        # and NumPy exponential in every feedback substep.
        np.divide(self.work,self.circulation.negative_scale,out=self.frac)
        np.exp(self.frac,out=self.frac)
        np.subtract(1.,self.frac,out=self.frac)
    def portion(self):
        # Partition actual recirculated bed by azimuth. Preserve material addresses.
        ids=np.where(self.core)[0]
        d=self.P[ids]-mill
        self.groups=np.full(len(self.m),-1)
        for g,ii in enumerate(np.array_split(ids[np.argsort(np.arctan2(d[:,1],d[:,0]))],4)):
            self.groups[ii]=g
        self.packing=np.zeros_like(self.P)
        for g in range(4):
            ii=np.flatnonzero(self.groups==g)
            self.group_mass[g]=self.m[ii].sum()+self.liquid*self.m[ii][self.lot[ii]=='canned_chickpeas'].sum()/394
            # Uniform volume quadrature for a yielding, confined grain bed.
            # Vertical rank and azimuth inherited from the scoop.
            for j,ix in enumerate(np.array_split(ii[np.argsort(self.P[ii,2])],3)):
                n=len(ix)
                a=np.arange(n)*2.399963+j*1.56+g
                rr=.042*np.sqrt((np.arange(n)+.4)/n)*(self.group_mass[g]/125)**.5
                xy=np.c_[rr*np.cos(a),rr*np.sin(a)]
                order=np.argsort(np.arctan2(*(self.P[ix,:2]-mill[:2]).T[::-1]))
                self.packing[ix[order],:2]=xy[np.argsort(np.arctan2(xy[:,1],xy[:,0]))]
                self.packing[ix,2]=(j-1)*.007
            self.packing[ii]+=self.rng.normal(0,[.0011,.0011,.00065],(len(ii),3))
            self.packing[ii]-=np.average(self.packing[ii],0,weights=self.m[ii])
        self.scooped=self.P.copy()
        self.released_beds=set()
        # Relative coordinates, parcel masses and guide path knots are
        # fixed by this actual scoop. Never cache a grip force or motion.
        self.portions=[]
        for g in range(4):
            ii=np.flatnonzero(self.groups==g)
            m=self.m[ii,None]*.001
            initial=self.scooped[ii]
            rel=initial-np.average(initial,axis=0,weights=m[:,0])
            dest=plates[g]+[0,0,.0115]
            mound=dest+(.73*rel+[0,0,.022])
            high=mill+[0,0,.183]+rel*.77
            knots=np.stack((initial,high,mound+[0,0,.13],mound))
            assert ii.dtype==np.int64 and self.P.dtype==self.V.dtype==m.dtype==knots.dtype==np.float64
            self.portions.append((ii,m,knots,dest+self.packing[ii],
                                  np.empty(len(ii)),np.empty(len(ii)),np.empty((3,3))))
    def form(self,t,h):
        if self.groups is None:
            if self.frac[self.core].mean()<.60 or min(self.broken)<.022:raise RuntimeError('insufficient cutting or rotor contact')
            self.portion()
        for g in range(4):
            u=t-32-1.72*g
            if u<0:continue
            if u>1.72:
                self.released_beds.add(g)
                continue
            from .accel import palm_step
            times=(0.,.36,.89,1.14)
            span=0
            while span<3 and u>times[span+1]:span+=1
            blend=0. if span==3 else smooth((u-times[span])/(times[span+1]-times[span]))
            # Opposed palms. Yield above ~1 kPa with moisture-dependent bonding.
            pressure=22.*smooth((u-1.07)/.16)*smooth((1.68-u)/.15)
            self.press[g]=pressure
            self.comp[g]+=h*max(0.,pressure-5.)*.92*(1-self.comp[g])
            m,z,vz,loads=palm_step(self,self.portions[g],span,blend,self.comp[g],h,plates[g,2]+.003)
            # Dissipation at the opposed palms. Use the actual relative
            # closing velocity along z, excluding bulk transport.
            if pressure>5.:
                upper=z>=np.average(z,weights=m[:,0])
                if upper.any() and not upper.all():
                    closing=(np.average(vz[~upper],weights=m[~upper,0])-
                             np.average(vz[upper],weights=m[upper,0]))
                    self.palm_work[self.sub,g]+=pressure*h*max(0.,closing)
            self.force('palms'+str(g),*loads,h)
    def bind(self):
        self.pats=np.array([np.average(self.P[self.groups==g],axis=0,weights=self.m[self.groups==g]) for g in range(4)])
        self.velocity=np.array([np.average(self.V[self.groups==g],axis=0,weights=self.m[self.groups==g]) for g in range(4)])
        self.off=self.P-self.pats[self.groups]
        self.half_width=.045*np.sqrt(self.group_mass/125)+.004
        self.bond=self.comp*np.array([np.average(self.frac[self.groups==g],weights=self.m[self.groups==g]) for g in range(4)])*exp(-self.liquid*.3)

class Recipe(Prep,Assembly):
    def __init__(self,failed=False,rotor=None):
        super().__init__()
        self.rotor=rotor or Rotor()
        self.failed=failed
        self.tick=0
        self.turn=np.zeros(4);self.rate=np.zeros(4)
        self.height_pat=pocket.thickness/2
        self.world_origin=base
        self.setup_pockets()
        self.film=0.
        self.fat=np.zeros((4,2))
        self.T=np.full((4,3),22.)
        self.wet=np.full((4,2),3.05)
        self.migration=np.zeros((4,2))
        self.flux=np.zeros((4,2))
        self.vapour=np.zeros((4,2))
        self.evap=np.zeros((4,2))
        self.brown=np.zeros((4,2))
        self.dwell=np.zeros((4,2))
        self.normal=np.zeros(4)
        self.contact_face=np.zeros((4,2))
        self.panT=self.oilT=22.
        self.power=0.;self.steam=0.
        self.nozzle=oilcup+[0,0,.024];self.nv=np.zeros(3)
        oil.init(self)
        self.pitch=self.pitch_v=0.
        self.active_tool=-1
        rim.init(self)
        self.wedge_N=np.zeros(4)
        self.wedge_max=np.zeros(4)
        self.loaded_max=np.zeros(4)
        self.wedge_gap=[None]*4
        self.patch=[None]*4
        self.wedge_ticks=np.zeros(4)
        self.wedge_J=np.zeros(4)
        self.was_wedge=np.zeros(4,bool)
        self.warp=np.zeros(4)
        self.lip=np.full(4,.001)
        self.lv=np.zeros(4)
        self.breadT=np.full(4,22.)
        self.toast=np.zeros(4);self.bread_loss=np.zeros(4)
        self.toaster=22.
        self.fill=np.zeros(4,dtype=bool)
        self.served=np.zeros((6,4),bool)
        self.spos=np.tile(cups[:,None,:],(1,4,1))+np.c_[rings*.37,np.zeros(4)]
        self.spos[:,:,2]+=A([.017,.013,.011,.010,0,.010])[:,None]
        self.spos[1,:,2]=cups[1,2]+pocket.down[1]
        self.spos[5,:,:2]=cups[5,:2]+rings*.341
        self.spos[4]=self.P[self.garnish]
        self.sorig=self.spos.copy()
        self.sv=np.zeros_like(self.spos)
        self.smear_work=np.zeros(4)
        self.smear_path=np.zeros(4)
        self.swipe=A([.41,2.55,-.61,1.53])
        self.side_T=np.full((6,4),22.)
        self.side_mass=np.vstack([np.full(4,M[k]/4) if k!='red_onion' else self.g for k in sides])
        self.spade=rest.copy()
        self.handle_angle=-pi/2
        self.spv=np.zeros(3)
        self.loads={}
        self.ext_j={}
        self.flow=self.impact=self.grind=self.scrape=self.contact_load=0.
        self.flex_J=self.rub_J=0.
        self.support=['loose']*4
        self.started=time.perf_counter()
        self.grip_on=np.zeros(4,bool)
        self.peak_speed=np.zeros(4)
    def force(self,name,pos,f,v,h):
        raw=np.linalg.norm(f)
        self.ext_j[name]=self.ext_j.get(name,0.)+float(np.dot(f,v))*h
        if name not in self.loads or raw>self.loads[name][0]:
            self.loads[name]=[raw,np.array(pos),np.array(f)]
    def thermal(self,t,h):
        if getattr(self,'heat_solver',None) is None:
            from .accel import Thermal
            self.heat_solver=Thermal(self,data['pitta']['body_masses_g'])
        self.heat_solver.advance(self,t,h)
    def moves(self,t,h):
        self.contact_face.fill(0.)
        self.normal.fill(0.)
        self.grip_on.fill(False)
        self.wedge_N.fill(0.)
        self.wedge_gap=[None]*4
        self.patch=[None]*4
        tool=rest
        pitch=0.
        yaw=-pi/2
        which=-1
        # Turn one at a time, stagger the two timed faces by the same interval.
        for g in range(4):
            s=t-108-2.4*g
            if 179.58<=s<181.98 or 361.58<=s<363.98:
                which=g
                remove=s>300
                u=s-(362 if remove else 180)
                a=burn[g]
                b=plates[g] if remove else a
                sign=1 if g<2 else -1
                tool,pitch=turner.approach(u,a,b,sign,path)
                yaw=0. if sign==1 else pi
        self.active_tool=which
        if which<0:
            # Lift the parked head clear before travelling, likewise on return.
            for onset in (288.,470.):
                age=t-onset
                if -.60<=age<-.42:tool=path(age,(-.6,rest),(-.45,rest+[0,0,.16]))
                if 9.18<=age<9.67:tool=path(age,(9.18,rest+[0,0,.175]),(9.49,rest+[0,0,.175]),(9.64,rest))
        if which>=0 or np.linalg.norm(self.spade-tool)>.00001 or np.linalg.norm(self.spv)>.0001 or abs(self.pitch)>.00001:
            self.handle_angle+=float(np.clip(yaw-self.handle_angle,-17*h,17*h))
            turner.pitch_servo(self,pitch,h)
            f=grip(self.spade,self.spv,tool,.104,h,90.,51.)
            rim.project(self,h,pan,hob)
            self.force('slotted_turner',self.spade,f,self.spv,h)
        for g in range(4):
            s=t-108-2.4*g
            m=(self.group_mass[g]-self.evap[g].sum()+self.fat[g].sum())*.001
            p=self.pats[g];v=self.velocity[g]
            z=0.;goal=None;hand='hand'
            angle=self.turn[g]
            rolling=which==g and (180<=s<181.78 or 362<=s<363.78)
            if -2<=s<-.02 or rolling:
                a=plates[g]+[0,0,self.height_pat]
                b=burn[g]+[0,0,self.height_pat]
            if -2<=s<-.02:
                goal=transport((s+2)/2,a,b,.193)
            elif rolling:
                remove=s>300
                u=s-(362 if remove else 180)
                hand='turner'
                start=0. if (self.failed or not remove) else -pi
                delta=pi if (remove or not self.failed) else 0.
                # Fingers guide the roll only after taking up the weight.
                if self.wedge_ticks[g]>.02 and .42<=u<1.62 and (self.was_wedge[g] or abs(self.rate[g])>.001):
                    q=start-delta*smooth((u-.46)/.64)
                    torque=float(np.clip(.38*(q-angle)-.013*self.rate[g],-.078,.078))
                    self.rate[g]+=h*torque/(m*.00061)
                    self.turn[g]+=h*self.rate[g]
                    self.force('thumb_Nm'+str(g),p,A([torque,0,0]),A([self.rate[g],0,0]),h)
                else:self.rate[g]*=exp(-40*h)
                # The fixture supplies lateral force and a slight downward preload.
                # Only the normal reaction from the slotted head can lift the food.
                goal=(b+(a-b)*smooth((u-.70)/.45) if remove else b).copy()
                if .48<u<1.28:goal[:2]=self.spade[:2]-[0.,(turner.reach if g<2 else -turner.reach)]+.026*self.spv[:2]
                goal[2]=p[2]
            service_age=t-480-g*8.5
            self.fill[g]=False
            if 1.89<=service_age<4.14 and self.lip[g]>.039:
                dst=bread[g]+[*pocket.seat[g],pocket.floor+pocket.bed+self.height_pat]
                old_y=p[1]-bread[g,1]
                a=plates[g]+[0,0,self.height_pat]
                u=service_age
                front=bread[g]+[pocket.seat[g,0],-.151,.027]
                goal=path(u,(1.89,a),(2.39,a+[0,0,.199]),(3.08,front+[0,0,.172]),(3.49,front),(3.98,dst))
                hand='insert'
            if goal is not None:
                self.grip_on[g]=True
                if hand=='turner':
                    f=limit((goal-p)*58**2-110*v,48.)*m
                    f[2]=-m*max(0.,min(16.,4.+4.*v[2]))
                    v+=h*(f/m-[0.,0.,9.81])
                    p+=v*h
                    level=b[2]-self.height_pat
                    if remove and u>1.1:level=a[2]-self.height_pat
                    turner.support(self,g,h,m,level)
                    if self.wedge_N[g]>0.:
                        for k,gap in enumerate(self.guide_gap):
                            if gap is not None and (self.guide_loaded[k] is None or gap<self.guide_loaded[k]):
                                self.guide_loaded[k]=gap
                    if level>hob[2]+.001 and self.normal[g]>0 and abs(cos(self.turn[g]))>.98:
                        self.contact_face[g,int(cos(self.turn[g])<0)]=1.
                else:f=grip(p,v,goal,m,h,86.,58.)
                self.force(hand+str(g),p,f,v,h)
                if hand=='insert':self.guide(g,old_y,m,h)
                self.support[g]=hand if hand!='turner' or self.wedge_N[g]>0 else ('guided' if self.normal[g]>0 else 'air')
                self.bond[g]-=h*max(0,np.linalg.norm(f)-8.2*self.bond[g])*.15
                self.peak_speed[g]=max(self.peak_speed[g],np.linalg.norm(v))
            else:
                name='table'
                if np.linalg.norm(p[:2]-pan[:2])<.137:
                    z=pan[2];name='oil'
                elif np.linalg.norm(p[:2]-hob[:2])<.14:
                    z=hob[2];name='plate'
                half=self.height_pat*abs(cos(angle))+self.half_width[g]*abs(sin(angle))
                if self.entry[g]:
                    inside,bottom,half=self.in_bread(g)
                    if inside:
                        z=bread[g,2]+bottom;name='pocket'
                previous=self.support[g]
                moved=self.entry[g] and (v[0]!=0. or v[1]!=0.)
                j=contact(p,v,z+half,h)
                # A gentle landing can be below the hard-tool threshold.
                # Keep its dynamic impulse, excluding static support and
                # any part already assigned to the impact resonator.
                if j>9.81*h+1.e-8 and name=='oil' and previous!='oil' and self.film>0:
                    self.oil_touch[self.sub,g]=m*min(.025,max(0.,j-9.81*h))
                self.normal[g]=j*m/h
                self.impact+=max(0,j-9.81*h-.025)*m
                self.support[g]=name if j>0 else 'air'
                if j>0 and name=='oil' and abs(cos(angle))>.98:
                    self.contact_face[g,int(cos(angle)<0)]=1.
                self.rate[g]*=exp(-h*40)
                # The lip footprint depends on XY and roll, which a
                # sliding contact may change. Re-query after displacement.
                if self.entry[g]:
                    if moved:inside,bottom,half=self.in_bread(g)
                    self.supported(g,inside,bottom,half)
    def service(self,t,h):
        for g in range(4):
            u=t-480-g*8.5
            if u<0:continue
            if u>8.5 and not self.entry[g]:continue
            F=3.4*smooth(u/.43)*smooth((7.94-u)/.42)
            # Bread lips are a damped compliant pair. The inserted stack props them apart.
            self.pinch[g]=F
            self.side_held[:,g]=False
            if self.entry[g] and abs(self.pats[g,2]-bread[g,2]-self.height_pat-pocket.floor-pocket.bed)<.002:
                self.rub_J+=.3*self.group_mass[g]*.00981*np.linalg.norm(self.velocity[g,:2])*h
            if (u-6.86)/.88>=.97 and self.rest_contacts(g,h,dip[g]):
                self.close_lid(g,h,F)
                self.propagate(g)
                continue
            for k,begin in enumerate([.55,4.16,5.06,5.96,6.86,-1.55]):
                v=(u-begin)/(1.31 if k==0 else .88)
                if k==5:v=u/1.35
                if v<0:continue
                p=self.spos[k,g];vel=self.sv[k,g];m=self.side_mass[k,g]*.001
                if v<.97 and (k==5 or self.lip[g]>.042):
                    # Only a held side needs a target. A released side
                    # still queries its actual bearing in settle() below.
                    xy=dip[g,:2] if k==5 else bread[g,:2]+pocket.aim(g,k)
                    floor_z,_=self.bearing(g,k,xy,dip[g])
                    dst=A([*xy,floor_z+pocket.down[k]+.0015])
                    self.side_held[k,g]=True
                    if k==5:
                        # Draw the soft paste across the bearing face while
                        # applying a bounded preload. Resistive work leaves
                        # a permanent furrow in the same measured portion.
                        unit_dir=A([cos(self.swipe[g]),sin(self.swipe[g]),0.])
                        start=dst-.012*unit_dir
                        q=path(v,(0,self.sorig[k,g]),(.21,self.sorig[k,g]+[0,0,.173]),
                             (.51,start+[0,0,.166]),(.70,start-[0,0,.0034]),
                             (.89,dst-[0,0,.0034]),(.96,dst-[0,0,.0016]))
                    else:
                        front=dst+[0,-.120 if k==0 else -.077,.004]
                        q=path(v,(0,self.sorig[k,g]),(.2,self.sorig[k,g]+[0,0,.183]),(.52,front+[0,0,.152]),(.71,front),(.91,dst))
                    f=grip(p,vel,q,m,h,116.,59.)
                    if k==5 and p[2]<=floor_z+pocket.down[k]:
                        normal=m*max(0.,-vel[2])/h
                        if self.side_support[k,g]==0:self.impact+=normal*h
                        self.side_support[k,g]=normal
                        self.side_gap[k,g]=0.
                        self.parent[k][g]='dish'
                        p[2]=floor_z+pocket.down[k]
                        vel[2]=max(0.,vel[2])
                        travel=np.linalg.norm(vel[:2])*h
                        work=.37*normal*travel
                        self.smear_work[g]+=work
                        self.smear_path[g]+=travel
                        self.rub_J+=work
                        # Tangential traction balanced by the holding hand.
                        f[:2]+=.37*normal*vel[:2]/max(1.e-6,np.linalg.norm(vel[:2]))
                    self.force(sides[k]+str(g),p,f,vel,h)
                    if k!=5 and abs(p[2]-dst[2])<.004 and p[1]>bread[g,1]-.082:
                        self.rub_J+=.24*m*9.81*np.linalg.norm(vel[:2])*h
                else:
                    self.settle(g,k,p,vel,m,h,dip[g])
            self.close_lid(g,h,F)
            self.propagate(g)
    def step(self,defer_idle=False):
        t=self.tick*D
        self.palm_work.fill(0.)
        self.oil_touch.fill(0.)
        self.lid_hit.fill(0.)
        rim.reset(self)
        self.loads={};self.oil_out=self.flow=self.impact=self.scrape=self.rub_J=self.flex_J=0.
        for cup in self.measures:cup.rate=cup.rub=0.
        if t<39 or 39<=t<43 or 478.9<t<480 or 479.9<=t<516 or any(-2.1<t-108-g*2.4<.2 or 179.34<t-108-g*2.4<182.85 or 361.34<t-108-g*2.4<364.85 for g in range(4)):
            n=12
        else:n=1
        h=D/n;self.nsub=n
        for a in range(n):
            self.sub=a
            now=t+a*h
            if now<13:self.tools(now,h)
            if 12.7<=now<24.4:self.tip(now,h)
            if 23.5<=now<32:self.pulse(now,h,self.rotor)
            if 32<=now<39:self.form(now,h)
            if now>=39 and self.pats is None:self.bind()
            if 39<=now<42.65:oil.pour(self,now,h,M['sunflower_oil'],path,grip,D)
            if 12.7<=now<13.:
                self.spos[4]=self.P[self.garnish]
                self.sorig[4]=self.spos[4]
            if 106<=now<516:
                if n>1:self.moves(now,h)
                if now>=480:self.service(now,h)
            if now>=42:self.thermal(now,h)
        if not defer_idle and not 23.5<=t<32:self.rotor.idle()
        self.tick+=1
    def fracture_stats(self):
        # Same linear interpolation as the 0,50,100 percentile query.
        x=self.frac[self.core]
        i=len(x)//2
        x.partition((i-1,i))
        median=x[i] if len(x)%2 else x[i]-(x[i]-x[i-1])*.5
        return A([x.min(),median,x.max()])
    def state(self):
        return dict(palm_work_J=self.palm_work.tolist() if self.palm_work.any() else None,
            oil_touch_Ns=self.oil_touch.tolist() if self.oil_touch.any() else None,
            doses=[c.state() for c in self.measures] if self.tick<=490 else None,tick=self.tick,t=self.tick*D,nsub=getattr(self,'nsub',0),liquid_g=self.liquid,runoff_g=self.runoff,paper_g=self.absorb,wick_N=self.wick,knife=self.knife,cut_N=self.cut_normal,cut_J=self.broken,rad_s=self.omega,blade_Nm=[self.motor,self.load],grind_J=self.crush,fracture=self.fracture_stats(),pressure_N=self.press,packed=self.comp,grams=self.group_mass,cohesion=getattr(self,'bond',None),p=self.pats,v=getattr(self,'velocity',None),radians=self.turn,support=self.support,N=self.normal,contact=self.contact_face,seconds=self.dwell,pan_C=self.panT,oil_C=self.oilT,power_W=self.power,temp_C=self.T,steam_gps=self.steam,steam_face_gps=self.vapour,migrated_g=self.migration,oil_flux_W=self.flux,assembly=self.observations() if self.tick>=9600 else None,water_g=self.wet,evap_g=self.evap,brown=self.brown,film_g=self.film,uptake_g=self.fat,toast_C=self.breadT,side_C=self.side_T,toast=self.toast,gap_m=self.lip,inside=self.fill,sides=self.served,loads=self.loads,impulse_Ns=self.impact,scrape_m=self.scrape,flow_gps=self.flow,flex_J=self.flex_J,rub_J=self.rub_J,blade_m=self.spade,
            blade=dict(vessels=rim.observe(self),pitch_rad=self.pitch,yaw_rad=self.handle_angle,normal_N=self.wedge_N,
                peak_N=self.wedge_max,contact_s=self.wedge_ticks,work_J=self.wedge_J,
                gap_m=self.wedge_gap,patch_blade_m=self.patch,max_loaded_gap_m=self.loaded_max,opposed_N=-self.wedge_N),
            jug=dict(tilt_rad=self.tilt,rate=self.tilt_speed,lip_m=self.exit,first=self.oil_first,
                held_g=(1-self.emitted/oil.count)*M['sunflower_oil'],
                airborne_g=(self.emitted-self.poured.sum())/oil.count*M['sunflower_oil'],
                landed_g=self.poured.mean()*M['sunflower_oil'],leaving_gps=self.oil_out))
    def result(self):
        food=self.group_mass-self.evap.sum(1)+self.fat.sum(1)
        by_id={k:[self.m[(self.groups==g)&(self.lot==k)].sum() for g in range(4)] for k in set(self.lot)}
        by_id['canned_chickpeas']=[a*(1+self.liquid/394.) for a in by_id['canned_chickpeas']]
        total=sum(M.values())
        residues=self.film+self.runoff+self.absorb+self.bread_loss.sum()+self.evap.sum()
        servings=food+np.array(data['pitta']['body_masses_g'])-self.bread_loss+(self.side_mass*self.served).sum(0)
        return dict(last=self.state(),work_J=self.ext_j,mix_by_id=by_id,topping_g=self.side_mass*self.served,servings_including_hummus_g=servings,bread_loss=self.bread_loss,accounted_loss_and_residue_g=residues,issue_g=total,unassigned_g=total-residues-servings.sum(),two_sides=(self.dwell.min(1)>=180)&(self.brown.min(1)>.27),speed=self.peak_speed,wall_s=time.perf_counter()-self.started)
END=10320
def make(failed=False,rotor=None):
    return Recipe(failed,rotor)
