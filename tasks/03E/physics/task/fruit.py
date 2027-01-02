"""Elastic bridges, cohesive surface failure, the scoop, and surface heat."""
from .engine import *
from . import botany
class Fruit:
    def __init__(self,h):
        self.damage=np.zeros(11);self.fracture=np.zeros(11);self.links=np.zeros(11)
        self.seed_J=0.;self.chop=0.;self.stem_J=0.;self.bowl=False;self.freed=False
        self.scrape_max=0.;self.knife_max=0.;self.scraped=0.
        self.scrape_N=0.;self.cut_N=0.
        self.hold_steps=0;self.best_hold=0;self.seat_force=0.;self.compression=0.
        self.margin=None;self.seat_min=0.;self.support=0.
        self.T={k:np.array([18.35,18.04,17.82,17.63])if k in NAMES else np.full(4,18.2 if k in ('seed_web','hard_stem')else 22.35) for k in [*h.data,'block','waste','scale_a','scale_b']}
        self.heat={k:np.zeros(4)for k in self.T}
        self.fresh=np.zeros((12,2));self.fresh[0,0]=self.fresh[-1,1]=1.
        self.air=22.35
        self.blade_depth=np.array([np.max(surface(t,np.linspace(-pi/2,pi/2,351),1.)@direction(t))for t in THETA[1:-1]])
        self.plane=[rot(-Y*r) for r in THETA[1:-1]]
        self.radial_axes=np.array([plane[:,2] for plane in self.plane])
        self.last_depth=[None]*11
    def seam(self,h,j):
        # Material origin at the mouth of the cavity, not either wedge COM.
        frames=[(h.x[k]-h.A[k]@h.cm[k],h.A[k]@self.plane[j]) for k in NAMES[j:j+2]]
        return frames
    def alignment(self,h,j):
        (a,A),(b,D)=self.seam(h,j)
        edge=A[:,1]+D[:,1];edge/=np.linalg.norm(edge)
        normal=cross(edge,A[:,2]+D[:,2]);normal/=np.linalg.norm(normal)
        return (a+b)*.5,np.column_stack([normal,edge,cross(normal,edge)])
    def sweep(self,h,j,kp,axis):
        # Intersect the real straight edge (heel -97, toe +82 mm) with the
        # two poles in BOTH local face frames. The lagging side limits travel.
        depths=[];offset=0.;along=0.
        for centre,A in self.seam(h,j):
            if h.A['knife'][:,2]@A[:,2]<.994: return
            x,y,z=A.T@(kp-centre)
            dx,dy,dz=A.T@axis
            if dy<.97 or abs(y)>.014:return
            for pole in (-.0697,.0697):
                s=(pole-y)/dy
                if s<-.097 or s>.082:return
                offset=max(offset,abs(x+s*dx))
                along=max(along,abs(s))
                depths.append(-z-s*dz)
        if offset>.004:return
        return min(depths),max(depths),offset,along
    def emit(self,h,key,p,F,E,tone,sub=None):
        h.sound.append([h.sub if sub is None else sub,key,p,float(F),float(E),float(tone)])
    def held(self,h,k,r,p,d,Fmax,tag):
        force=cap(r*(p-h.x[k])+-d*h.v[k]+h.mass[k]*9.81*Z,Fmax)
        J=h.J[k];A=h.A[k]
        omega=2900.*mats(A.T).as_rotvec()-80.*h.w[k]
        h.load(k,force,tag,A@(J*(A.T@omega)))
        return force
    def web(self,h):
        k='scoop';b='seed_web'
        q=h.x[k]-C;u=h.v[k];d=np.linalg.norm(q[:2])
        if not self.freed:
            self.held(h,b,182.,WEB,3.7,1.36,'placenta')
            if d<.069 and abs(q[2])<.060:
                offsets=botany.scrape_edge()@h.A[k].T
                rel=offsets+h.x[k]-h.x[b]
                # Lip overlap with the compliant seed mat, not tool origin.
                radii=np.array([.031,.02604,.012])
                rho=np.linalg.norm((rel@h.A[b])/radii,axis=1)
                idx=np.argmin(rho)
                v=u+cross(h.w[k],offsets[idx])-h.v[b]
                speed=np.linalg.norm(v)
                if rho[idx]<1. and speed>.003:
                    travel=min(.00073,speed*h.dt)
                    compression=min(.010,(1.-rho[idx])*.012)
                    force=.12+compression*32.
                    resist=-force*v/speed
                    h.load(k,resist,'pith shear',cross(offsets[idx],resist))
                    h.load(b,-resist,'scoop edge')
                    J=force*travel
                    self.seed_J+=J;self.scraped+=travel
                    self.scrape_N=max(self.scrape_N,force)
                    self.emit(h,'scrape',h.x[k]+offsets[idx],force,J,618.)
                    self.heat[b][0]+=J*.46;self.heat[k][0]+=J*.54
                    h.samples.append(['web',h.sub,force,self.seed_J,compression,rel[idx]])
        if not self.freed and self.seed_J>=.0043 and d<.019 and -.045<q[2]<-.028 and h.A[k][2,2]>.82 and np.linalg.norm(h.x[b]-WEB)<.033:
            self.bowl=True;self.freed=True
        if self.bowl:
            aim=h.x[k]+h.A[k]@(.0165*Z)
            f=229.*(aim-h.x[b])+4.44*(h.v[k]-h.v[b])
            if h.A[k][2,2]<.61 or np.linalg.norm(f)>5.88 or np.linalg.norm(aim-h.x[b])>.030:
                self.bowl=False
            else:
                h.load(b,f,'scoop bearing');h.load(k,-f,'seed reaction')
                self.scrape_N=max(self.scrape_N,float(np.linalg.norm(f)))
                h.samples.append(['scoop',h.sub,np.linalg.norm(f)])
        self.seat_force=self.compression=0.
        if self.freed and not self.bowl and h.A[k][2,2]>.96:
            gap=h.x[k]-h.x[b]
            if np.linalg.norm(gap[:2])<.029 and .0<gap[2]<.025:
                self.compression=botany.overtravel(h)
                if self.compression>0:
                    n=h.A[k][:,2]
                    force=self.seat_force=min(.43,65.*self.compression)
                    h.load(k,force*n,'waste scrape');h.load(b,-force*n,'scrape reaction')
                    self.scrape_N=max(self.scrape_N,force)
                    speed=abs((u-h.v[b])@n)
                    if speed>.004:
                        self.emit(h,'scrape',h.x[k],force,force*speed*h.dt,429.)
        self.scrape_max=max(self.scrape_max,self.scrape_N)

    def post_web(self,h,support):
        self.support=support
        if h.focus=='scoop':
            clear=botany.shank_margin(h)
            self.margin=clear if self.margin is None else min(clear,self.margin)
            h.samples.append(['shank_lower_bound_m',h.sub,clear])
        if h.focus!='discard':return
        b='seed_web'
        dp=h.x[b]-W
        inside=np.linalg.norm(dp[:2])<.057 and .005<dp[2]<.067
        grams=1000*h.mass[b] if inside and self.freed and not self.bowl and support>0 else 0.
        self.seat_min=self.seat_force if h.sub==0 else min(self.seat_min,self.seat_force)
        self.hold_steps=(self.hold_steps+1 if grams>=8 and self.seat_force>=.1 else 0)
        self.best_hold=max(self.best_hold,self.hold_steps)
        h.samples.append(['seat',h.sub,self.compression,self.seat_force,grams,support,self.hold_steps])
    def edge(self,h):
        kp=h.x['knife'];kv=h.v['knife'];axis=h.A['knife'][:,1]
        if self.chop<1.:
            k='hard_stem'
            self.held(h,k,67.,STEM,.838,.67,'stalk')
            if abs(kp[1]-C[1]+.070)<.0038 and abs(kp[0]-C[0])<.023 and abs(axis[0])>.96:
                q=min(1.,max(0.,(C[2]+.0003-kp[2])/.0113))
                if q>self.chop and kv[2]<0.:
                    change=q-self.chop
                    n=.738+1.13*math.sin(q*pi)
                    self.chop=q;J=n*change*.0113;self.stem_J+=J
                    h.load('knife',n*Z,'stem resistance')
                    for name in (NAMES[5],NAMES[6]):h.load(name,-n*.5*Z,'stem reaction')
                    self.emit(h,'stem',kp,n,J,235.)
                    self.heat['knife'][0]+=J*.44;self.heat[k][0]+=J*.56
                    h.samples.append(['stem',h.sub,n,q,J])
            return
        # Knife edge runs parallel to the polar axis. The radial swept area
        # is evaluated relative to the two measured sides of a bonded seam.
        if abs(axis[1])<.97:
            self.last_depth=[None]*11
            return
        # Reject by the same blade orientation test as sweep before
        # constructing the two material frames of every unrelated seam.
        if hasattr(h,'state'):
            A=h.state[1]
            z=h.A['knife'][:,2]
            aligned=(np.einsum('i,kij,kj->k',z,A[:11],self.radial_axes)>=.994)&(
                     np.einsum('i,kij,kj->k',z,A[1:12],self.radial_axes)>=.994)
        else:aligned=None
        for j,c in enumerate(self.damage):
            if aligned is not None and not aligned[j]:
                self.last_depth[j]=None
                continue
            a,b=NAMES[j:j+2]
            hit=self.sweep(h,j,kp,axis)
            prev=self.last_depth[j]
            self.last_depth[j]=None if hit is None else hit[0]
            if hit is None:continue
            depth,far,offset,along=hit
            direction0=-self.alignment(h,j)[1][:,2]
            end=self.blade_depth[j]-.00092
            h.samples.append(['edge_m',h.sub,j,depth,far,offset,along,end])
            if c>=.999999:
                # The heel still compresses the two rind lips until retraction.
                if end-.0016<depth<end+.009 and np.linalg.norm(h.x[a]-h.x[b])<.024:
                    n=min(.27,97.*(depth-end+.0016))
                    h.load('knife',-n*direction0,'heel')
                    for k in (a,b):h.load(k,.5*n*direction0,'heel reaction')
                    self.cut_N=max(self.cut_N,n)
                continue
            progress=max(0.,min(depth/end,1.))
            if progress<=c or kv@direction0<=0.:continue
            # Require a forward sweep from the intact front. A newly aligned
            # heel already beneath uncut tissue cannot initiate a fracture.
            if prev is None or prev>c*end+.00032 or depth<=prev:continue
            ds=(progress-c)*end
            # A shorter cut in the hollow, then the cortex and the hard skin.
            n=.392+.34*abs(np.cos(progress*pi))+.38*min(1.,progress*3.)+.65*max(0.,progress-.91)/.09
            work=n*ds;self.fracture[j]+=work;self.damage[j]=progress
            h.load('knife',-n*direction0,'pulp resistance')
            for k in (a,b):h.load(k,.5*n*direction0,'blade contact')
            i=0 if progress>.935 else 2
            self.heat[a][i]+=.33*work;self.heat[b][i]+=.33*work;self.heat['knife'][0]+=.34*work
            self.emit(h,'rind'if i==0 else'cut',kp,n,work,945. if i==0 else 381.)
            self.cut_N=max(self.cut_N,n)
            h.samples.append(['slice',h.sub,j,n,depth,progress,work])
            if progress>=.999999:
                self.fresh[j,1]=1.;self.fresh[j+1,0]=1.
        if kp[2]<B+.0002 and abs(kp[0])<.27:
            f=min(6.,(B+.0002-kp[2])*3410.)
            h.load('knife',Z*f,'board')
            if kv[2]<-.001:
                self.emit(h,'board',kp,f,-kv[2]*f*h.dt,299.)
    def react(self,h):
        if h.sub==0:self.scrape_N=0.;self.cut_N=0.
        self.web(h)
        self.edge(h)
        self.knife_max=max(self.knife_max,self.cut_N)
        if hasattr(h,'batch'):h.batch.bridges(h)
        else:self.bridges(h)
    def bridges(self,h):
        # Scalar form retained for the isolated CPU rig.
        for j,d in enumerate(self.damage):
            if d>=.999999:continue
            a,b=NAMES[j:j+2]
            boundary=.050*direction(THETA[j+1])
            qa=h.A[a]@(boundary-h.cm[a])
            qb=h.A[b]@(boundary-h.cm[b])
            gap=h.x[b]+qb-h.x[a]-qa
            rel=h.v[b]+cross(h.w[b],qb)-h.v[a]-cross(h.w[a],qa)
            force=cap((1.-d)*(390.*gap+1.84*rel),2.63)
            h.load(a,force,'cohesion',cross(qa,force))
            h.load(b,-force,'cohesion',cross(qb,-force))
            self.links[j]=max(self.links[j],float(np.linalg.norm(force)))
    def diffuse(self,h):
        # Four material zones per object. Work enters local surface cells.
        # Replaceable heat capacities are SI. Covered seams have internal
        # diffusion but no exposed-face air term before they split.
        for pair,(f,z,d,p) in h.contacts.items():
            k,l=pair.split('|')
            if k in self.T and l in self.T:
                J=min(.083,.023*math.sqrt(f))*(self.T[k][0]-self.T[l][0])*.05
                self.heat[k][0]-=J;self.heat[l][0]+=J
        for k,T in self.T.items():
            food=k in NAMES or k in ('seed_web','hard_stem')
            cp=h.mass.get(k,.442)*(3680 if food else 710.)*np.array([.144,.26,.42,.176])
            d=self.heat[k]
            q=.05*np.diff(T)*np.array([.18,.36,.22])
            d[:-1]+=q;d[1:]-=q
            part=np.array([.031,.0,.0,.021])
            if k in NAMES:part[1:3]=.021*self.fresh[NAMES.index(k)]
            d+=(self.air-T)*part*.05
            T+=d/cp;d.fill(0.)
    def record(self,h):
        pieces=[*NAMES,'seed_web','hard_stem']
        inside={k:bool(np.linalg.norm((h.x[k]-W)[:2])<.057 and .005<h.x[k][2]-W[2]<.067)for k in ('seed_web','hard_stem')}
        caught=sum(h.mass[k]for k,v in inside.items()if v)
        serving={}
        for side in S:
            x=h.x['tray_'+side]
            use=[k for k in NAMES if np.all(np.abs((h.x[k]-x)[:2])<[.265,.096])and .002<h.x[k][2]-x[2]<.041 and k not in h.hold]
            serving[side]=dict(wedges=use,edible_g=sum(h.mass[k]*1000 for k in use))
        error={s:h.net[s]-serving[s]['edible_g']if h.valid[s]else None for s in S}
        return dict(stock_g=1000*sum(h.mass[k]for k in pieces),seeds_g=1000*SEED_MASS*(not inside['seed_web']),
             stem_g=1000*STEM_MASS*(not inside['hard_stem']),joined_cuts=int((self.damage<.999999).sum()),
             seat_min_N=self.seat_min,supported_hold_s=self.hold_steps*h.dt,longest_hold_s=self.best_hold*h.dt,
             handle_clearance_lower_m=self.margin,web_in_scoop=self.bowl,web_separated=self.freed,
             scoop_N=self.scrape_N,knife_N=self.cut_N,scoop_peak_N=self.scrape_max,knife_peak_N=self.knife_max,
             scoop_J=self.seed_J,stem_J=self.stem_J,stalk_depth=self.chop,cuts=self.damage,slice_J=self.fracture,link_N=self.links,
             waste_inside=inside,cavity_waste_g=1000*SEED_MASS*inside['seed_web'],scrap_capture_pct=100*caught/(STEM_MASS+SEED_MASS),
             balance_error_g=(sum(h.mass[k]for k in pieces)-.600)*1000.,scale_error_g=error,trays=serving,
             surfaces_C=self.T,skinless_count=sum(not h.stage.GetPrimAtPath(PATH+'/'+k+'/skin')for k in NAMES))
