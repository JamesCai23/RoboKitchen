"""Continuous material coordinates for the visible surfaces and calibrated samples."""
from .cook import stations,BEAMS,A,pi,sin,cos,radial
from .anatomy import white,wedge_matrix,flake,pitch
from .support import bed
from .transfer import heads
from .liquid import depths,densities,jug_surface
from collections import defaultdict
from functools import lru_cache
import numpy as np
cs,ss=np.cos,np.sin
steel=[.54,.51,.46]
rim=[.32,.23,.14]
sage=[.47,.55,.445]
bone=[.86,.79,.59]
def rot(a):
    return A([[cos(a),sin(a),0],[-sin(a),cos(a),0],[0,0,1]])
def stack(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1)
@lru_cache(None)
def grid(m,n):
    a=(np.arange(m-1)[:,None]*n+np.arange(n-1)).reshape(-1)
    return np.concatenate([np.stack([a,a+1,a+n],1),np.stack([a+1,a+n+1,a+n],1)]).astype('i')
@lru_cache(None)
def many(m,n,count):
    return (grid(m,n)[None]+np.arange(count,dtype='i')[:,None,None]*(m*n)).reshape(-1,3)
def base(k):
    return {'steel':(.24,.91,1.),'pot':(.27,.78,1.),'clear':(.11,0,.22),'glaze':(.18,.03,1.),
        'milk':(.19,0,1.),'skin':(.3,.39,1.),'yolk':(.21,0,1.),'grain':(.38,0,1.),'muscle':(.30,0,1.),
        'shell':(.46,0,1.),'oil':(.14,.18,.65),'white':(.24,.02,.98),
        'glass':(.15,.12,.22),'wet':(.21,0,.70),'film':(.12,.0,.45)}.get(k,(.49,0,1.))
class Surface:
    def __init__(self,s):
        self.s=s
        self.buff=defaultdict(list)
        self.names=['unknown']
        self.ids={}
        self.rng=np.random.default_rng(801)
        self.tipping=None
        self.build()
    def add(self,key,n,p,c,T,f=None):
        if self.tipping is not None:
            o=self.s.hand
            p=o+(p-o)@pitch(self.s.angle)
        if n not in self.ids:
            self.ids[n]=len(self.names)
            self.names.append(n)
        if f is None:f=grid(*p.shape[:2])
        c=np.broadcast_to(c,p.shape).reshape(-1,3)
        t=np.broadcast_to(T,p.shape[:-1]).ravel()
        self.buff[key].append((p.reshape(-1,3),f,c,t,np.full(t.size,self.ids[n],'H')))
    def meshes(self):
        for key,parts in self.buff.items():
            p,f,c,t,id=zip(*parts)
            idx=np.cumsum([0]+list(map(len,p[:-1])))
            yield key,(np.concatenate(p).astype('f'),np.concatenate([a+b for a,b in zip(idx,f)]).astype('i'),
                       np.clip(np.concatenate(c),0,1).astype('f'),np.concatenate(t).astype('f'),np.concatenate(id))
    def spin(self,k,n,o,path,c,T=21,N=76):
        r,z=A(path).T[:,:,None]
        a=np.linspace(0,2*pi,N)
        pts=stack(r*cs(a),r*ss(a),z)
        self.add(k,n,pts+o,c,T)
    def stem(self,k,n,a,b,r,c,T=21,nx=12):
        v=A(b)-a
        u=v/np.linalg.norm(v)
        x=np.cross(u,[0.,1.,.03] if abs(u[1])<.95 else [1.,0.,0.])
        x/=np.linalg.norm(x)
        y=np.cross(u,x)
        phi=np.linspace(0,2*pi,nx)[:,None]
        axis=A([0,.03,.12,.84,.965,1])[:,None,None]
        rad=A([.03,.88,1.,1.06,.91,.05])[:,None,None]*r
        self.add(k,n,a+axis*v+rad*(x*cs(phi)+y*ss(phi)),c,T)
    def beads(self,k,n,p,r,yaw,c,T,N=7,M=5):
        count=len(p)
        if not count:return
        a=np.linspace(0,2*pi,N)
        b=np.linspace(-1.553,1.553,M)[:,None]
        u=stack(cs(b)*cs(a),cs(b)*ss(a),ss(b))[None]*np.broadcast_to(r,(count,3))[:,None,None]
        e=np.broadcast_to(yaw,(count,))[:,None,None]
        x,y,z=np.moveaxis(u,-1,0)
        v=stack(cs(e)*x-ss(e)*y,ss(e)*x+cs(e)*y,z)+p[:,None,None]
        self.add(k,n,v,np.broadcast_to(c,(count,3))[:,None,None],np.broadcast_to(T,(count,))[:,None,None],many(M,N,count))
    def vessel(self,k,o,r,H):
        s=self.s
        h=s.heat
        t={'rice':h.pan,'boil':h.water,'bath':h.bath,'poach':h.milk}.get(k,21.)
        if k=='board':
            a=np.linspace(0,2*pi,143)
            w=.139*np.sign(cs(a))*abs(cs(a))**.23
            l=.137*np.sign(ss(a))*abs(ss(a))**.23
            profile=A([0,.968,.991,1.,1,.99,.97,.01])[:,None]
            z=A([-.018,-.018,-.017,-.015,-.004,-.001,0,0])[:,None]
            P=stack(profile*w,profile*l,z)
            self.add('wood',k,P+o,[.54,.283,.10],t)
            Y,X=np.mgrid[-.131:.131:160j,-.132:.132:123j]
            col=(.91+.08*ss(Y*1858+3*cs(X*51+ss(Y*41)))+.08*ss(Y*336+ss(X*30)))
            self.add('wood','maple',o+stack(X,Y,.000045),col[...,None]*[.61,.345,.139],t)
        elif k in ['rice','poach','boil']:
            self.spin('pot',k,o,[(0,-.007),(.9*r,-.007),(r-.002,-.006),(r+.003,.002),(r+.003,H-.004),(r+.006,H),(r+.004,H+.001),(r,H),(r,.007),(.96*r,.001),(.9*r,0),(0,0)],steel if k!='poach' else [.155,.148,.14],t,113)
            self.spin('steel',k+'lip',o,[(r,H-.002),(r+.006,H-.002),(r+.006,H+.001),(r,H+.001)],steel,t,100)
            for sign in [-1,1]:
                p=o+[sign*r,0,H-.024]
                for y in [-.025,.025]:
                    self.stem('steel',k,p+[0,y,0],p+[sign*.035,y,.013],.004,steel,t)
                self.stem('steel',k,p+[sign*.035,-.029,.013],p+[sign*.035,.029,.013],.006,[.32,.29,.23],t)
        elif k=='dish':
            self.spin('glaze',k,o,[(.001,-.006),(.083,-.006),(.084,-.009),(.089,-.009),(.091,-.006),(.126,.002),(.155,.019),(.177,.032),(.183,.036),(.182,.04),(.178,.041),(.15,.028),(.135,.014),(.118,.004),(.096,.0004),(.001,0)],sage,t,136)
            self.spin('glaze','edge',o,[(.183,.035),(.184,.038),(.182,.0412),(.178,.0413)],rim,t,136)
            rng=np.random.default_rng(112)
            a=rng.uniform(0,6.28,760)
            R=rng.uniform(.152,.178,760)
            self.beads('glaze','flecks',o+stack(R*cs(a),R*ss(a),.028+(R-.15)*.465),[.00056,.00048,.00014],a,[.16,.102,.054],21,N=4,M=3)
        elif k=='jug':
            rings=np.linspace(0,r,17)
            self.spin('steel',k,o,[(x,-.00065) for x in rings]+[(r+.00075,0),(r+.00075,H-.0002),
                      (r+.0004,H),(r,H)]+[(x,0) for x in rings[::-1]],steel,h.jug,113)
            self.stem('steel',k+'Handle',o+[0,r,H*.55],o+[0,r+.009,.084],.0031,steel,h.shank)
            self.stem('wood',k+'Grip',o+[0,r+.009,.08],o+[0,r+.05,.155],.006,[.21,.076,.032],h.grip)
        elif H>0:
            self.spin('glaze',k,o,[(0,-.006),(.92*r,-.006),(r+.002,0),(r+.002,H-.001),(r,H),(.97*r,H-.001),(.96*r,.004),(.92*r,0),(0,0)],[.69,.665,.565]if k not in ('waste','bath')else [.128,.25,.246],t)
        if k in BEAMS:
            z={'board':.018,'dish':.009}.get(k,.007)
            self.spin('steel',k+'scale',o,[(.03,-z-.002),(.48*r,-z-.002),(.49*r,-z)],steel,21)
    def egg(self,n,o,k):
        s=self.s
        h=s.heat
        i=int(n[1])
        scale=[1.,.982,1.018,.991][i]
        r=.0224*scale
        H=.028
        if n[0]=='E':
            a=np.linspace(0,2*pi,49)
            b=np.linspace(-pi/2,pi/2,33)[:,None]
            R=r*cs(b)*(1-.105*ss(b))
            rng=np.random.default_rng(i+47)
            v=stack(R*cs(a),R*ss(a),H*(1+ss(b)))
            C=A([[.49,.168,.052],[.62,.249,.075],[.397,.109,.037],[.55,.188,.071]])[i]
            C=C*rng.normal(1,.051,(*v.shape[:2],1))
            C*=np.where(rng.random(v.shape[:2])>.975,.52,1.)[...,None]
            if s.peel[i]:
                # Longitudinal shards open at crack. Detached shell outside albumen.
                for j in range(4):
                    u=v[:,j*12:(j+1)*12+1].copy()
                    dx=j*pi/2+pi/4
                    u[:,:,:2]+=A([cos(dx),sin(dx)])*(.003 if k=='board' else .010)
                    if k=='waste':u[:,:,2]*=.47
                    self.add('shell',n,u+o,C[:,j*12:(j+1)*12+1],h.shell)
            else:self.add('shell',n,o+v,C,h.shell)
            return
        j=int(n[2])
        outer,b=white(i,j)
        tilt=wedge_matrix(s,n)
        center=o+[0,0,-(outer@tilt)[:,:,2].min()]
        albumen=[.96,.926,.815]
        self.add('white',n,center+outer@tilt,albumen,h.white+(h.shell-h.white)*(.19+.06*ss(b)))
        b=np.linspace(-pi/2,pi/2,61)[:,None]
        for sign in (-1,1):
            # Opposing cut faces share a meridian in the intact egg. Close
            # the central ridge and keep all four sections joined at the poles.
            meridian=(j+(sign>0))%4
            phase=i*2.13+meridian*pi/2
            d=stack(cs(b)/np.sqrt(2),sign*cs(b)/np.sqrt(2),ss(b))
            rr=.0154*scale*(1-.064*ss(b)+.018*cs(7*b+i)+
                    cs(b)*(.038*cs(phase)+.017*ss(13*b+phase)+.009*cs(29*b-phase)))
            shift=A([0,0,.0016*sin(i*1.71+.42)])
            boundary=shift+d*rr[:,:,None]
            edge=outer[:,0 if sign<0 else -1,None,:]
            edge=np.stack([np.interp(np.arange(61)/2,np.arange(31),x) for x in edge[:,0].T],1)[:,None]
            u=np.linspace(0,1,9)[None,:,None]
            face=boundary*(1-u)+edge*u
            ivory=A([.99,.962,.864])-(1-u)**6*[.005,.074,.194]
            self.add('white',n+'cut',center+face@tilt,ivory,h.white+(h.yolk-h.white)*.25*(1-u[:,:,0]))
            f=np.linspace(0,1,27)[None,:]
            face=shift+(boundary-shift)*f[:,:,None]
            # Curd and moisture in millimetres in parent coordinates. The
            # outer ring sets first, leaving a softer orange centre.
            x=1000*f*rr*cs(b)
            z=1000*face[:,:,2]
            field=.48*ss(2.41*x+cs(z*1.37)+phase)*cs(3.13*z-.67*x)+.32*ss(4.7*x+3.15*z+phase)+.20*cs(6.12*z-1.82*x)
            # The uncut face has zero relief. Save only local coefficients
            # for reevaluating pigment when setness changes under the shell.
            if hasattr(self,'uncut'):
                self.uncut.append((.58*f**4+.08*field,field,
                                   .012*ss(phase+.4*z),.047*ss(x*.51+z*.33+phase)))
            setness=np.clip(.74*h.set_yolk+.58*f**4+.08*field,0.,1.)
            cut=np.clip((s.cut[i,meridian%2]-.028+face[:,:,2])/.001,0.,1.)
            relief=cut*np.minimum(1.,x/1.8)*np.sin(pi*f)*(.00023*field*setness+.00019*(1-setness))
            face+=relief[:,:,None]*A([1,-sign,0])/np.sqrt(2)
            yolk=stack(.93+.07*setness,.047+.204*setness+.012*ss(phase+.4*z),.004+.016*setness**2)
            shade=1.+(.063+.115*setness)*field+.047*ss(x*.51+z*.33+phase)
            self.add('yolk',n+'core',center+face@tilt,shade[:,:,None]*yolk,h.yolk+(h.white-h.yolk)*.104*f)
    def fish(self,n,o,k):
        s=self.s
        h=s.heat
        i=int(n[1])
        if n[0]=='B':
            for j in range(-3,4):
                self.stem('bone',n,o+[j*.013,.003,.0001],o+[j*.013-.006,.009,.009],.00048,bone,h.mid)
            return
        if n[0]=='S':
            x=np.linspace(-.0665,.0665,62)
            y=np.linspace(-1,1,19)[:,None]
            col=.33+.18*ss(x*1941+cs(y*13)+i)+.23*y**2+.15*cs(y*86)
            w=.024*(.91-.165*x/.0665+.044*ss(x*104+i))
            L,dx,dy,dz=s.bend[i]
            arc=np.minimum(x+.0665,L)
            q=stack(x+arc*(dx-1),w*y+arc*dy,.0011+arc*dz+.00025*ss(x*512)*y**2)
            self.add('skin',n,o+q,col[:,:,None]*[.42,.49,.49],h.fish)
            self.add('skin',n+'inner',o+q-[0,0,.00049],(.78+.11*col[:,:,None])*[.71,.599,.408],h.mid)
            return
        j=int(n[2])
        rng=np.random.default_rng(1111+i*7+j)
        v=flake(i,j,h.flake,n in s.separated)
        mat=rot(s.yaw[n])
        a=np.linspace(0,1,v.shape[1])
        b=np.linspace(-1,1,v.shape[0])[:,None]
        bonded=set()
        if n not in s.separated:
            for side,idx in enumerate((j-1,j+1)):
                other=f'F{i}{idx}'
                if other not in s.on[k] or other in s.separated:continue
                bonded.add(side)
                # Share the deflection at the peel front until shear breaks it.
                v[:,:,2]+=.5*(s.pos[other][2]-s.pos[n][2])*(a if side else 1-a)**3
        uptake=min(1,s.mix_s/1.6) if k in ('rice','dish','hand','flight') else 0.
        C=(1-h.flake)*A([.71,.465,.24])+h.flake*A([.985,.9,.742])
        curl=.035*cs(a*21+b*9+i+j)+.05*cs(a*8+b*2+i)+rng.normal(0,.036,v.shape[:2])
        if n not in s.separated:
            X=v[:,:,0]+(j-3)*.019
            curl=.045*cs(493*X+8*b+i)+.028*ss(1201*X-5*b)+.025*ss(130*X+3*b+i)+curl*.24*ss(pi*a)
        curry=uptake*np.clip(.21+.25*ss(a*6+3*b+j)+.21*cs(12*b+3*a+i),0,.6)
        pigment=(1+curl[:,:,None])*C-curry[:,:,None]*[.02,.59,.81]
        self.add('muscle',n,o+v@mat,pigment,h.fish+(h.mid-h.fish)*.21*cs(b))
        for side,edge in enumerate([v[:,0],v[:,-1],v[0],v[-1]]):
            if side in bonded:continue
            u=np.linspace(0,1,14)[:,None]
            q=edge[None]*[1,1,0]+(u[:,:,None]*edge[None])*[0,0,1]
            # Taper towards the underside. Each flake has its own grain field.
            t=np.linspace(-1,1,len(edge))
            fleck=rng.normal(0,.031,q.shape[:2])
            if n in s.separated:
                q[:,:,:2]*=(1-(.17+.04*ss(5*t+i))*(1-u)**2+.021*ss(14*u+3*t+j)*u*(1-u))[:,:,None]
                q[:,:,:2]+=(u*(1-u)*fleck)[:,:,None]*.044
            self.add('muscle',n+'seam',o+q@mat,(.91+fleck+.052*cs(14*u+3*t+i+j))[:,:,None]*C,h.mid+(h.fish-h.mid)*abs(2*u-1))
        bottom=v.copy()*[1,1,0]
        if n in s.separated:bottom*=.83
        self.add('muscle',n+'base',o+bottom@mat,.91*C,h.mid)
        for col in rng.choice(np.arange(2,17),1+(i+j)%2,replace=False):
            if hasattr(self,'fibres'):self.fibres.append(int(col))
            P=v[:,col].copy()
            P[:,2]+=.00011
            self.add('film',n+'myoseptum',o+np.stack([P,P+[.00032,0,.00001]],1)@mat,bone,h.fish)

    def onion(self,o,p,z,color,T,rng):
        # Diced lamellae, with flat knife faces, a curved layer and chipped corners.
        N=len(p)
        key=('lamella',N,tuple(color))
        cache=getattr(self,'static',None)
        if cache is not None and cache.get('onion',(None,))[0]==key:
            _,local,tint=cache['onion']
            xyz=local+stack(*p.T,z)[:,None,None,:]
            self.add('wet','onion',o+xyz,tint,T,many(6,9,N))
            return
        a=rng.uniform(-pi,pi,(N,1,1))
        size=rng.uniform(.65,1.23,(N,1,3))*[.0041,.0029,.00172]
        rim=A([[-.9,-1],[.72,-1],[1,-.64],[1,.72],[.76,1],[-.79,1],[-1,.75],[-1,-.69],[-.9,-1]])
        ring=rim[None]*rng.uniform(.79,1.13,(N,9,2))
        ring[:,-1]=ring[:,0]
        profile=A([.01,.91,1.,1.,.92,.01])[None,:,None]
        x=ring[:,None,:,0]*profile*size[:,:,0,None]
        y=ring[:,None,:,1]*profile*size[:,:,1,None]
        v=A([-1.,-1.,-.8,.74,1.,1.])[None,:,None]
        h=v*size[:,:,2,None]+.00069*(y/.003)**2+.00024*ss(a*4+x*167)
        local=stack(x*cs(a)-y*ss(a),x*ss(a)+y*cs(a),h)
        xyz=local+stack(*p.T,z)[:,None,None,:]
        col=color*rng.uniform(.71,1.12,(N,1))
        tint=col[:,None,None,:]*(1.+v[...,None]*.085)
        if cache is not None:cache['onion']=(key,local,tint)
        self.add('wet','onion',o+xyz,tint,T,many(6,9,N))

    @staticmethod
    @lru_cache(24)
    def leaf_pattern(n,R,count,bay):
        # These are local samples only. The support field, neighbouring
        # tissue, carrier position and temperature are evaluated at contact.
        seed=sum(map(ord,n))
        rng=np.random.default_rng(seed)
        p=radial(count,R,seed)
        if not bay:p+=rng.normal(0,.0022,p.shape)
        u=np.linspace(-1,1,9)
        v=np.linspace(-1,1,15 if bay else 10)[:,None]
        width=np.maximum(0,1-v*v)**.58
        if not bay:width*=.72+.25*cs(13*v)+.18*cs(5*v)
        size=rng.uniform(.72,1.22,(count,1,1))
        a=rng.uniform(0,6.28,(count,1,1))
        x=width*u*size*(.011 if bay else .005)
        y=(v+.1*u*u)*size*(.029 if bay else .0062)
        z=.0015*(u*u+v*v)+.00042*ss(v*7+3*u+a)
        pts=stack(cs(a)*x-ss(a)*y,ss(a)*x+cs(a)*y,z)
        return p,u,v,size,pts

    def leaves(self,n,o,R,count,T,bay=False,k=None,garnish=False):
        if not count:return
        p,u,v,size,local=self.leaf_pattern(n,R,count,bay)
        pts=local.copy()
        pts+=stack(p[:,0],p[:,1],np.zeros(count))[:,None,None]+o
        if k in ('dish','rice'):
            heights=bed(self.s,k,*p.T)
            pts[:,:,:,2]+=heights[:,None,None]-.0005
        # The last 2 g per herb fall onto the exposed tissue as well as rice.
        if k=='dish' and count>115:
            from scipy.spatial import cKDTree
            # Both herb lots land on the same current surface. This cloud
            # belongs only to this LiveSurface construction, never another tick.
            if not hasattr(self,'_garnish'):
                patches=[]
                for piece in self.s.on[k]:
                    if piece.startswith('F'):
                        q=flake(int(piece[1]),int(piece[2]),self.s.heat.flake,True)@rot(self.s.yaw[piece])
                    elif piece.startswith('W'):
                        key=('garnish_cut',piece)
                        cache=getattr(self,'cache',{})
                        pose=(tuple(self.s.pos[piece]),self.s.turn[piece],self.s.lean[piece],self.s.yaw[piece])
                        if cache.get(key,(None,))[0]==pose:
                            patches.append(cache[key][1])
                            continue
                        v0=white(int(piece[1]),int(piece[2]))[0]
                        q=v0@wedge_matrix(self.s,piece)
                        f=np.linspace(0,1,11)[None,:,None]
                        q=np.concatenate([q,q[:,[0]]*[1,1,0]*f+q[:,[0]]*[0,0,1],
                                          q[:,[-1]]*[1,1,0]*f+q[:,[-1]]*[0,0,1]],1)
                        q[:,:,2]-=q[:,:,2].min()
                        cache[key]=(pose,q.reshape(-1,3)+self.s.pos[piece])
                        patches.append(cache[key][1])
                        continue
                    else:continue
                    patches.append(q.reshape(-1,3)+self.s.pos[piece])
                if patches:
                    cloud=np.vstack(patches)
                    self._garnish=(np.ascontiguousarray(cloud,'d'),None if hasattr(self,'cache') else
                                    cKDTree(cloud[:,:2],balanced_tree=False,compact_nodes=False))
                else:self._garnish=None
            if self._garnish is not None:
                cloud,tree=self._garnish
                if tree is None:
                    from .thermometry import library
                    xy=np.ascontiguousarray(p[115:],'d')
                    tops=np.empty(len(xy),'d')
                    library().canopy(len(cloud),cloud.ctypes.data,len(xy),xy.ctypes.data,tops.ctypes.data)
                    pts[115:,:,:,2]+=np.maximum(0.,tops-heights[115:]+.0004)[:,None,None]
                else:
                    idx=tree.query_ball_point(p[115:],.0023)
                    for u0,neighbours in enumerate(idx,115):
                        if neighbours:
                            top=np.max(cloud[neighbours,2])
                            pts[u0,:,:,2]+=max(0,top-heights[u0]+.0004)
        c=A([.245,.28,.064]if bay else ([.029,.173,.006] if 'parsley' in n else [.075,.306,.024]))
        if garnish:
            pts,size=pts[115:],size[115:]
            count-=115
        self.add('leaf',n,pts,c*(size[:,:,:,None]+.32*np.exp(-u*u*45)[:,None]),T,many(v.size,u.size,count))
    def solids(self,k,o,r,m):
        s=self.s
        h=s.heat
        P=k in ('rice','dish','hand','flight')
        hot=k=='rice'
        T=h.service if k=='dish' else (h.bed if P else 21)
        Tc=h.core if hot else T
        if P and s.bin:
            s.columns.render(self,k,o)
            if k=='dish':
                for lot in ('parsley','fresh_coriander'):
                    extra=round((m[lot]-10.)*11.5)
                    if extra>0:self.leaves(lot,o,.84*r,115+extra,T,k=k,garnish=True)
            return
        water=m['rice_water']
        dry=m['long_grain_rice']
        # Field reconstruction of material parcels at their support coordinates.
        th=s.height(k) if k in ['dish','rice'] else max(0,(dry*1.27+m['onion']*1.1)*1.e-6/(pi*r*r))
        if k in ('hand','flight'):th=.032
        phase=h.mixed*1.1 if hot else 0
        if m['onion']>.1:
            N=int(m['onion']*3)
            rng=np.random.default_rng(15)
            rad=r*.91
            p=radial(N,rad,phase)
            z=rng.uniform(.0018,max(.0022,th),N)
            color=(A([.74,.668,.389])*(1-min(.88,m['turmeric']*2))+A([.519,.178,.012])*min(.88,m['turmeric']*2))if hot or k in ('hand','dish')else A([.813,.752,.595])
            p+=rng.normal(0,.0018,p.shape)
            if k in ('dish','rice') and dry>.1:z=np.maximum(.0019,z*bed(s,k,*p.T)/max(.002,th)-.0018)
            self.onion(o,p,z,color,T,rng)
        if dry>.1 and k=='rice' and hasattr(self,'rice_samples'):
            self.rice_samples(o,r,th,dry,phase)
        elif dry>.1:
            N=max(2,int(dry*31.8))
            rng=np.random.default_rng(530)
            uptake=min(1,h.hyd/565) if P else 0.
            c=min(1,1.7*h.coating) if P else 0.
            mix=(1-c)*A([.887,.782,.572])+c*A([.953,.476,.039])
            size=A([.00335+.00154*uptake,.00105+.00056*uptake,.00095+.00049*uptake])
            XY=radial(N,r-.008,phase)
            XY+=rng.normal(0,.0011,(N,2))
            XY*=np.minimum(1.,.110/np.linalg.norm(XY,axis=1))[:,None]
            x,y=XY.T
            dz=rng.random(N)
            # Stratified grains, more quadrature samples at the free surface.
            dist=(x*x+y*y)/r**2
            top=th*(1.10-.21*dist)+.0012*ss(x*97+phase)*cs(y*147)
            if k in ('dish','rice'):top=bed(s,k,x,y)
            z=np.maximum(size[2],top*(1-dz**2.4))
            if k=='dish':z=np.maximum(z,np.interp(np.hypot(x,y),[0,.096,.118,.135],[0,.0004,.004,.014])+.001)
            p=stack(x,y,z)
            if k=='grain':
                p[:,2]*=1+.024*min(1.,s.heat.rinsed/120.)
            shade=rng.uniform(.695,1.12,(N,1))
            color=shade*mix
            if k=='grain':color*=1-.11*min(1.,s.heat.rinsed/120.)
            color[:,1]*=rng.uniform(.74,1.24,N)
            yaw=rng.uniform(-pi,pi,N)+phase
            rad=rng.uniform(.84,1.16,(N,3))*size
            t=Tc+(T-Tc)*z/max(.002,th)
            self.beads('grain','long_grain_rice_'+k,p+o,rad,yaw,color,t,6,5)
            # A packed interior under the loose layer follows the same irregular height field.
            a=np.linspace(0,2*pi,70)
            R=np.linspace(.0002,r-.009,30)[:,None]
            X,Y=R*cs(a),R*ss(a)
            D=R**2/r**2
            Z=th*(1.10-.21*D)+.0012*ss(X*97+phase)*cs(Y*147)-.0035
            if k in ('dish','rice'):Z=bed(s,k,X,Y)-.0031
            if k not in ('hand','flight'):
                self.add('grain','rice_interior_'+k,o+stack(X,Y,np.maximum(0,Z)),mix*(.62+.12*ss(X*946)[:,:,None]*cs(Y*1306)[:,:,None]),Tc+(T-Tc)*.7)
        for i,(l,c) in enumerate([('curry_powder',[.617,.218,.009]),('turmeric',[.936,.313,.011]),('ground_coriander',[.372,.156,.027]),('salt',[.99,.964,.895])]):
            if m[l]>.02 and k not in ('dish','flight','hand') and (not hot or not dry):
                rng=np.random.default_rng(i+174)
                d=min(1,(h.mixed-.4)*3) if hot else 0
                n=max(3,int(m[l]*130))
                p=radial(n,.014+max(d,0)*.076,i)
                p+=.021*A([cos(i*pi/2),sin(i*pi/2)])*(1-d)
                z=.001+th+.009*np.maximum(0,1-np.linalg.norm(p,axis=1)/.044)*rng.random(n)
                self.beads('dust',l,o+stack(p[:,0],p[:,1],z),[.0015,.0011,.001],rng.random(n)*4,A(c)*rng.uniform(.71,1.11,(n,1)),T,N=5,M=4)
        for l in ('parsley','fresh_coriander'):
            if m[l]>.02:
                extra=.001
                if k in ('rice','dish'):extra=0
                self.leaves(l,o+[0,0,extra],.84*r,int(m[l]*11.5),T,k=k)
    def layer(self,k,o,r,m):
        s=self.s
        h=s.heat
        self.solids(k,o,r,m)
        if k in ('rice','dish','hand','flight') and s.bin:return
        water=m['rice_water']
        dry=m['long_grain_rice']
        th=s.height(k) if k in ('dish','rice') else 0.
        T=h.bed if k=='rice' else 21.
        liquid=None
        if k in ('water','kettle','boil','bath'):
            liquid=('clear',[.644,.812,.907],m['egg_water']+m['cold_bath_water']+water,{'boil':h.water,'bath':h.bath}.get(k,20))
        elif k in ('dairy','poach','jug'):
            liquid=('milk',[.919,.852,.679],m['milk']/1.03+m['exudate'],h.reserve if k=='jug' else h.milk)
        elif k in ('oil','rice') and dry<1:
            liquid=('oil',[.691,.439,.066],m['vegetable_oil']/.92,T)
        elif k=='rice' and water>h.hyd+35:
            liquid=('wet',[.746,.351,.021],water-h.hyd,T)
        if liquid and liquid[2]>(1.e-7 if k=='jug' else .3):
            key,color,g,t=liquid
            if self.tipping and s.angle>.01:
                H=stations[k][4]
                if k=='jug':
                    x,y,z=jug_surface(r,H,s.angle,g)
                    self.add(key,k+'Liquid',o+stack(x,y,z),color,t)
                    return
                inner=.96*r
                c,d=depths(inner,H,s.angle,g)
                x=np.linspace(max(-inner,-c/d),min(inner,(H-c)/d),50)[:,None]
                y=np.sqrt(np.maximum(0,inner**2-x*x))*np.linspace(-1,1,33)
                self.add(key,k+'Liquid',o+stack(x,y,c+d*x),color,t)
                return
            outer=r if k=='jug' else r-.002
            area=pi*outer**2
            level=g*1.e-6/area
            if k=='rice' and water:level+=th*.82
            if k=='poach':level+=m['smoked_haddock']*1.e-6/area*.86
            if k in ('boil','bath'):level+=m['egg']*1.e-6/area*.96
            level=min(level,stations[k][4]-(0 if k=='jug' else .004))
            inner=.00002
            dipping=k=='poach' and s.dip and s.dip['reaction_N']>0
            if dipping:
                inner=stations['jug'][3]+.00075
                level=s.dip['free_m']-o[2]
            R=np.linspace(inner,outer,36)[:,None]
            a=np.linspace(0,2*pi,100)
            x,y=R*cs(a),R*ss(a)
            wave=min(.0013,(s.flow*.000003+max(0,t-70)*.000034))
            if dipping or k=='jug':wave=min(wave,.00015)
            z=level+(.00004 if k=='jug' else .00141)*np.exp((R-outer)/.0017)+wave*(ss(s.t*1.03+198*x+cs(63*y))*cs(134*y)+.31*cs(R*400-s.t))
            if k=='jug':z=np.minimum(z,stations['jug'][4])
            if dipping and s.dip['immersion_m']>0:
                rj=stations['jug'][3]
                cup=s.mass['jug']
                hi=s.hand[2]+(cup['milk']/1.03+cup['exudate'])*1.e-6/(pi*rj*rj)
                self.spin('milk','over_rim',o,[(inner,level),(rj,level),(rj-.001,hi-o[2])],color,t,100)
            self.add(key,k+'Liquid',o+stack(x,y,z),A(color)*(1+.027*cs(43*x)*ss(67*y))[:,:,None],
                     t if k=='jug' else t+(t-21)*.023*(.4-R/r))
            if t>78 and k in ('rice','poach','boil'):
                rng=np.random.default_rng(101)
                p=radial(163,r-.004)
                if dipping:p=p[np.linalg.norm(p,axis=1)>inner+.004]
                rad=rng.uniform(.00078,.0033,(len(p),1))*(1+.29*ss(s.t+rng.uniform(0,6,(len(p),1))))
                self.beads('film',k+'foam',o+stack(p[:,0],p[:,1],level),rad*[1,1,.69],0,A(color)*1.23,t-.44)
    def reserve_stream(self):
        # Consecutive ballistic parcels share one continuous cross section.
        # Flatten at the wet rim and round out as gravity accelerates the jet.
        s=self.s
        drops=s.jet[::-1]
        p,v,_,_=drops[0]
        attached=s.flow>0
        normal=pitch(s.angle)[2]
        start=s.lip+.001*normal if attached else p-v*.05-[0,0,.0122625]
        nodes=A([start]+[d[0] for d in drops])
        if s.strike is not None:nodes[-1]=s.strike
        vol=A([sum(g/(1.03 if l=='milk' else 1.) for l,g in d[2])*1e-6 for d in drops])
        lens=np.linalg.norm(np.diff(nodes,axis=0),axis=1)
        rad=np.sqrt(vol/(pi*np.maximum(.0001,lens)))
        edges=np.r_[rad[0],(rad[1:]+rad[:-1])*.5,rad[-1]]
        temp=A([drops[0][3]]+[d[3] for d in drops])
        a=np.linspace(0,len(drops),8*len(drops)+1)
        u=np.arange(len(nodes))
        center=np.stack([np.interp(a,u,x) for x in nodes.T],axis=1)
        tangent=np.gradient(center,axis=0)
        across=stack(-tangent[:,2],0.,tangent[:,0])
        across/=np.maximum(1.e-8,np.linalg.norm(across,axis=1,keepdims=True))
        rr=np.interp(a,u,edges)
        flat=np.maximum(0.,1-2*a)**2 if attached else np.zeros_like(a)
        if attached:
            across[0]=normal
            # The broad tongue rolls over the 0.75 mm metal bead before it falls.
            center[:,0]+=.0034*ss(pi*np.minimum(a,1.))*(1-np.minimum(a,1.))
        rx=rr*(1-flat)+.001*flat
        ry=rr*(1+.85*flat)
        if s.strike is None:
            end=np.clip(1-(a[-1]-a)*3,0,1)
            rx*=1-end**2
            ry*=1-end**2
        else:
            rx[-1]*=1.35
            ry[-1]*=1.35
        # Fit cross-sectional volume to the measured mass still in flight.
        ds=np.linalg.norm(np.diff(center,axis=0),axis=1)
        area=pi*rx*ry
        ry*=vol.sum()/(.5*(area[1:]+area[:-1])@ds)
        phi=np.linspace(0,2*pi,25)[None,:,None]
        tube=center[:,None,:]-(rx[:,None]*across)[:,None,:]*cs(phi)
        tube[:,:,1]+=ry[:,None]*ss(phi[:,:,0])
        self.add('milk','jet_milk',tube,[.933,.868,.699],np.interp(a,u,temp)[:,None])

    def toolmesh(self):
        s=self.s
        k=s.tool
        o=s.hand
        if k=='cracker':
            self.spin('steel',k,o,[(0,0),(.0087,0),(.011,.001),(.0114,.005),(.009,.009),(.004,.011),(0,.011)],
                      steel,s.heat.cracker,55)
            self.stem('steel',k,o+[0,0,.009],o+[0,0,.043],.004,steel,s.heat.cracker)
            self.stem('wood','crackerGrip',o+[0,0,.038],o+[.006,.009,.146],.009,[.24,.094,.024])
        elif k=='knife':
            R=rot(s.axis*pi/2)
            L=.036
            for side in [-1,1]:
                x=np.linspace(-L,L,37)
                f=np.linspace(0,1,6)[:,None]
                z=.033*f+.006*((x/L)**8)*(1-f)
                self.add('steel','knife',o+stack(x,side*(f*.0011+.00009),z)@R,steel,s.heat.knife)
            self.stem('wood','knife',o+[-.035,0,.027]@R,o+[-.118,0,.112]@R,.009,[.138,.04,.014])
        elif k=='fork':
            for x in [-.006,-.002,.002,.006]:
                self.stem('steel','fork',o+[x,0,-.006],o+[x,.018,.031],.0013,steel,s.heat.fork)
            self.stem('steel','fork',o+[0,.017,.029],o+[.042,.113,.163],.0062,steel,s.heat.fork)
        elif k=='spoon':
            self.stem('wood','paddle',o,o+[.02,.011,.203],.0068,[.47,.224,.088],s.heat.paddle)
            self.beads('wood','spoon',A([o+[0,0,.027]]),[.021,.006,.028],s.t*.08,[.669,.35,.112],s.heat.paddle,18,12)
        elif k in ('lifter','server','skimmer','splitter','flake_spade'):
            r,d=heads[k]
            u=np.linspace(-1,1,43)
            e=(np.ones_like(u) if k in ('lifter','flake_spade') else np.sqrt(1-u*u))
            for side in (-1,1):
                # Opposed retracting leaves, open above the receiving dish.
                gap=(1-s.jaw)*.91
                path=A([gap,gap,.94,.99,1,1])[:,None]
                z=A([.0003,-.0003,-.0003,.0008,.005,.011])[:,None]
                if k=='server':z=A([.00017,-.0003,-.0003,.0013,.011,.033])[:,None]
                P=stack(u*r,side*d*path*e,z)+o
                if k=='skimmer':
                    for j in range(0,len(u)-2,3):self.add('steel',k,P[:,j:j+2],steel,21)
                else:self.add('steel',k,P,steel,21)
                self.stem('steel',k,o+[0,side*d,.009],o+[0,side*(d+.01),.097],.0028,steel)
                self.stem('steel',k,o+[0,side*(d+.01),.097],o+[0,0,.117],.0034,steel)
            self.stem('wood',k,o+[0,0,.117],o+[.034,.075,.204],.007,[.27,.107,.048])
        elif k=='stripper':
            for side in (-1,1):
                tip=o+[0,0,-.000245+side*.00050]
                self.stem('steel',k,tip+[0,-.008,0],tip+[0,.008,0],.00028,steel)
                self.stem('steel',k,tip,o+[-.023,0,.008+.006*side],.00074,steel)
                self.stem('steel',k,o+[-.023,0,.008+.006*side],o+[-.071,.006,.104],.0032,steel)
        elif k=='peeler':
            for a in np.arange(4)*pi/2+pi/4:
                d=A([cos(a),sin(a),0])
                tip=o+d*(.035-.003*s.jaw)+[0,0,.027]
                self.stem('steel',k,tip,tip+[0,0,.054],.0027,steel)
                self.stem('steel',k,tip+[0,0,.054],o+[0,0,.119],.0027,steel)
            self.stem('wood',k,o+[0,0,.115],o+[0,.008,.215],.006,[.23,.069,.03])
        elif k in ['pincers','lidclamp']:
            for sign in [-1,1]:
                self.stem('steel',k,o+[.016*sign,0,.002],o+[.026*sign,0,.152],.0046,steel)
        if k=='sieve' and (s.wash_in or s.wash_out):
            cold=[.52,.716,.82]
            res=s.center('water')
            return_z=s.mass['water']['rice_water']*1e-6/(pi*.059**2)
            # Pump tube runs up outside the basket to an overhead spray bar.
            source=res+[.054,0,.037]
            path=[source,res+[.084,0,.124],o+[.084,0,.122],o+[.019,0,.122]]
            for a,b in zip(path,path[1:]):self.stem('steel','pump',a,b,.005,steel,20)
            for x in [-.019,0,.019]:
                if s.wash_in:self.stem('wet','wash',path[-1],o+[x,0,.021],.0038,cold,20)
                if s.wash_out:self.stem('wet','filtrate',o+[x,0,-.003],res+[x,0,return_z],.0034,cold,20)
    def lidmesh(self,pos):
        n='lid'
        h=self.s.heat
        self.spin('glass',n,pos,[(.117,0),(.095,.008),(.061,.014),(.021,.016),(0,.016)],[.7,.8,.87],h.bed)
        self.spin('steel','lidEdge',pos,[(.116,-.001),(.124,0),(.124,.006),(.118,.005),(.116,-.001)],steel,h.bed)
        for x in [-.029,.029]:self.stem('steel',n,pos+[x,0,.012],pos+[x,0,.037],.004,steel)
        self.stem('steel',n,pos+[-.032,0,.036],pos+[.032,0,.036],.007,[.16,.13,.093],h.bed)
        if h.condensate>.3:
            p=radial(440,.111)
            self.beads('film','condensate',pos+stack(p[:,0],p[:,1],.016-.015*(np.linalg.norm(p,axis=1)/.12)**2),[.0014,.0012,.00081],0,[.62,.66,.63],h.bed-2)

    def build(self):
        s=self.s
        h=s.heat
        for k,(_,_,_,r,H,_) in stations.items():
            o=s.center(k)
            self.tipping=k if s.motion and s.motion[0]==k and s.tool=='cup' else None
            self.vessel(k,o,r,H)
            self.layer(k,o,r,s.mass[k])
            self.tipping=None
        if s.motion:
            self.toolmesh()
            for support in ('hand','flight'):
                if s.mass[support]['long_grain_rice']>.01:
                    self.layer(support,s.center(support),heads['server'][0],s.mass[support])
        for k,names in s.on.items():
            if not names:continue
            for n in names:
                pos=s.center(k)+s.pos[n]
                if n[0] in 'FSB':self.fish(n,pos,k)
                if n[0] in 'WE':self.egg(n,pos,k)
                if n[0]=='L':
                    if k=='poach' and s.mass[k]['milk']:
                        m=s.mass[k]
                        level=(m['milk']/1.03+m['exudate']+.86*m['smoked_haddock'])*1e-6/(pi*.106**2)
                        pos[2]=s.dip['free_m'] if s.dip else s.center(k)[2]+level
                    self.leaves(n,pos,0,1,h.milk,True)
                if n=='lid':self.lidmesh(pos)
        if s.jet and s.motion[0]=='jug':
            self.reserve_stream()
            return
        for i,(p,v,bundle,t) in enumerate(s.jet):
            l=bundle[0][0]
            c={'onion':[.86,.73,.49],'milk':[.995,.94,.811],'vegetable_oil':[.69,.423,.054],'long_grain_rice':bone,'turmeric':[.964,.46,.017],'parsley':[.05,.29,.04]}.get(l,[.53,.73,.83])
            if 'water' in l or l in ('milk','vegetable_oil'):
                tip=s.jet[i+1][0] if i+1<len(s.jet) else s.lip
                if i+1==len(s.jet) and not s.flow:tip=p-v*.05-[0,0,.01226]
                m=sum(g for _,g in bundle)
                length=max(.001,np.linalg.norm(p-tip))
                self.stem('wet' if l!='milk' else 'milk','jet_'+l,p,tip,np.sqrt(m*1e-6/(pi*length)),c,t)
                continue
            rng=np.random.default_rng(27+i+s.t)
            z=rng.random(72)
            d=rng.normal(0,.005,(72,3))
            d[:,2]=z*abs(v[2])*.05
            self.beads('clear' if 'water' in l else 'wet','jet_'+l,p+d,[.0025,.00135,.0032],z*6,c,h.milk if l=='milk' else 21)
