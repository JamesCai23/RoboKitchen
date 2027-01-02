"""Material coordinates shared by Hydra and the visible-surface thermometer."""
from process import *
import tissue,utensils,anatomy,filament
from functools import lru_cache
from scipy.spatial.transform import Rotation
A=np.asarray
tau=2*pi
cer=[.79,.772,.73]; steel=[.51,.54,.55];black=[.019,.024,.026];wood=[.47,.219,.074]
mats={'glaze':(.23,.0),'satin':(.33,.81),'iron':(.46,.45),'crumb':(.79,.0),'skin':(.29,.0),'wet':(.175,.0),'grain':(.53,.0),'milk':(.21,.0),'glass':(.14,.05)}
ids={1:'board',2:'pot',3:'rim',4:'lid',5:'wooden spoon',6:'stick blender',7:'blade',8:'knife',9:'jug',10:'retrieval fork',11:'ladle',12:'cream jug',13:'dispensers',14:'wash',15:'offcuts',16:'peeler',17:'waste dish',18:'prep tile',19:'oil',20:'soup',21:'bubbles',22:'steam',23:'interior puree',24:'pepper',25:'stock',26:'heat probe',27:'support'}
ids.update({113:"ladle overflow",114:"served soup jet",115:"carried soup"})
for base,label,n in [(30,'bay',4),(40,'stoneware',4),(50,'soup',4),(60,'cream',4),(70,'crust',4),(80,'crumb',4),(90,'pepper',4),(100,'jet',13),(120,'vegetable',3),(130,'peel',2)]:
    for j in range(n):ids[base+j]=label+'_'+str(j)
for i in range(9):
    for j in range(4):
        for k,l in enumerate(['skin','locule','seed','core']):ids[200+16*i+4*j+k]='tomato%d_quarter%d_%s'%(i,j,l)
for j in range(3):
    for k in range(len(tissue.dice(j)[0])):ids[1000+500*j+k]=['onion','carrot','celery'][j]+'_cell_'+str(k)
for k,n in enumerate(['oil tablespoon 1','oil tablespoon 2','sugar cup','salt cup','paste tube','pepper mill']):
    ids[140+k]=n
@lru_cache(None)
def plane(n,m):
    i=(np.arange(n-1)[:,None]*m+np.arange(m-1)).ravel()
    return np.concatenate([np.stack([i,i+1,i+m],1),np.stack([i+1,i+1+m,i+m],1)]).astype('i')
def grid(n,m):
    return np.broadcast_arrays(np.linspace(0,1,n)[:,None],np.linspace(0,1,m)[None,:])

@lru_cache(maxsize=16)
def radial(r):
    # The radius changes during pouring. Only cache functions of local
    # coordinates, never wave heights, pigment or surface temperatures.
    v,u=grid(59,133);a=u*tau
    x=r*v*np.cos(a);y=r*v*np.sin(a)
    d=np.hypot(x,y)
    return v,a,x,y,d,text(x*2,y*2),.00124*(d/r)**35,v**5
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1)
def tint(c,v):return A(c)*A(v)[...,None]
def rot(a):return A([[cos(a),-sin(a),0],[sin(a),cos(a),0],[0,0,1.]])
def tip(a):return A([[cos(a),0,sin(a)],[0,1,0],[-sin(a),0,cos(a)]])
def text(x,y):return .55*np.sin(143*x+15*y)*np.cos(37*y)+.34*np.cos(x*41-y*84)+.23*np.sin(293*x+241*y)
class Scene:
    def __init__(self):
        self.bins={}
    def mesh(self,p,c,i,T=21,m='grain',origin=0,M=None):
        n,w,_=p.shape
        if M is not None:p=p@M.T
        p=p+origin
        c=np.broadcast_to(c,p.shape);T=np.broadcast_to(T,p.shape[:2])
        self.bins.setdefault(m,[]).append((p.reshape(-1,3),plane(n,w),c.reshape(-1,3),T.ravel(),i))
    def arrays(self,topology=None):
        for mat,rows in self.bins.items():
            if len(rows)==1:
                p,t,c,k,i=rows[0]
                ids=np.broadcast_to(i,(len(t),)).astype('i',copy=False)
                if c.dtype!=np.float32 or mat!='wet' or np.isscalar(i):
                    c=np.clip(c,0,1)
                yield mat,np.asarray(p,'f'),np.asarray(t,'i'),np.asarray(c,'f'),np.asarray(k,'f'),ids
                continue
            # Retain connectivity only while the actual local index
            # objects, offsets and parent IDs match. Arrays are immutable.
            previous=None if topology is None else topology.get(mat)
            if previous and len(previous[0])==len(rows) and all(
                    t is f and len(p)==n and (i is j or
                    (np.isscalar(i) and np.isscalar(j) and i==j))
                    for (p,t,c,k,i),(f,n,j) in zip(rows,previous[0])):
                _,faces,parts=previous
            else:
                off=0;f=[];idx=[]
                for p,t,c,k,i in rows:
                    f.append(t+off);off+=len(p)
                    idx.append(np.broadcast_to(i,(len(t),)))
                faces=np.concatenate(f,dtype='i')
                parts=np.concatenate(idx,dtype='i')
                if topology is not None:
                    topology[mat]=([(t,len(p),i) for p,t,c,k,i in rows],faces,parts)
            x=np.concatenate([r[0] for r in rows],dtype='f')
            c=np.concatenate([r[2] for r in rows],dtype='f')
            np.clip(c,0,1,out=c)
            yield mat,x,faces,c,np.concatenate([r[3] for r in rows],dtype='f'),parts
    def turn(self,p,profile,c,i,T=21,m='glaze',N=64,M=None,scale=(1,1,1),spout=0):
        r,z=A(profile).T;r=r[:,None];z=z[:,None];a=np.linspace(0,tau,N+1)[None,:]
        w=1+spout*np.exp(-16*(1-np.cos(a)))*((z-z.min())/(np.ptp(z)+1e-8))**4
        self.mesh(xyz(r*np.cos(a)*w,r*np.sin(a),z)*scale,c,i,T,m,p,M)
    @staticmethod
    @lru_cache(None)
    def unit_oval(N):
        a,b=grid(N//2+1,N+1);a=a*pi-pi/2;b=b*tau
        return xyz(np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a))
    def oval(self,p,r,c,i,T=21,m='grain',N=14,M=None):
        self.mesh(self.unit_oval(N)*r,c,i,T,m,p,M)
    def tube(self,path,r,c,i,T=21,m='satin',N=10):
        path=A(path);d=np.gradient(path,axis=0)
        def unit(v):return v/np.maximum(1e-10,np.linalg.norm(v,axis=1,keepdims=True))
        u=unit(np.cross(d,[0,0,1] if np.ptp(path[:,2])<.6*np.max(np.ptp(path,axis=0)) else [0,1,.01]))
        v=unit(np.cross(d,u));a=np.linspace(0,tau,N+1)[None,:,None]
        self.mesh(path[:,None,:]+A(r).reshape(-1,1,1)*(np.cos(a)*u[:,None,:]+np.sin(a)*v[:,None,:]),c,i,T,m)
    def tile(self,p,rx,ry,thick,i,M=None):
        h,w=grid(64,86);x=(2*w-1);y=(2*h-1)
        g=.07*np.sin(92*y+2*np.sin(5*x+y))+.04*np.sin(213*y+8*x)+.03*text(x,y)
        self.mesh(xyz(x*rx,y*ry,0),tint([.543,.312,.15],1+g),i,21,'grain',p,M)
        a=np.linspace(0,tau,85)[None,:];f=lambda x:np.sign(x)*abs(x)**.083
        sc=A([.989,1.,1.,.999])[:,None]
        self.mesh(xyz(f(np.cos(a))*sc*rx,f(np.sin(a))*sc*ry,A([-thick,-thick+.002,-.001,0])[:,None]),wood,i,21,'grain',p,M)
    def pan(self,s):
        p=s.pot;T=s.hotplate
        self.handle_slices=[]
        self.turn(p,[(0,-.008),(.101,-.008),(.109,-.007),(.112,-.003),(.113,.002),(.113,.11),(.114,.115),(.116,.118),(.116,.120),(.111,.12),(.108,.114),(.108,.006),(.106,.002),(.102,0),(0,0)],steel,2,T,'satin',110)
        self.turn(p,[(.112,.115),(.115,.119),(.115,.121),(.112,.122),(.11,.121),(.11,.119)], [.66,.66,.65],3,T,'satin',110)
        for sign in [-1,1]:
            first=sum(len(row[0]) for row in self.bins['satin'])
            self.tube(p+A([[sign*x,y,z] for x,y,z in [(.107,-.044,.081),(.145,-.04,.096),(.152,-.035,.099),(.154,-.026,.101),(.154,.026,.101),(.152,.036,.099),(.145,.04,.096),(.107,.044,.081)]]),.005,steel,3,T*.77+5)
            self.handle_slices.append(slice(first,first+len(self.bins['satin'][-1][0])))
            for y in (-.04,.04):self.oval(p+[sign*.103,y,.082],[.004,.005,.005],steel,3,T,'satin')
    def cover(self,s):
        q=s.d['lid'].p
        self.turn(q,[(.107,-.002),(.117,0),(.117,.005),(.112,.007),(.108,.007),(.105,0)],steel,4,s.lidT,'satin')
        self.turn(q,[(.11,.004),(.096,.009),(.066,.014),(.032,.018),(0,.019)], [.33,.42,.43],4,s.lidT,'glass',86)
        self.tube(q+A([[-.035,0,.016],[-.031,0,.035],[-.024,0,.038],[.024,0,.038],[.031,0,.035],[.035,0,.016]]),.0047,steel,4,s.lidT,'satin')
        if s.lidT>35:
            offsets,local,faces,col=self.drops()
            p=(local+(q+offsets)[:,None,:]).reshape(-1,3)
            self.bins['wet']=[(p,faces,col,np.full(len(p),s.lidT),4)]
    @staticmethod
    @lru_cache(1)
    def drops():
        # Same seeded local positions and surface profile as the live lid.
        offsets=[]
        for x,y in np.random.default_rng(27).uniform(-.10,.10,(180,2)):
            z=.019-1.17*(x*x+y*y)
            if z>.007:offsets.append((x,y,z))
        local=Scene.unit_oval(6).reshape(-1,3)*[.0016,.0015,.0009]
        col=np.broadcast_to([.59,.61,.59],(len(offsets)*len(local),3))
        return np.array(offsets),local,oval_faces(6,len(offsets)),col
    def supports(self):
        self.turn([1.79,.234,.93],[(.03,0),(.032,.038),(.03,.044),(0,.044)],cer,17,21,'glaze',42,scale=(.75,2.85,1))
        self.turn([1.258,.428,.929],[(.09,0),(.093,.057),(.115,.059),(.113,.06),(0,.06)],black,27,21,'iron')
    def spoon(self,s):
        p=s.d['spoon'].p
        self.oval(p+[0,0,.029],[.022,.009,.032],wood,5,s.bulk if s.mix else 21,'grain',22)
        self.tube(p+A([[0,0,.052],[0,.007,.094],[0,.019,.216],[0,.022,.262],[0,.022,.264]]),[.008,.005,.008,.009,.001],wood,5,27,'grain')
    def blender(self,s):
        p=s.d['blade'].p
        T=s.bladeT
        self.turn(p,[(.029,.001),(.029,.006),(.026,.017),(.023,.025),(.015,.029),(.009,.04),(.008,.162),(.013,.169)],steel,6,np.array([T,T,T,T,T,.7*T+.3*s.shaftT,s.shaftT,s.shaftT])[:,None],'satin',48)
        self.turn(p,[(.013,.149),(.021,.158),(.021,.171),(.026,.192),(.028,.241),(.024,.274),(.02,.284),(.004,.287),(0,.287)],black,6,21,'iron')
        self.oval(p+[0,-.025,.239],[.009,.004,.017],[.21,.24,.24],6,21,'satin')
        self.turn(p,[(.025,.19),(.026,.192),(.026,.196)],steel,6,21,'satin')
        self.oval(p+[0,0,.008],[.026,.004,.0018],steel,7,T,'satin',14,rot(s.spinphase))
        for a in np.arange(5)*tau/5:self.oval(p+[.028*cos(a),.028*sin(a),.008],[.0015,.004,.006],black,7,T,'iron',10,rot(a))
    def fork(self,s):
        p=s.d['fork'].p
        for side in [-1,1]:
            self.tube(p+A([[.001*side,0,0],[.006*side,0,.047],[.001*side,0,.15]]),.0018,steel,10,21,'satin')
    def ladle(self,s):
        d=s.d['ladle'];p=d.p;M=tip(d.tilt)
        self.mesh(scoop.profile(np.linspace(0,tau,scoop.N+1)),steel,11,s.ladleT,'satin',p,M)
        self.tube(p+A([[-.073,0,.012],[-.081,0,.035],[-.084,0,.131],[-.094,0,.237]])@M.T,.0055,steel,11,28,'satin')
        if s.cup.sum()>.0001:
            fill=scoop.surface(d,s.cup.sum())
            if fill is not None and len(fill)>1:
                self.mesh(fill,[.74,.143,.02],115,s.ladleT,'wet',p,M)
            scoop.overflow(self,s,d,M,[.74,.143,.02])
    def pitchers(self,s):
        for name,r,h,i in [('stock',.058,.147,9),('cream',.029,.064,12)]:
            d=s.d[name];M=tip(d.tilt);q=d.p-M@[1.24*r,0,h]
            self.turn(q,[(0,0),(.84*r,0),(.96*r,.004),(r,h-.006),(r,h),(.93*r,h),(.89*r,.007),(0,.007)],cer,i,21,'glaze',54,M,spout=.24)
            a=np.linspace(0,pi,18)
            self.tube(q+xyz(-r*(.89+.68*np.sin(a)),0,h*(.52+.34*np.cos(a)))@M.T,.0045,cer,i,21,'glaze')
            j={'oil':oil,'cream':cream,'stock':stock}[name]
            if s.reserve[j]>.01:
                z=.008+.86*h*s.reserve[j]/mass[j]
                self.oval(q+M@[0,0,z],[r*.9,r*.9,.002],cer if j==cream else [.69,.36,.026],100+j,9 if j==cream else (89 if j==stock else 21),'wet',30,M)
    def dispensers(self,s):
        utensils.doses(self,s,tip)
    def knives(self,s):
        utensils.blades(self,s)
        for name,c in [('wash',steel),('sense',wood)]:
            p=s.d[name].p
            self.turn(p,[(0,0),(.007,0),(.008,.022),(.018,.035),(.019,.082),(.016,.092),(0,.095)],c,14 if name=='wash' else 13,21,'glaze')
        p=s.d['knife'].p
        M=rot(pi/2 if getattr(s,'attack_axis',0)==1 else 0.)
        if getattr(s,'attack_axis',0)==2 and s.current in range(9) and not s.bed.present.any():
            self.turn(p,[(0,0),(.009,.015),(.009,.047),(.007,.05),(0,.05)],steel,8,21,'satin')
        else:
            for d in (-1,1):
                self.mesh(A([[[-.043,.0001*d,0],[.038,.0001*d,0],[.044,0,.007]], [[-.043,.001*d,.014],[.038,.001*d,.012],[.049,0,.013]], [[-.043,.0012*d,.042],[.016,.001*d,.034],[.049,0,.013]]]),steel,8,21,'satin',p,M)
        self.oval(p+M@[-.074,0,.036],[.049,.008,.011],black,8,21,'iron',18,M)
        if s.rinse:
            q=s.d['wash'].p
            for j in range(8):
                a=j*.785
                self.tube([q,q+[.009*cos(a),.009*sin(a),-.035],q+[.018*cos(a),.018*sin(a),-.074]],.00067,[.44,.63,.68],14,20,'glass',5)
    def bread_local(self,j):
        p=0;M=None
        r=np.random.default_rng(330+j)
        # Cut sourdough, continuous scalloped crown, crust bevel, alveoli in the crumb.
        t,w=grid(91,157);a=w*tau
        rad=1+.085*np.sin(3*a+j)+.044*np.sin(5*a-j)+.023*np.sin(9*a+2*j)+.012*np.cos(19*a)
        # Four cuts along the same rustic loaf. Shoulder, scoring,
        # blister pattern and crumb openness vary along its length.
        ex=[.83,1.12,.96,.76][j]
        skew=[-.14,.06,.16,-.06][j]
        contour=lambda v:np.sign(v)*abs(v)**ex
        x=[.036,.033,.035,.037][j]*t*rad*contour(np.cos(a))
        y=[.051,.054,.053,.049][j]*t*rad*contour(np.sin(a))
        x+=skew*y+.003*t*np.sin(2*a+j)
        y+=.004*t*np.sin(3*a-j)
        x*=1+.13*y/.055*(-1 if j%2 else 1)
        u=x/.035;v=y/.055;grain=text(u,v)
        pore=np.zeros_like(t)
        for _ in range([86,141,109,97][j]):
            X,Y=r.uniform(-.85,.85,2)
            size=r.uniform(.018,.051)*(1.85 if r.random()<.11 else 1.)
            pore+=np.exp(-((u-X+.25*(v-Y))/(size*r.uniform(.7,1.9)))**2-((v-Y)/(size*r.uniform(.56,1.38)))**2)
        toast=[.79,.29,.51,.17][j]
        grain+=.21*r.normal(size=t.shape)
        z=.009+.00043*grain+.0012*np.sin(2*u+3*v+j)-np.minimum(.0045,pore*.0026)
        c=tint([.91,.743,.473],np.clip(1+.12*grain-.55*pore-.19*toast,.20,1.12))
        c*=1-(toast*(.5+.5*np.sin(8*u+3*v+j))+.33*t**8)[...,None]*np.array([.08,.23,.39])
        self.mesh(xyz(x,y,z),c,80+j,21,'crumb',p,M)
        layers=np.array([.0,.92,1.04,1.075,1.045,1.0])[:,None]
        h=np.broadcast_to(A([-.011,-.011,-.009,.003,.008,.01])[:,None],(6,len(a[0]))).copy();h[-1]=z[-1]
        rough=r.uniform(.68,1.4,h.shape)+.20*np.sin(13*a[:1])
        self.mesh(xyz(x[-1]*layers,y[-1]*layers,h),tint([.376,.112,.023],rough*(1.+.19*np.cos(4*a[:1]-j))),70+j,21,'crumb',p,M)
    def quarter(self,i,j,trim):
        R0=R[i];a,b=grid(24,21)
        idx=200+i*16+j*4
        ang=(j+b)*pi/2;z=-np.cos(pi*a);w=np.sin(pi*a)
        def shell(z,w,ang):return tissue.shell(i,z,w,ang)
        ma=(0.,0.,trim)
        q0=A([cos((j+.5)*pi/2),sin((j+.5)*pi/2),0])
        origin=np.zeros(3);L=np.eye(3);soft=0.
        fruit=shell(z,w,ang)
        # Core cutter opens the stem socket through the upper shoulder.
        fruit[...,2]-=.011*ma[2]*np.maximum(0,1-w/.295)*(z>0)
        v=1+.071*text(w*np.cos(ang),w*np.sin(ang))+.09*np.sin(3*ang+i)+.044*np.sin(i*4)
        c=tint([.627,.023+.013*soft,.009],v)
        c[...,1]+=.046*np.exp(-8*w*w)*(z>0)
        T=np.broadcast_to(z,fruit.shape[:2])  # template stores axial coordinate
        self.mesh(fruit,c,idx,T,'skin',origin,L)
        # Wet locules with a lobed depression between the pale septa. Shared planes
        # use the same seed coordinates for both opposing faces.
        for side in (0,1):
            anatomy.cut(self,i,(j+side)%4,side,*grid(37,32),ma,origin,L,idx+1,21)
        if ma[2]<.99:
            W=R0*xyz(.21*b*np.cos(ang),.21*b*np.sin(ang),1.27+.39*a)
            self.mesh(W,[.66,.32,.10],idx+3,21,'grain',origin,L)
            self.oval(origin+L@(R0*A([.078*q0[0],.078*q0[1],1.665])),[.0035,.0032,.00125],[.15,.087,.023],idx+3,21,'grain',10,L)
    def vegetables(self,s,i,p,M,inside):
        tissue.veggie_mesh(self,s,i,p,M,inside)
    def remnants(self,s):
        for i,k in s.removed:
            pos=A([.338+.014*(i%4),.303+.024*(i//4),.925]) if k=='tray' else s.d[k].p+[0,0,.005]
            if i<9:self.oval(pos,[.007,.007,.009],[.44,.123,.027],15)
            else:
                if k=='tray':pos=A([.355,.291+.044*(i-9),Z+.002])
                for a in range(6):
                    x,y=grid(19,5)
                    skin=xyz(.046*(x-.5)+.002*np.sin(a+x*8),.009*(y-.5)+.004*(a-2),.0017*a+.002*np.sin(y*3+5*x+a))
                    self.mesh(skin,[.57,.238,.035] if i==9 else [.745,.107,.007],15,21,'grain',pos)
    def leaves(self,s):
        for j,p in enumerate(s.bay_p):
            a,b=grid(13,11)
            x=(a-.5)*.028;y=(b-.5)*.018*np.sin((a+(j%2))*.5*pi)
            if j%2:y=(b-.5)*.018*np.cos(a*.5*pi)
            z=.00087*np.cos(a*pi*2)+.0006*np.cos(b*tau)
            self.mesh(xyz(x,y,z),tint([.152,.181,.031],1+.14*text(a,b)+.45*np.exp(-240*(b-.5)**2)),30+j,s.surface if s.bay_state[j]=='floating' else 21,'grain',p,rot(j*1.38 if s.bay_state[j]!='whole' else 0))
    def broth(self,s,p,r,i,T,center,rough,spin,hot,pep,depth):
        # Free-surface waves, vortex, meniscus and a cooler evaporating rim.
        v,a,x,y,dist,turbulence,rim_height,rim_gradient=radial(r)
        if i==20 and s.bowl_index>=0 and s.stage.startswith(('dip','scoop','lift')):
            ladle=s.d['ladle']
            if p[2]>ladle.p[2]+scoop.heel(ladle.tilt):
                x,y=scoop.annulus(ladle,p,v,a,x,y)
                v=np.hypot(x,y)/r
                turbulence=text(x*2,y*2)
                rim_height=.00124*v**35;rim_gradient=v**5
        d=np.hypot(x-center[0],y-center[1]) if i==20 else dist
        phase=s.t*13
        h=streams.waves(rim_height,turbulence,rough,phase,d,spin)
        grad=T-1.35*rim_gradient+np.minimum(1,rough)*turbulence*.9
        if i==20:
            # Pigment and specular variation come from actual suspended solids.
            f=min(1,s.pan[0]/250)
            emuls=min(1.,s.bladeJ/2500.)
            c=A([.46,.214,.015])*(1-f)+A([.736,.059+.091*emuls,.009+.008*emuls])*f
            if not f:c[0]+=.23*s.coat
            grad+=np.clip(s.bulk-T,-5,5)*(1-v)*.62
        else:c=A([.762,.154,.0135])
        c=tint(c,1+(.055+.12*rough)*turbulence+.044*np.sin(4*a+38*v-s.yaw)*rough)
        self.mesh(xyz(x,y,h),c,i,grad,'wet',p)
        if int(pep):
            px,tri=pepper_mesh(i,float(r),int(pep))
            self.bins.setdefault('grain',[]).append((px+p,tri,
                   np.broadcast_to([.032,.011,.005],px.shape),np.full(len(px),T),24 if i==20 else i+40))
        bubbles=int(95*hot)
        if bubbles:
            k=np.arange(bubbles)
            a=k*2.39996+s.yaw*.25
            rho=.084*np.sqrt((k*19%97)/97)
            b=(s.t*3.8+k*.23)%1
            q=p+xyz(rho*np.cos(a),rho*np.sin(a),-.00027)
            rad=.001+.003*b
            pts=Scene.unit_oval(8).reshape(-1,3)*xyz(rad,rad,.0029*np.sin(pi*b))[:,None,:]+q[:,None,:]
            col=tint([.829,.208,.018],.8+.2*b)
            self.bins.setdefault('wet',[]).append((pts.reshape(-1,3),oval_faces(8,bubbles),
               np.repeat(col,pts.shape[1],axis=0),np.full(pts.shape[0]*pts.shape[1],s.bulk),21))
    @staticmethod
    @lru_cache(maxsize=1)
    def stoneware():
        self=Scene()
        for j,p in enumerate(B):
            T=21
            self.turn(p,[(0,0),(.046,0),(.049,.002),(.05,.004),(.056,.007),(.067,.016),(.081,.037),(.093,.064),(.094,.069),(.093,.072),(.091,.073),(.089,.072),(.088,.068),(.047,.009),(0,.009)],cer,40+j,T,'glaze',90)
            self.turn(p,[(.091,.0729),(.0913,.07315),(.0917,.0731),(.0918,.0727)], [.37,.44,.42],40+j,T,'glaze',90)

        return self.bins['glaze']
    def service(self,s,helper=None):
        self.bins['glaze']=[(p,t,c,np.full_like(k,s.wall[i-40],dtype=float),i)
                            for p,t,c,k,i in self.stoneware()]
        if helper is None or not all(map(len,s.film)):
            self.bowls(s,0,4)
            return
        # Independent wet surfaces. Merge in order, preserving original
        # indices, endpoint caps, pepper, wave and temperature samples.
        second=Scene()
        job=helper.submit(second.bowls,s,2,4)
        try:self.bowls(s,0,2)
        finally:job.result()
        for mat,rows in second.bins.items():self.bins.setdefault(mat,[]).extend(rows)
    def bowls(self,s,first,end):
        for j in range(first,end):
            p=B[j]
            g=s.portion[j].sum()-s.portion[j,6];z=waterline(g)
            if g<=0:continue
            q=p+[0,0,.009+z]
            self.broth(s,q,.047+.70*z,50+j,s.T[j],[0.,0.],min(1,s.splash[j]*11),0,0,min(43,s.portion[j,pepper]*600),z)
            filament.film(self,s,j)
    def liquid(self,s):
        if s.liquid()>1e-5:
            center=s.d['blade'].p-s.pot if s.head else s.d['spoon'].p-s.pot
            self.broth(s,s.pot+[0,0,s.liquid()],.1078,20,s.surface,center,min(1.,s.mix+.33*s.boil),s.spin,s.boil,135*s.pan[pepper],s.liquid())
        for k,g,x,y,z,work,t0 in s.deposit:
            if k==paste:
                f=np.exp(-max(0,s.stirwork-work)*6)
                if f>.04:
                    self.oval(s.pot+[x,y,z+.001],[.007*f,.006*f,.0045*f],[.343,.012,.002],108,s.bulk-(s.bulk-21)*exp(-.45*(s.t-t0)),'wet',12)
            elif s.t-t0<3:
                for h in range(6):
                    self.oval(s.pot+[x+.006*sin(h*5+t0),y+.006*cos(h*4),z+.00038],[.00076,.00046,.00053],black if k==pepper else cer,100+k,s.surface,'grain',6)
        filament.render(self,s)
        for n,(g,p,v,T,j) in enumerate(s.jet):
            key=int(np.argmax(g))
            c={oil:[.64,.41,.023],stock:[.79,.431,.037],cream:[.93,.84,.71],paste:[.351,.012,.003],salt:cer,pepper:black,sugar:cer}.get(key,[.758,.136,.021])
            r=max(.00069,min(.017,sqrt(g.sum()*1e-6/(pi*.05*lens(v)))))
            src=s.d[{cream:'cream',oil:('oil2' if s.nozzle=='oil2' else 'oil'),stock:'stock',paste:'paste',salt:'salt',sugar:'sugar',pepper:'pepper'}.get(key,'ladle')].p
            if n+1<len(s.jet):src=s.jet[n+1][1]
            elif lens(src-p)<.0001 or (s.nozzle is None and key in (oil,sugar,pepper,salt,paste)):
                src=p-v*.025
            if key not in (salt,pepper,sugar) and lens(src-p)<.115:
                self.tube([p,.5*(p+src)+[0,0,.001],src],[r,r*1.08,r*1.27],c,100+key,T,'wet',10)
            else:
                for k in range(5):
                    self.oval(p+[.011*sin(16*k),.008*cos(k),.003*k],[r,r,r*1.4],c,100+key,T,'wet',8)

@lru_cache(None)
def oval_faces(n,count):
    q=(n//2+1)*(n+1)
    return (plane(n//2+1,n+1)+np.arange(count,dtype='i')[:,None,None]*q).reshape(-1,3)

@lru_cache(maxsize=32)
def pepper_mesh(i,r,count):
    rng=np.random.default_rng(32+i)
    points=[]
    for k in range(count):
        a=rng.uniform(0,tau);rho=r*sqrt(rng.uniform(.0,.89))
        pos=A([rho*cos(a),rho*sin(a),.00023])
        shape=Scene.unit_oval(6)*[rng.uniform(.00043,.00124),.00049,.00029]
        points.append(shape.reshape(-1,3)@rot(7*a).T+pos)
    return np.concatenate(points),oval_faces(6,count)

def view(name,s):
    # fixed focal length / horizontal filmback = 0.875
    angles={'prep':([.687,.216,.964],.877,.76),
            'cut':([.704,.118,.964],.247,.59),
            'arom':(prep[s.current]+[0.,0.,.027],.264,.84),
            'veg':([.542,.201,.948],.424,1.23),
            'delivery':([1.629,.221,1.085],.484,.87),
            'dose':([1.629,.241,1.093],.427,1.017),
            'pan':([1.629,.241,1.014],.332,1.32),
            'probe':([1.629,.241,1.060],.322,.986),
            'pot':([1.629,.241,1.025],.505,1.15),
            'retrieve':([1.678,.241,1.016],.536,1.07),
            'blade':([1.63,.24,1.065],.541,.89),
            'table':([2.157,.231,.946],.871,.98),
            'intake':(s.pot+[.014,0,.038],.343,1.245),
            'pour':(B[3]+[0.,0.,.11],.373,.61),
            'drizzle':(B[0]+[0,0,.083],.283,.56),
            'portion':([1.942,.125,.979],.438,.96),
            'detail':([1.934,.119,.978],.365,1.04)}
    target,width,el=angles[name];d=.875*width
    back=A([.065,-cos(el),sin(el)])
    if name=='intake':back=A([.83*cos(el),-.557*cos(el),sin(el)])
    if name=='delivery':back=A([.91*cos(el),.414*cos(el),sin(el)])
    back/=lens(back);right=np.cross([0,0,1.],back);right/=lens(right)
    mat=np.eye(4);mat[:3,:3]=A([right,np.cross(back,right),back]);mat[3,:3]=A(target)+d*back
    return mat
