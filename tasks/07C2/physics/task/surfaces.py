"""The same triangle buffers feed USD, depth registration, and part/temperature interpolation."""
from kitchen import *
from foliage import intact, strands, unbroken
from functools import lru_cache
@lru_cache(120)
def topology(n,a,b):
    grid=np.arange(n*a*b,dtype=np.int32).reshape(n,a,b)
    i=grid[:,:-1,:-1].ravel()
    return np.stack((i,i+1,i+b+1,i,i+b+1,i+b),1).reshape(-1,3)
def stack(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),-1)
def grid(s):return np.linspace(0.,1.,s)
def each(t):return np.asarray(t).reshape(-1,1,1)
def sp(x,k):return np.sign(x)*abs(x)**k
def ribbonframe(p):
    d=unit(np.gradient(p,axis=1))
    side=unit(np.cross(d,A([.16,.18,1.])))
    return side,unit(np.cross(side,d))
steel=[.44,.425,.40];iron=[.039,.027,.02];ivory=[.79,.737,.631];brass=[.40,.202,.073]
offwhite=[.68,.65,.596]
sugar=[.57,.272,.067];wine=[.116,.001,.011]
colour=dict(brown_sugar=sugar,cider_vinegar=[.64,.18,.016],red_wine=wine,butter=[.90,.604,.184],salt=ivory,black_pepper=iron)
materials=dict(skin=(.406,0),wax=(.365,0),wet=(.115,0),steel=(.23,.9),bark=(.57,.02),wood=(.51,0),glaze=(.218,.02),broth=(.093,.015),tissue=(.32,0),glass=(.094,.29))
names={1:'beech',2:'walnut',3:'pan',4:'dish',5:'lid',6:'condensed_water',7:'knife',8:'spoon',9:'core_q0',10:'cinnamon',11:'liquor',12:'maple_rest',13:'core_q1',14:'core_q2',15:'core_q3',16:'offcut_sockets'}
for i,n in enumerate(colour):
    names[20+i]=n+'_vessel';names[30+i]=n

@lru_cache(1)
def maple_handle():
    # Closed, indexed grip with a rounded shoulder and end grain. Use the
    # same rim vertices on the shaft and cap, including at the angular seam.
    axis=A([-.064,0.,.235])
    w=unit(axis)
    n=40
    theta=np.arange(n)*2*pi/n
    side=stack(w[2]*np.cos(theta),np.sin(theta),-w[0]*np.cos(theta))
    length=np.linalg.norm(axis)
    u=grid(44)*(1-.0018/length)
    bevel=grid(8)[1:]*pi/2
    z=np.r_[length*u,length-.0018+.0018*np.sin(bevel),np.full(13,length)]
    radius=np.r_[.006+.0025*u-.002*np.exp(-65*u),.0067+.0018*np.cos(bevel),np.linspace(.0062,.00045,13)]
    root=A([0.,0.,.018])
    rings=root+z[:,None,None]*w+radius[:,None,None]*side
    pts=np.vstack((rings.reshape(-1,3),root,root+axis))
    # A small offset in the growth rings carries the shaft grain over the end.
    grain=np.sqrt((radius[:,None]*np.cos(theta)+.0024)**2+
                  (.86*radius[:,None]*np.sin(theta)+.0008*np.sin(z[:,None]*55))**2)
    tone=1+.055*np.sin(4700*grain)+.025*np.cos(9200*grain+z[:,None]*17)
    tone[z>=length-1e-9]*=.93
    col=np.r_[tone.ravel(),.96,.95][:,None]*[.41,.198,.071]
    a=np.arange(len(z)*n,dtype=np.int32).reshape(-1,n)
    b=np.roll(a,-1,axis=1)
    tri=lambda i,j,k:np.stack(np.broadcast_arrays(i,j,k),-1).reshape(-1,3)
    faces=np.vstack((tri(a[:-1],b[:-1],b[1:]),tri(a[:-1],b[1:],a[1:]),
                     tri(b[0],a[0],len(pts)-2),tri(a[-1],b[-1],len(pts)-1)))
    return pts,col,faces.astype(np.int32)

class Mesh:
    def __init__(self):self.groups={}
    def add(self,group,id,p,c,t=20):
        if p.ndim==3:p=p[None]
        n,a,b,d=p.shape
        if not n:return
        assert d==3
        faces=topology(n,a,b)
        part=np.broadcast_to(np.asarray(id,dtype=np.int32).reshape(-1,1),(n,len(faces)//n)).reshape(-1)
        p0=np.broadcast_to(c,p.shape)
        T=np.broadcast_to(t,p.shape[:-1])
        self.groups.setdefault(group,[]).append((p.reshape(-1,3),p0.reshape(-1,3),faces,T.ravel(),part))
    def finish(self):
        out={}
        for g,b in self.groups.items():
            v,c,f,t,id=zip(*b)
            off=np.cumsum([0]+[len(x) for x in v[:-1]])
            out[g]=(np.concatenate(v)+origin,np.concatenate(c).astype('f'),np.ascontiguousarray(np.concatenate([a+j for j,a in zip(off,f)]),dtype=np.int32),np.concatenate(t),np.concatenate(id))
        return out
    def profile(self,group,id,f,rz,c,t=20,n=80):
        a=grid(n+1)*2*pi
        r,z=A(rz).T[:,:,None]
        p=stack(r*np.cos(a),r*np.sin(a),z)
        self.add(group,id,world(p,f),c,t)
    def balls(self,g,id,xyz,r,c,t=20,s=9,power=1.,var=0.):
        x=np.asarray(xyz).reshape(-1,3)
        if not len(x):return
        a=grid(s*2+1)[None,:]*2*pi
        b=(grid(s+1)[:,None]-.5)*pi
        p=sp(stack(np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)),power)
        r=np.broadcast_to(r,x.shape)
        B=p[None]*r[:,None,None,:]
        m=1+var*np.sin(5*a+.6+3*b)*np.cos(7*b-3*a)
        self.add(g,id,x[:,None,None,:]+B*m[...,None],np.broadcast_to(c,x.shape)[:,None,None,:]*(1+(m[...,None]-1)*.8),each(t))
    def tube(self,g,id,c,r,col,t=20,s=12):
        if c.ndim==2:c=c[None]
        u,v=ribbonframe(c)
        a=grid(s+1)[None,None,:,None]*2*pi
        p=c[:,:,None]+np.broadcast_to(r,c.shape[:2])[:,:,None,None]*(u[:,:,None]*np.cos(a)+v[:,:,None]*np.sin(a))
        self.add(g,id,p,col,t)
    def board(self,i,b,r):
        a=grid(141)*2*pi
        u=sp(np.cos(a),.106);v=sp(np.sin(a),.106)
        x=np.r_[0.,np.linspace(.01,r-.004,62),r-.001,r,r,r-.002,0][:,None]
        z=np.zeros_like(x);z[-5:,0]=[-.001,-.003,-.013,-.016,-.016]
        p=stack(u*x,v*x,z)
        X,Y=p[:,:,0],p[:,:,1]
        c=(.96+.09*np.sin(1120*X+17*Y+np.sin(55*Y))+.12*np.sin(340*X+7*np.sin(7*Y))+.053*np.sin(3100*X+24*Y))
        self.add('wood',i,world(p,b.q),c[...,None]*([.467,.226,.076] if i==1 else [.245,.116,.043]))
    def vessel(self,k):
        p=k.pan.q;T=k.metal
        self.profile('steel',3,p,[(0,-.006),(.128,-.006),(.139,-.004),(.143,.003),(.143,.109),(.146,.112),(.146,.114),(.144,.115),(.140,.115),(.14,.009),(.137,.003),(.129,0),(0,0)],steel,T,112)
        self.profile('steel',3,p,[(.1431,.009),(.1433,.010),(.1433,.102),(.1431,.103)], [.45,.184,.086],T,112)
        t=grid(32)
        handle=stack(-.141-.201*t,0,.083+.04*t+.006*np.sin(pi*t))
        self.tube('steel',3,world(handle,p),.012+.005*np.exp(-25*t),steel,T,18)
        self.tube('bark',3,world(handle[9:],p),.014+.002*t[9:],iron,20+.31*(T-20),20)
        for y in [-.012,.012]:self.balls('steel',3,world(A([-.139,y,.086]),p),.0045,steel,T)
        d=k.dish
        self.profile('glaze',4,d,[(0,-.008),(.104,-.008),(.107,-.006),(.125,-.005),(.132,.002),(.161,.067),(.162,.073),(.16,.077),(.157,.0775),(.155,.075),(.151,.064),(.125,.006),(.12,.001),(.113,0),(0,0)],ivory,20+.22*k.served*(k.temp.mean()-20),120)
        self.profile('glaze',4,d,[(.159,.0775),(.158,.078),(.156,.0774)],[.088,.136,.124])
        f=k.lid.q
        self.profile('steel',5,f,[(.144,0),(.147,0),(.148,.003),(.147,.006),(.137,.008),(.128,.009),(.127,.004),(.14,.003),(.144,0)],steel,k.lidT)
        self.profile('glass',5,f,[(.13,.005),(.11,.012),(.075,.018),(.04,.022),(0,.024)],[.165,.182,.169],k.lidT)
        self.tube('steel',5,world(A([[-.031,0,.021],[-.031,0,.044],[-.027,0,.048],[.027,0,.048],[.031,0,.044],[.031,0,.021]]),f),.0054,steel,k.lidT)
        self.condensation(k)
    def condensation(self,k):
        f=k.lid.q
        if k.cond>.001:
            i=np.arange(370)
            a=2.399*i;r=.124*np.sqrt((i+.3)/370.)
            drops=world(stack(r*np.sin(a),r*np.cos(a),.024-.019*(r/.13)**1.8),f)
            self.balls('broth',6,drops,(k.cond/1.e6/370*.24)**(1/3)*(.76+.34*np.cos(i[:,None]*8.91)),[.33,.354,.34],k.lidT,s=3)
    def blade(self,k):
        q=k.knife.q
        a=grid(44)
        x=-.109+.218*a
        blade=(.038-.006*a)*np.minimum(1.,np.sqrt((1-a)*6))
        # Thin stainless edge ground to a wedge. The horizontal knife runs in a height guide.
        p=stack(x[:,None],A([0.,-.00115,-.00115,.00115,.00115,0.]),blade[:,None]*[0,.25,1,1,.25,0])
        def orient(p):
            x,y,z=p[...,0],p[...,1],p[...,2]
            a,b=k.angle
            z=z*(1-.68*sin(b)**2)
            v=cos(b)*y-sin(b)*z
            return q[:3]+stack(x*cos(a)-v*sin(a),x*sin(a)+v*cos(a),sin(b)*y+cos(b)*z)
        self.add('steel',7,orient(p),steel)
        handle=stack(-.107-.116*a,0,.028+.002*np.cos(5*a))
        self.tube('bark',7,orient(handle),.009+.003*np.sin(a*4)**2,[.063,.022,.009])
        for t in [2,17,33]:self.balls('steel',7,orient(handle[t]),[.003,.012,.003],steel)
    def tools(self,k):
        self.blade(k)
        self.utensils(k)
        self.stem(k)
    def utensils(self,k):
        s=k.spoon.q[:3]
        self.profile('glaze',12,A([-.36,-.31,-.010,0]),[(0,0),(.037,0),(.039,.003),(.028,.069),(.026,.071),(.024,.066),(.022,.004),(0,.004)],[.198,.193,.14])
        u=(grid(33)-.5)*pi;v=grid(45)*2*pi
        rx,ry,rz,centre,curve=SPOON_SHAPE
        x=rx*np.cos(u[:,None])*np.cos(v)
        p=stack(x,ry*np.cos(u[:,None])*np.sin(v)+curve*(x/rx)**2,rz*np.sin(u[:,None])+centre)
        self.add('wood',8,s+p,A([.52,.268,.095])*(1+.12*np.cos(1700*x+65*p[:,:,2]))[:,:,None],k.toolT)
        pts,col,faces=maple_handle()
        self.groups['wood'].append((s+pts,col,faces,np.full(len(pts),k.toolT),np.full(len(faces),8,np.int32)))
        # Rolled bark, open spiral ends, longitudinal grooves.
        t=np.linspace(0,pi*4.9,49)
        u=grid(21)[:,None]
        r=.0021+.0039*t/t[-1]+.00028*np.sin(5*t+2*u)
        p=stack(-.039+.078*u+.00065*np.sin(t*8+u),np.cos(t)*r,np.sin(t)*r)
        self.add('bark',10,k.stick.q[:3]+p,A([.34,.096,.021])*(.82+.23*np.sin(6*t+u*7)+.17*np.cos(19*t+u*4))[:,:,None],k.spiceT)
    def stem(self,k):
        # The inner leaf is also the outer pith boundary. Preserve those
        # coordinates on the cut faces and through all four extractions.
        h=k.heads[0]
        inside=unbroken(h)[1]
        for j,part in enumerate(k.pith_ids):
            sel=(h.quad==j)&(h.layer==0)&(h.iz>=k.core_band)
            patches=inside[sel]
            shell=np.concatenate((patches[:,:-1].reshape(-1,37,3),patches[-1,-1:]))
            shell[...,2]-=h.H
            root=k.cores[j].q[:3]
            a=(grid(37)+j)*pi/2
            u=1.+shell[:,:,2]/k.core_length
            tone=.90+.08*np.sin(31*a+4*u)+.056*np.cos(53*a+u*7)
            self.add('tissue',part,shell+root,tone[...,None]*[.661,.498,.387])
            f=grid(17)[:,None,None]
            for end in [0,-1]:
                cap=shell[end]*f
                cap[...,2]=shell[end,:,2]
                rings=.95+.072*np.cos(43*f+np.sin(7*a)[None,:,None])
                self.add('tissue',part,cap+root,rings*[.542,.418,.315])
            for side in [0,1]:
                plane=(j+side)%2
                cut=shell[:,side*-1]
                cut=cut[cut[:,2]>=-k.pith_depth[plane]-1e-8]
                if len(cut)<2:continue
                face=cut[:,None]*f.transpose(1,0,2)
                face[:,:,2]=cut[:,None,2]
                fibre=.96+.056*np.sin(52*grid(17)+face[:,:,2]*65)
                self.add('tissue',part,face+root,fibre[...,None]*[.715,.565,.468])
            centre=k.seats[j].copy()
            centre[:2]+=.003*k.pith_sign[j]
            centre[2]-=k.core_length
            self.profile('glaze',16,centre,[(0,-.006),(.014,-.006),(.015,-.005),
                (.016,.028),(.015,.029),(.014,.029),(.009,0),(0,0)],offwhite,n=36)
    def tissue(self,k):
        for ix,(h,sl,b) in enumerate(zip(k.heads,k.slices,k.boards)):
            ids=1000+np.arange(k.n,dtype=np.int32)[sl]
            if k.attached[ix]:intact(self,h,b,ids)
            else:strands(self,k,h,sl,ids)

    def doses(self,k):
        self.cup_set(k)
        self.flow(k)
        self.stock(k)
    def cup_set(self,k):
        assert tuple(k.cups)==tuple(colour)
        for j,(name,d) in enumerate(k.cups.items()):
            f=d.q;col=colour[name];liquid=name in ('red_wine','cider_vinegar')
            basecolor=[[.25,.123,.07],[.854,.72,.434],[.11,.095,.081],[.62,.62,.54],[.44,.51,.45],[.41,.214,.143]][j]
            self.profile('glaze',20+j,f,[(0,-.005),(.031,-.005),(.036,-.002),(.039,.057),(.04,.063),(.039,.065),(.037,.065),(.034,.007),(.032,.001),(0,0)],basecolor,n=48)
            if liquid:
                for z in np.arange(.009,.061,.01):
                    r=.036+(z+.002)*.003/.059
                    self.profile('steel',20+j,f,[(r+.0002,z),(r+.0002,z+.00054)],brass,n=40)
            remain=k.left[name]
            if remain<=0:continue
            if name=='butter':
                self.balls('tissue',30+j,world(A([.0,0,.016]),f),[.021,.018,.0156],col,power=.67,var=.085)
                continue
            r=.033;h=remain/((1. if liquid else .76)*1.e6*pi*r*r)
            if name in ('salt','black_pepper'):r=.014;h=.002
            # Free surface orthogonal to gravity, clipped against a tilted cylindrical cup.
            a=grid(48)*2*pi;u=grid(17)[:,None]
            x=r*u*np.cos(a);y=r*u*np.sin(a)
            z=np.clip(h+min(4.,max(0.,math.tan(min(f[3],1.49))))*x,0,.063)
            if not liquid:z=z*(1+.24*(1-u)+.113*np.sin(31*a+92*u))
            self.add('broth' if liquid else 'tissue',30+j,world(stack(x,y,z+.00011),f),col)
    def flow(self,k):
        for j,name in enumerate(k.cups):
            rows=[r for r in k.drop if r[0]==name]
            if not rows:continue
            p=A([r[2] for r in rows]);mass=A([r[1] for r in rows])
            c=colour[name];r=(mass*.2387/1e6)**(1/3)
            self.balls('broth' if j in (1,2) else 'tissue',30+j,p,r[:,None]*[.82,.82,1.48],c,s=6,var=.14)
            if len(rows)>1 and j in (1,2):
                self.tube('broth',30+j,p,.55*r,c)
        if k.added['butter']>0 and k.melt<24.97:
            r=(1-k.melt/25)**.333
            x,y=k.butterpos[:2]
            self.balls('tissue',33,[x,y,k.surface(x,y)+.012*r],A([.021,.018,.016])*r,colour['butter'],min(k.liqT,37),power=.71,var=.147)
        if k.grain and k.dissolve<69.99:
            # Query all deposits in one pass over the physical surface.
            grouped={name:[] for name in k.cups}
            for name,x,y,z,_ in k.grain:grouped[name].append((x,y,z))
            xyz=A([pt for group in grouped.values() for pt in group])
            xyz[:,2]=k.heights(xyz[:,0],xyz[:,1],.008)
            start=0
            for j,(name,grains) in enumerate(grouped.items()):
                num=len(grains)
                if not num:continue
                r=min(.005,(k.added[name]*.2387/1.e6/num)**(1/3))
                p=xyz[start:start+num];start+=num
                i=np.arange(num)
                p[:,2]+=r*(.26+.68*np.cos(15*i))
                radius=r*((1-k.dissolve/70)**.5)*A([1.,1.,.31 if j in (1,2) else 1.1])
                tone=A(colour[name])*(.92+.22*np.cos(i*38)[:,None])
                self.granules('broth' if j in (1,2) else 'tissue',30+j,p,radius,tone,k.liqT)
    def granules(self,g,part,p,radius,tone,T):
        self.balls(g,part,p,radius,tone,T,s=4,var=.18)
    def stock(self,k):
        if k.sauce>0:
            a=grid(96)*2*pi;u=grid(22)[:,None]
            for f,share in [(k.pan.q,1-k.served),(k.dish,k.served)]:
                if share<.001:continue
                g=share*k.drip
                if g<.1:continue
                r0=min(.138 if f is k.pan.q else .119,(g*1e-6/.0011/pi)**.5)
                r=u*r0*(.978+.017*np.cos(14*a+u)+.005*np.sin(42*a))
                z=g*1.e-6/(pi*r0*r0*.57)+.0004*np.sin(21*a+17*u+k.t*6)*u+.001*u**20
                self.add('broth',11,world(stack(r*np.cos(a),r*np.sin(a),z),f),[.094,.0013,.0098],k.liqT)
            if k.hiss>0 and k.liqT>92 and not k.served:
                n=min(64,int(k.hiss/k.scale*1800))
                a=np.arange(n)*2.4+k.t*.88
                x=.122*np.cos(a);y=.122*np.sin(a)
                z=k.heights(x,y,.006)+.00036
                r=.00116*(1+.7*np.sin(a*1.9+k.t*13))
                self.balls('broth',11,stack(x,y,z),r[:,None],[.244,.011,.027],k.liqT,s=4)
    def draw(self,k):
        for i,r in enumerate([.122,.083]):self.board(i+1,k.boards[i],r)
        self.vessel(k);self.tools(k);self.tissue(k);self.doses(k)
        return self.finish()
def surfaces(k):return Mesh().draw(k)
