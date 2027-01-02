"""Persistent material coordinates. All temperatures sampled in C.
Grouped triangle batches share a finish, but not their material IDs."""
from .model import np,vec,math
from numpy import sin,cos,pi,exp,sqrt
from functools import lru_cache

def signed(x,p):return np.sign(x)*abs(x)**p
def xyz(x,y,z):return np.stack(np.broadcast_arrays(x,y,z),axis=-1)
def blend(x,y,a):return np.asarray(x)+(np.asarray(y)-np.asarray(x))*np.clip(a,0,1)[...,None]
def rgb(hexcode):return (vec(list(bytes.fromhex(hexcode)))/255.)**2.2
def polar(n,m):
    return np.linspace(0,1,n)[:,None],np.arange(m)[None,:]*2*pi/m
def rot(p,a):
    x,y,z=p.T;return xyz(x*cos(a)-y*sin(a),x*sin(a)+y*cos(a),z)
@lru_cache(None)
def faces(n,m,loop):
    i=np.arange(n*m,dtype='i').reshape(n,m)[:-1];j=np.roll(i,-1,1)
    if not loop:i=i[:,:-1];j=j[:,:-1]
    return np.concatenate([xyz(i,j,i+m),xyz(i+m,j,j+m)]).reshape(-1,3)
class Batch:
    def __init__(self):
        self.arr=[];self.F=[];self.n=0
    def add(self,index,v,c,C=None,loop=True,factor=0):
        n,m,_=v.shape
        def col(x):return np.broadcast_to(rgb(x) if isinstance(x,str) else x,v.shape)
        cid=np.full((n,m),index)
        self.arr.append(np.concatenate([v,col(c),col(c if C is None else C),cid[...,None],np.broadcast_to(factor,(n,m))[...,None]],axis=2).reshape(-1,11))
        self.F.append(faces(n,m,loop)+self.n);self.n+=n*m
    def compile(self):
        a=np.concatenate(self.arr);self.F=np.concatenate(self.F).astype('i')
        self.v=a[:,:3].copy();self.c=a[:,3:6];self.C=a[:,6:9];self.ids=a[:,9].astype(int);self.factor=a[:,10];self.arr=None
        assert self.F.max()<len(a) and a.shape[1]==11
    def update(self,sim,name):
        b=sim.b;p=sim.p;v=self.v.copy();c=self.c
        if self.ids[0]<0:
            j=-self.ids;T=b[j,25] if name!='element' else np.full(len(j),sim.u[1])
            if name=='jaws':
                # The fixture opens around the section, then takes the
                # reaction at the sampled left and right extrema.
                blade=sim.foot[sim.fish,0]
                t=np.where(blade>0)[0]
                if len(t):
                    i=sim.fish[t[-1]]
                    mode=sim.mode[i]
                    opening=.012 if b[25,32]==0 else 0.
                    v[:,0]+=np.where(self.factor>0,mode[10]+opening,mode[9]-opening)
                    v[:,1]+=mode[2]
                else:v[:,0]+=self.factor*.039
            if name=='element':
                c=blend(self.c,[1,.09,.008],(T-250)/600)
        else:
            idx=self.ids;j=p[idx,6].astype(int);k=p[idx,7]
            H=p[idx,11];r=p[idx,10]
            conv=p[idx,17];brown=p[idx,18];wet=p[idx,20]
            scale=np.cbrt(np.maximum(.05,p[idx,8]/np.maximum(p[idx,9],1e-9)))
            if name=='salmon':
                v[:,0]*=1-.05*conv;v[:,1]*=1-.065*conv
                v[:,2]*=(1+.045*conv-.000006*np.minimum(12000,p[idx,21]))*scale
                # Opening of weak myosepta as muscle sets and contracts.
                opening=conv*self.factor
                v[:,2]-=opening*.00165*np.maximum(0,self.v[:,2]/H)
                v[:,0]*=1-.037*opening
                c=blend(c,self.C,conv)
                # Heat catches the raised shoulders first. Local exudate
                # and sauce wick up the flanks and along the opened seams.
                h=np.clip(v[:,2]/H,0,1)
                x,y=self.v[:,:2].T
                patch=.49+.25*sin(172*y+cos(207*x+idx))+.18*cos(280*x-95*y)
                c=blend(c,rgb('b8450d'),brown*.94*h**3*(patch-.67*opening))
                cream=sim.wetting[idx,1]
                line=.12+.56*opening+.31*patch
                wick=np.clip((line+.25-h)*2,0,1)
                glaze=cream*(.13+1.48*wick)*(.5+.93*patch)
                # Keep the underside and the full trailing reach as measured.
                # The upper film fills the small recesses between myotomes.
                v[:,2]+=np.minimum(.00028,glaze)*h
                c=blend(c,rgb('fff2cc'),glaze*1410)
                c=blend(c,rgb('ffe4c7'),wet*conv*(.065+.092*patch))
            elif name=='potato':
                v*=scale[:,None]
                t=p[idx,13];x,y,z=v.T;z=z-.5*scale*H
                v=xyz(x,y*cos(t)-z*sin(t),y*sin(t)+z*cos(t)+scale*H*(.5+.5*abs(sin(t))))
                c=blend(c,self.C,brown*self.factor)
            elif name=='leek':
                v[:,2]*=scale*(1-.34*conv)
                v[:,1]*=1-.16*conv
                v[:,0]+=.0011*conv*sin(406*self.v[:,1]+idx)
                v[:,2]*=1-.24*conv*(.5+.5*sin(292*self.v[:,0]+idx))
                c=blend(c,self.C,conv)
            elif name in ('film','oil','jet'):
                # Only free or lip-crossing liquid has a separate skin.
                # The wetted bed is reconstructed once per support in film.py.
                moving=((j<0)|(p[idx,26]>0))&(p[idx,8]>0)
                self.F=self.all_faces[moving[self.all_faces[:,0]]]
                stretch=1+np.minimum(1.55,.95*abs(p[idx,5])+.55*abs(p[idx,3]))
                v[:,:2]*=(scale/np.sqrt(stretch))[:,None]
                v[:,2]*=stretch*scale
                v*=moving[:,None]
            elif name=='water':
                self.F=self.all_faces if p[0,8]>0 else self.all_faces[:0]
                v[:,2]*=max(.0001,sim.u[11] or p[0,8]/(1000*pi*.102**2))
                v[:,2]+=self.factor*(.00013+.001*min(1,sim.u[12]*2900))*sin(235*v[:,0]+1.32*sim.k)*cos(271*v[:,1]-.53*sim.k)
            elif name=='drips':
                v[:,2]*=min(.17,max(0.,b[2,2]-b[1,2]-sim.u[11]))
                active=b[2,29]>.00001 and abs(b[2,0]-b[1,0])<.03
                v[:,:2]+=.001*sin(100*v[:,2:3]+sim.k)
                self.F=self.all_faces if active else self.all_faces[:0]
            elif name=='foam':
                self.F=self.all_faces if sim.u[12]>0 and p[0,8]>0 else self.all_faces[:0]
                level=(sim.u[11] or .023)
                v[:,2]=level+v[:,2]+.001*sin(sim.k*.9+self.factor)
                v*=min(1,sim.u[12]*1e5)
            elif name=='leaves':
                v[:,2]*=1-.000025*np.minimum(5000,p[idx,21])
            else:
                v*=scale[:,None]
            if name in ('potato','leek'):
                # Deposited mass represented on the actual cut and sidewalls.
                # Thin adhering film equilibrates at the local tissue surface.
                oil,cream=sim.wetting[idx].T
                x,y,h=v.T
                height=np.clip(h/H,0,1)
                mottling=sin(323*x+idx+1.4*cos(184*y))+cos(503*y+1.8*sin(276*h+idx))
                # A thin adhering layer pools in surface hollows. Keep the
                # displacement inside the 0.36 mm reserve in measure_load.
                meniscus=np.clip(.83+.29*mottling+(.49-height)*.65,.17,1.64)
                coat=np.minimum(.00032,cream*meniscus)
                c*=1-.064*np.clip(oil*6400,0,1)[:,None]
                pigment=blend(rgb('ffe5a7'),rgb('fff6d5'),.61+.19*mottling)
                body=coat*(1070 if name=='leek' else 1030)
                c=blend(c,pigment,body*(.76+.26*np.cos(idx+327*h+402*y)))
                film=np.minimum(.00032,coat+oil)
                if name=='leek':
                    # Inner and outer walls swell towards each other as
                    # liquid gathers on both sides of each split lamina.
                    v[:,:2]*=(1+film*self.factor/r)[:,None]
                else:
                    v[:,:2]*=(1+film/r)[:,None]
                v[:,2]+=film*height
            z=np.clip(v[:,2]/H,0,1)
            T=p[idx,15]+np.maximum(0,2*z-1)*(p[idx,16]-p[idx,15])+np.maximum(0,1-2*z)*(p[idx,14]-p[idx,15])
            if name=='drips':T[:]=p[0,15]
            if name not in ('drips','foam','water'):v=rot(v,p[idx,12])
            v+=p[idx,:3]
            if name=='salmon':
                mode=sim.mode[idx]
                v[:,2]+=np.sum((v[:,:2]-p[idx,:2]-mode[:,1:3])*mode[:,5:7],axis=1)
            if name=='drips':j[:]=2
            j=np.maximum(0,j)
        if name!='element':
            x,y,z=v.T;cs=cos(b[j,3]);sn=sin(b[j,3])
            v=xyz(cs*x+sn*z,y,-sn*x+cs*z)+b[j,:3]
        return np.ascontiguousarray(v,'f'),np.ascontiguousarray(np.clip(c,.0001,1),'f'),T
def ellipsoid(nn=10,mm=18):
    t,a=polar(nn,mm);return xyz(sin(t*pi)*cos(a),sin(t*pi)*sin(a),-cos(t*pi))
def profile(rows,n=80,power=1,ratio=1):
    d,z=vec(rows).T;a=polar(2,n)[1]
    return xyz(d[:,None]*signed(cos(a),power),ratio*d[:,None]*signed(sin(a),power),z[:,None])
def handle(a,b,r,aspect=1,power=.6):
    a,b=vec(a),vec(b);d=b-a;d/=np.linalg.norm(d)
    x=np.cross(d,[0,0,1] if abs(d[2])<.97 else [0,1,0]);x/=np.linalg.norm(x);y=np.cross(d,x)
    t,ang=polar(8,20);t=vec([0,.003,.012,.05,.9,.98,.997,1])[:,None]
    w=vec([.02,.77,.96,1,1.08,1.04,.88,.03])[:,None]
    return a+t[...,None]*(b-a)+(r*w)[...,None]*(signed(cos(ang),power)[...,None]*x+aspect*signed(sin(ang),power)[...,None]*y)
def build_meshes(sim):
    from .tissues import fillet,rocket
    A={}
    def add(name,*args,**kwargs):A.setdefault(name,Batch()).add(*args,**kwargs)
    rand=np.random.default_rng(4215)
    for j,bb in enumerate(sim.b):
        if j==25:
            for side in (-1,1):
                add('jaws',-25,handle([side*.003,.0,.006],[side*.003,0,.029],.003,2.97,.34),'547979',factor=side)
                add('jaws',-25,handle([side*.003,0,.027],[side*.003,.008,.116],.0029,2.,.3),'9fa9a8',factor=side)
            continue
        if j==0:continue
        r,d,h=bb[14:17];z=bb[2]-bb[33]
        if j in (23,24):
            if j==23:
                add('silicone',-j,profile([(.001,-.002),(.024,-.002),(.025,.001),(.023,.003),(.001,.004)],48,.29,1.08),'56b998')
            else:
                t,a=polar(16,36)
                add('oak',-j,xyz(r*t*cos(a),d*t*sin(a),.006*t**2-.0027),'ad6936')
            add('oak',-j,handle([0,.013,.002],[0,.072,.235],.008,.76),'b66a34')
            continue
        if j in (4,7,21,22):
            rows=[(.00002,-.005),(.115,-.005),(.117,-.003),(.119,.029),(.121,.032),(.121,.034),(.116,.034),(.1158,.031),(.1155,.003),(.115,0),(.00001,0)]
            if j==7:rows=[(.00003,-.019),(.09,-.019),(.092,-.016),(.092,-.002),(.090,0),(.00003,0)]
            if j in (21,22):rows=[(.00002,-h),(r-.00035,-h),(r,-h*.5),(r-.00035,0),(.00002,0)]
            v=profile(rows,128,.063 if j==4 else .105,d/r)
            if j==7:
                # end-grain and sapwood bands
                x,y,z=np.moveaxis(v,2,0);c=blend(rgb('955b38'),rgb('cd9966'),.5+.45*sin(220*x+7*y))
                add('oak',-j,v,c)
            else:add('metal',-j,v,'adafae' if j==4 else 'aaa79e')
            continue
        if j in (5,6):
            rows=[(.00001,-.006),(.085,-.006),(.088,-.008),(.092,-.008),(.093,-.006),(.12,-.004),(.139,.002),(.146,.009),(r,.013),(.147,h),(.144,h),(.132,.005),(.12,.0002),(.115,0),(.00001,0)]
            add('ceramic',-j,profile(rows,120),'ecb6b4');continue
        metal=j in (1,2,3,10)
        thick=.002 if metal else .0035
        if j==2:
            # Pierced base and slotted wall between annular bands
            for k in range(3):
                a=k*2*pi/3
                add('metal',-j,handle([.077*cos(a),.077*sin(a),-.0089],[.077*cos(a),.077*sin(a),-.001],.004),'bab7b4')
            t,a=polar(23,112)
            v=xyz(t*r*cos(a),t*r*sin(a),0)
            for q in range(22):
                for w in range(0,112,4):
                    ix=np.arange(w,w+(4 if q%2 and q>4 else 5))%112
                    add('metal',-j,v[q:q+2,ix], 'aeaeaf',loop=False)
            rows=[(r-.001,0),(r+.001,.004),(r+.002,h),(r+.005,h+.001),(r+.005,h+.003),(r-.001,h+.003),(r-.001,.002)]
        else:
            depth=.006 if metal else .005
            rows=[(.00001,-depth),(.91*r,-depth),(.988*r,-depth*.72),(r+thick,.002),(r+thick,h-.003),(r+thick*1.35,h-.001),(r+thick,h+.001),(r,h),(r*.98,.003),(.92*r,0),(.00001,0)]
        col={1:'a5a7a7',2:'bebfc0',3:'36373a',8:'668486',9:'668399',10:'c9d1d3',11:'344041',12:'374441',16:'eeeae3'}.get(j,'aabec0')
        add('metal' if metal else 'ceramic',-j,profile(rows,96 if j<10 else 48,.35 if j==8 else 1,d/r),col)
        if j in (1,3,10):
            length=.167 if j!=10 else .046
            add('metal',-j,handle([-r+.001,0,h-.015],[-r-length,0,h+.013],.013,.41),'94908a')
            add('silicone',-j,handle([-r-.035,0,h-.008],[-r-length-.006,0,h+.015],.014,.53),'383434')
        if j==2:
            for side in [-1,1]:
                add('metal',-j,handle([-.018,r*side,h-.001],[.018,r*side,h-.001],.005),'d4d3d1')
    for y in np.linspace(-1.39,-.92,9):
        add('element',-28,handle([1.739,y,.732],[2.182,y,.732],.005),'37211b')
    for i,p in enumerate(sim.p):
        k=int(p[7]);r,H=p[10:12]
        if k==3:
            fillet(add,i,H)
        elif k==1:
            # Spend samples across the exposed radial cut. Mealy pockets have
            # raised torn edges and porous centres, distinct from skin eyes.
            t,a=polar(45,76);s=np.minimum(1,t*2.2)
            R=sin(s*pi/2)*(1-np.maximum(0,t*2.2-1)/1.2)
            off=rand.random()*6
            f=1+.048*sin(3*a+off)+.027*cos(5*a+off)+.011*sin(8*a+t*5)
            x,y=R*r*f*cos(a)*1.03,R*r*f*sin(a)*.96
            skin=s<1
            z=H*(1-cos(s*pi/2))*(1+.019*sin(3*a+i)*R)
            U,V=x/r,y/r
            eyes=exp(-sq2(U-.42*cos(off),V-.71*sin(off))*82)
            crease=cos(14*U+3*sin(8*V)+off)*sin(11*V+4*U)
            tear=np.zeros_like(x)
            for _ in range(17):
                a0,b0=rand.uniform(-.86,.86,2)
                d2=sq2((U-a0)/rand.uniform(.037,.14),(V-b0)/rand.uniform(.04,.135))
                tear+=.55*exp(-.38*d2)-1.31*exp(-2.3*d2)
            grain=rand.normal(0,1,x.shape)*np.minimum(1,7*R)
            z+=np.where(skin,-.00065*eyes*R+.000052*grain,
                        .00014*grain+.00057*tear+.00021*crease)
            noise=.064*grain+.066*crease+.22*tear-.28*eyes*skin
            C=blend(rgb('ffefb4'),rgb('cca348'),skin.astype(float))*(1+noise)[...,None]
            edge=np.clip(R**4+.15*cos(4*a+off)+.66*noise+.14*crease,0,1)
            crust=blend(rgb('efbc58'),rgb('93350e'),np.clip(edge+.21*crease,0,1))
            add('potato',i,xyz(x,y,z),C,crust*(1+.69*noise)[...,None],
                factor=(.94+edge*.88+.35*sin(5*a+off)+.29*crease))
        elif k==2:
            # Individual split ribbons from root to leaf end. Stagger seam
            # lengths, torn tips and vein direction around each shared bulb.
            hue=(i-27)/54
            rng=np.random.default_rng(49810+i)
            phase,oval,bow,curl=rng.uniform([0,.68,.016,.03],[6.28,1.,.11,.17])
            for l in range(3):
                rand.random()  # keep subsequent material seeds unchanged
                t,a=polar(19,76)
                s=a/(2*pi)*76/75
                phi=s*(2*pi*rng.uniform(.59,.99))+phase+l*2.123
                edge=s**9+(1-s)**9
                side=signed(cos(t*2*pi),.59)
                cut=signed(sin(t*2*pi),.41)
                wave=sin(3*phi+i)+.38*cos(6*phi+i*.2)
                top=.93+.16*sin(3*phi+i+l)+.09*cos(7*phi+l)
                R=r*(.965-.247*l+bow*wave+.048*sin(2*phi+i)+.079*side)
                R+=r*(.061*cut*sin(2*phi+phase)+curl*edge*(1+.28*cut))
                z=H*(.485+.47*cut)*top*(1-.24*edge)
                z+=.00045*(1+cos(3*phi+i+l))
                phi=phi+.047*cut*sin(phi+i)+.013*edge*cos(3*cut)
                vein=sin(phi*38+cut*.54+i)+.35*cos(phi*69+cut*.91)
                tint=np.clip(hue*1.22-.19*l+.12*cos(phi+i)+.06*vein,0,1)
                color=blend(rgb('faf4bb'),rgb('479708'),tint)
                C=blend(rgb('f6de82'),rgb('518309'),np.clip(tint*1.45-.09+.15*side,0,1))
                C=blend(C,rgb('99561f'),np.clip(.17*cos(phi*3+i)+.13*sin(phi*7+l)+.21*edge-.04,0,.5))
                C=blend(C,rgb('ffefb7'),.21*cut**6+.08*vein)
                v=xyz(R*cos(phi),R*sin(phi)*oval,z)
                # Close exposed torn cross-sections by tapering the ends.
                for k0,k1 in ((0,1),(-1,-2)):
                    v[:,k0]=.12*v[:,k0]+.88*v[:,k0].mean(0)
                add('leek',i,v,color,C*(1+.075*vein)[...,None],loop=False,factor=side)
        elif k==4:
            rocket(add,i)
        elif k==0:
            t,a=polar(23,76);add('water',i,xyz(.101*t*cos(a),.101*t*sin(a),1),'8eacb0',factor=t)
            for q in range(86):
                x,y=rand.uniform(-.069,.069,2);rr=rand.uniform(.0015,.0055)
                add('foam',i,ellipsoid(6,10)*rr+[x,y,.001],'dee4c9',factor=q)
        elif k==13:
            for q in range(26):
                t,a=polar(8,8);x,y=rand.uniform(-.052,.052,2)
                add('drips',i,xyz(x+.00135*cos(a),y+.00135*sin(a),-t),'a0bac1')
        elif k in (5,6,12):
            v=ellipsoid(13,20)
            v[:,:,0]*=1+.091*sin(v[:,:,1]*4+i)
            R=(p[8]/(4.18879*(910 if k==5 else 1000 if k==12 else 990)))**(1/3)
            v[:,:,2]+=1
            add({5:'oil',6:'film',12:'jet'}[k],i,v*R,{5:'afa477',6:'fff3d2',12:'bcdfe5'}[k])
        elif k==8:
            t,a=polar(7,10);R=.0012*(1+.23*cos(2*pi*t))
            add('herbs',i,xyz(.005*(t-.5),R*cos(a),.0013+R*sin(a)),['447f24','346a1d','579324'][i%3])
        else:
            v=ellipsoid(11,15) if k==7 else ellipsoid(5,7)
            x,y,z=np.moveaxis(v,2,0)
            f=1+.113*sin(x*5+y*4+i)*cos(z*7)+.048*sin(x*12+i)
            v=xyz(f*r*x,f*r*y*.88,(1+z*f)*H*.5)
            base={7:'64662b',9:'fffdfa',10:'35231a',11:'f8e4ac'}[k]
            add('herbs',i,v,rgb(base)*(1+.19*sin(4*x+5*z+i))[...,None])
    for name,obj in A.items():
        obj.compile()
        if name in ('jet','oil','film','water','drips','foam'):
            obj.dynamic=True
            obj.all_faces=obj.F
    from .film import Layer
    for key in ('cream_pool','oil_pool','water_pool'):A[key]=Layer()
    return A
def sq2(x,y):return x*x+y*y
