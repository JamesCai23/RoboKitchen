"""Material coordinates in SI. Each quad lattice has a stable region in the parent lot."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import PchipInterpolator
from math import pi
A=np.array
X=A([-.078,.078])
BX=A([-.442,.442])
BY=-.115
DX=.743
R=.013
WALL=.00038           # radial thickness on each side of the edge
SPLIT=.00016          # half-width of the central divider
BEVEL=.002
BORE_SET=.00021       # residual radial compression after withdrawal
PLUG_SET=.00010
LENGTH=.111
H=A([.075,.094,.071,.088])
BASE=A([[X[0],0,0],[X[1],0,0],[-.211,.011,0],[.214,-.006,0]])
ORIGIN=A([1.901,-.100,.969])
B=A([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
names=['ripe_apple','ripe_pear','other_apple','other_pear']
def vec(*xyz):
    return np.stack(np.broadcast_arrays(*xyz),-1)
def grid(u,v):
    return np.meshgrid(u,v)
def rings(a,r,z):
    return vec(r*np.cos(a),r*np.sin(a),z)
def track(n):
    return np.linspace(0,1,n)
def angles(f):
    return np.arange(9)*pi/4+.08+f*.11+A([0,.024,-.022,.011,-.017,.018,-.013,.022,0])
def boundary(f,lo,hi):
    # The two split diameters and all eight radial faces terminate on the
    # same circumferential lattice. Neither end of a wedge spans the bore.
    cuts=angles(f)
    a=np.concatenate([np.linspace(l,h,21)[:-1] for l,h in zip(cuts,cuts[1:])]+[A([0,pi])])
    a=lo+(a-lo)%(2*pi)
    return np.r_[lo,np.sort(a[(a>lo+1e-10)&(a<hi-1e-10)]),hi]
def radial(f,a,t):
    # Freeform lathed profile with lobe relief, uneven blush side and offset pear neck
    p=f%2
    u=np.sin(t*pi)
    if p:
        rad=R+(.026 if f==1 else .024)*np.maximum(u,0)**.57*(1.28-1.02*t+.14*np.sin(2*pi*t))
    else:
        rad=R+(.027 if f==0 else .024)*np.maximum(u,0)**.53*(.94+.17*t)
    return rad+(rad-R)*(.032*np.sin(2*a+f+2*t)+.021*np.sin(5*a+f+.9*t)+(.1 if p else .045)*np.cos(a+f-t*2)+.006*np.sin(9*a+t*4))
def level(f,t,r,a):
    # Flared shoulders and blossom-end dimples, both end at the plug boundary
    return t*H[f]+np.minimum((r-R)/.012,1).clip(0)*(
        (.003 if f%2 else .005)*t**5*(1+.24*np.sin(5*a+f))+.0013*(1-t)**6*(1+.35*np.cos(5*a)))
def cap(f,q,top):
    return H[f]-.004*(1-q*q)*(1-.55*(f%2)) if top else .004*(1-q*q)
def part(seq,key,pts,mat,uv=None,rev=False):
    seq.append((key,pts,mat,uv,rev))
def stem(seq,f):
    a,t=grid(track(17)*2*pi,track(14))
    r=.00185*(1-.29*t+.05*np.sin(3*a+4*t))
    s=rings(a,r,cap(f,0,1)-.0003+(.016+.005*(f%2))*t)
    s[...,0]+=.006*t*t*(-1 if f==0 else 1)
    s[...,1]+=.0021+.002*t
    s[-1,:,:2]=s[-1,:,:2].mean(0)
    part(seq,'pedicel',s,'wood',vec(a/(2*pi),t))
def ellipsoid(seq,key,c,scale,mat,twist=0):
    a,t=grid(track(21)*2*pi,np.linspace(-pi/2,pi/2,14))
    xyz=rings(a,np.cos(t)*(1-.15*np.sin(t)),np.sin(t))*scale
    part(seq,key,xyz@Rot.from_euler('y',twist).as_matrix().T+c,mat)
def tissue(f,j):
    seq=[]
    lo,hi=angles(f)[j:j+2] if j<8 else ((0,pi) if j==8 else (pi,2*pi))
    if j<8:
        a,v=grid(boundary(f,lo,hi),track(65))
        t=.5-.5*np.cos(v*pi)
        rad=radial(f,a,t)
        z=level(f,t,rad,a)
        part(seq,'cuticle',rings(a,rad,z),'skin%d'%f,vec(a/(2*pi),t))
        part(seq,'bore',rings(a,R,t*H[f]),'pith',vec(a/(2*pi),t),True)
        for side,ang in enumerate((lo,hi)):
            s,w=grid(track(27),track(65))
            t=.5-.5*np.cos(w*pi)
            r=R+s*(radial(f,ang,t)-R)
            # paired longitudinal grain and microscopic fracture relief
            xyz=rings(ang,r,level(f,t,r,ang))
            relief=.000058*np.sin(2134*r+11*t)*np.sin(31*t+ang*7)*np.sin(pi*s)
            xyz+=relief[...,None]*A([-np.sin(ang),np.cos(ang),0])
            part(seq,'section%d'%side,xyz,'pulp%d'%(f%2),vec(r/.046,t),bool(side))
    else:
        rim=boundary(f,lo,hi)
        a,q=grid(rim,track(37))
        for top in [0,1]:
            part(seq,'calyx%d'%top,rings(a,q*R,cap(f,q,top)),'skin%d'%f,vec(a/(2*pi),.003+.994*top+(.055 if not top else -.055)*(1-q)),bool(top))
        a,t=grid(rim,.5-.5*np.cos(pi*track(65)))
        part(seq,'case',rings(a,R,H[f]*t),'pith',vec(a/(2*pi),t))
        x,t=grid(np.linspace(-R,R,73),.5-.5*np.cos(pi*track(65)))
        z=cap(f,x/R,0)*(1-t)+cap(f,x/R,1)*t
        pocket=np.zeros_like(x)
        for i,side in enumerate([-1,1]):
            center=H[f]*(.46-.06*(f%2)+.034*side)
            U=(x-side*.0051)/.004
            V=(z-center)/.009
            pocket+=.0047*np.sqrt(np.maximum(0,1-(U-.2*side*V)**2-V**2))
            if j==8+i:
                ellipsoid(seq,'pip%d'%i,[side*.0051,-side*.00225,center],[.00212,.00167,.0048],'pip',side*.16)
        part(seq,'locules',vec(x,pocket*(1 if j==8 else -1),z),'fibres',vec(.5+x/(R*2),z/H[f]),j==9)
        if j==8: stem(seq,f)
    return seq
def fruit(f):
    if f<2:return [tissue(f,j) for j in range(10)]
    out=[]
    a,t=grid(track(121)*2*pi,.5-.5*np.cos(pi*track(65)))
    r=radial(f,a,t)
    part(out,'cuticle',rings(a,r,level(f,t,r,a)),'skin%d'%f,vec(a/(2*pi),t))
    for q in (8,9):
        out.extend([s for s in tissue(f,q) if s[0].startswith('calyx') or s[0]=='pedicel'])
    return [out]

def volume(seq):
    total=0.
    moment=np.zeros(3)
    for key,g,_,uv,rev in seq:
        if key.startswith('pip') or key=='pedicel':continue
        a,b,c,d=g[:-1,:-1],g[:-1,1:],g[1:,1:],g[1:,:-1]
        for u,v,w in [(a,b,c),(a,c,d)]:
            dv=np.sum(u*np.cross(v,w),-1)*( -1 if rev else 1)/6
            total+=dv.sum()
            moment+=np.sum((u+v+w)*dv[...,None],(0,1))/4
    return total,moment/total

def lip(seq,key,c,width,depth,r,profile,mat):
    # continuous rounded extrusion, profile of (inset,height)
    xy=[]
    for i in range(4):
        a=(track(12)+i)*pi/2
        xy.append(vec(np.cos(a),np.sin(a)))
    n=np.concatenate(xy)
    centers=np.sign(np.round(n,6))
    for i in range(4):
        centers[12*i:12*(i+1)]=[1 if i in [0,3] else -1, 1 if i<2 else -1]
    arr=[]
    for inset,z in profile:
        p=centers*([width/2-r,depth/2-r])+n*(r-inset)
        arr.append(vec(p[:,0],p[:,1],z))
    g=np.array(arr)+c
    part(seq,key,np.concatenate((g,g[:,:1]),1),mat)
def solid(seq,key,c,w,d,h,r,mat,bevel=.0009):
    b=min(h*.28,bevel)
    lip(seq,key,c,w,d,r,[(b,0),(0,b),(0,h-b),(b,h)],mat)
    pts=seq[-1][1]
    for i in (0,-1):
        row=pts[i]
        uv=vec(row[:,0],row[:,1])
        if mat=='maple':
            uv=uv/[w,d]+.5
        part(seq,key+'flat'+str(abs(i)),np.stack([row,np.tile(row.mean(0),(len(row),1))]),mat,
             None if mat!='maple' else np.stack([uv,np.tile(uv.mean(0),(len(row),1))]),i==0)
def tube(seq,key,c,profile,mat):
    a,t=grid(track(193 if key=='annular_edge' else 65)*2*pi,range(len(profile)))
    r,z=A(profile).T
    part(seq,key,rings(a,r[:,None],z[:,None])+c,mat)
def press(k):
    out=[]
    if k==0:
        # Full cutting ring, two opposite longitudinal viewing slots between
        # the bevel collar and the chuck. Leave a closed steel wall at each web.
        ro,ri=R+WALL,R-WALL
        tube(out,'annular_edge',[0,0,0],[(ri,.008),(ri,BEVEL),(R,0),(ro,BEVEL),(ro,.008)],'steel')
        for k in [0,1]:
            a=np.linspace(-pi/3,pi/3,65)+k*pi
            aa=np.r_[a,a[::-1],a[0]]
            rr=np.r_[np.full(len(a),ro),np.full(len(a),ri),ro]
            part(out,'web%d'%k,np.stack([rings(aa,rr,z) for z in [.008,.106]]),'steel')
            for s,z in enumerate([.008,.106]):
                arc=np.linspace(pi/3,2*pi/3,33)+k*pi
                part(out,'lip%d_%d'%(k,s),np.stack([rings(arc,r,z) for r in (ri,ro)]),'steel',rev=not s)
        tube(out,'socket',[0,0,0],[(ro,.106),(ro,LENGTH),(ri,LENGTH),(ri,.106)],'steel')
        solid(out,'splitter',[0,0,0],2*ri,2*SPLIT,.119,.00015,'edge',.00008)
        tube(out,'chuck',[0,0,0],[(.0125,.111),(.018,.116),(.019,.123),(.018,.126),(.0125,.126),(.0125,.111)],'edge')
        solid(out,'palm',[0,0,.126],.091,.029,.021,.012,'grip',.004)
    else:
        f=k-1
        tube(out,'hoop',[0,0,0],[(.048,0),(.051,.001),(.051,.024),(.049,.027),(.048,.026),(.048,0)],'steel')
        tube(out,'bumper',[0,0,0],[(.051,.004),(.054,.006),(.054,.019),(.051,.021),(.051,.004)],'grip')
        for j,a in enumerate(angles(f)[:-1]):
            u,v=grid([.0119,.04805],[0,.001,.019,.021,.019,.001,0])
            y=A([0,-.00024,-.00024,0,.00024,.00024,0])[:,None]
            part(out,'blade%d'%j,vec(u,y,v)@Rot.from_euler('z',a).as_matrix().T,'edge')
        tube(out,'hub',[0,0,0],[(.0116,.001),(.01195,.001),(.01195,.022),(.0116,.022),(.0116,.001)],'steel')
        for s in [-1,1]:
            solid(out,'ear',[0,s*.062,.006],.047,.025,.014,.011,'grip',.002)
            solid(out,'inlay',[0,s*.062,.020],.027,.004,.0005,.0019,'brass')
    return out
def vessel(drawer=False):
    out=[]
    w,d,h=(.261,.181,.081) if drawer else (.265,.211,.046)
    mat='sage' if drawer else 'china'
    solid(out,'floor',[0,0,0],w-.004,d-.004,.005,.015,mat)
    lip(out,'bowl',[0,0,0],w,d,.017,[(.003,0),(.001,.003),(0,h-.004),(-.001,h-.002),(0,h),(.003,h),(.0045,h-.002),(.005,.005),(.003,0)],mat)
    if not drawer:
        solid(out,'septum',[0,0,.005],.004,d-.009,h-.006,.0019,mat)
        for s in (-1,1):
            solid(out,'catch',[s*.134,0,h-.006],.004,.048,.004,.0019,'sage')
    else:solid(out,'pull',[0,-.097,.034],.114,.014,.019,.006,'brass')
    return out
def cover(i):
    out=[]
    solid(out,'enamel',[0,0,0],.268,.214,.005,.018,['jade','saffron'][i],.0014)
    lip(out,'seal',[0,0,0],.263,.209,.016,[(.006,.005),(.005,.007),(.003,.0075),(.002,.005)],'china')
    for s in (-1,1):
        solid(out,'spring',[s*.138,0,-.009],.003,.046,.014,.0014,'grip')
        solid(out,'lip',[s*.133,0,.005],.013,.046,.003,.004,'grip')
        solid(out,'hook',[s*.136,0,-.009],.005,.045,.002,.002,'grip')
    return out
def fixtures():
    pieces={'board':[]}
    solid(pieces['board'],'endgrain',[0,0,-.016],.576,.538,.016,.035,'maple',.003)
    for i,x in enumerate(BX):
        pieces['box_'+str(i)]=[(k,g+[x,BY,-.016],m,u,r) for k,g,m,u,r in vessel()]
    rail=pieces['guide']=[]
    for s in (-1,1):
        solid(rail,'runner',[DX+s*.136,0,-.016],.007,.449,.027,.0034,'steel')
        solid(rail,'stop',[DX+s*.118,.201,-.016],.026,.008,.02,.003,'grip')
    return pieces
