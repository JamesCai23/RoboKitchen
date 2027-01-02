"""Material coordinates in millimetres. The same patches feed mass, collision, USD and imaging."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import trimesh as tm
from scipy.spatial.transform import Rotation
V=np.array
pi=np.pi
def rot(axis,a): return Rotation.from_euler(axis,a,degrees=True).as_matrix()
I=np.eye(3)
A=V([393.,-111.,37.])
B=V([393.,111.,37.])
BIN=V([-53.,269.,0.])
BLOCK=V([191.,259.,0.])
SHIFT=V([1.334,.265,.912])
WATER=V([.82990116,.47357758,1.1395])*1000-SHIFT*1000
# material, sRGB, roughness, metalness, room equilibrium C
M=[
 ('maple','ba8752',.43,0,21.4),('quartz','858987',.47,0,21.1),
 ('carbon','2b3536',.34,.2,21.2),('satin','abb5b9',.27,.88,20.8),
 ('hone','d7dee4',.15,.95,20.8),('walnut','663922',.32,0,21.3),
 ('brass','c69957',.22,.76,21.3),('china','e8ece5',.28,0,21.5),
 ('sage','648979',.31,0,21.3),('teal','164843',.32,0,21.3),
 ('rind','33582b',.34,0,18.),('cortex','e1e8bc',.27,0,17.6),
 ('peduncle','779043',.6,0,18.2),('blossom','a7834b',.68,0,18.1),
 ('pith','edefc8',.35,0,17.6),('seed','f2e6b2',.31,0,17.6),
 ('jet','88cfe2',.09,.36,13.5),('lcd','94bab2',.26,.25,21.6),
 ('ochre','b56e34',.38,0,21.3),('steelBrush','87969a',.35,.75,20.6)]
@dataclass
class Patch:
    owner: str
    mat: int
    p: np.ndarray
    f: np.ndarray
    seam: str=''
    def __post_init__(self):
        self.p=np.array(self.p,float).reshape(-1,3)
        self.f=np.array(self.f,np.int32).reshape(-1,3)
        a,b,c=self.p[self.f].transpose(1,0,2)
        nf=np.cross(b-a,c-a)
        self.area=np.linalg.norm(nf,axis=1).sum()/2
        n=np.zeros_like(self.p)
        for j in self.f.T: np.add.at(n,j,nf)
        self.n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
def grid(o,m,pts,s='',rev=False,wrap=False,cap=False):
    h,w,_=pts.shape
    a=np.arange(h*w).reshape(h,w)[:-1]
    b=np.roll(a,-1,1)
    if not wrap:a,b=a[:,:-1],b[:,:-1]
    f=np.stack([a,b,b+w,a,b+w,a+w],-1).reshape(-1,3)
    if cap:
        j=np.arange(1,w-1)
        g=np.stack([j*0,j+1,j],1)
        f=np.vstack((f,g,g[:,::-1]+w*(h-1)))
    return Patch(o,m,pts,f[:,::-1] if rev else f,s)
def ring(w,d,r,n=10):
    a=np.linspace(0,pi/2,n)[None,:]+np.arange(4)[:,None]*pi/2
    return np.stack([np.cos(a)*r+V([1,-1,-1,1])[:,None]*(w/2-r),
                     np.sin(a)*r+V([1,1,-1,-1])[:,None]*(d/2-r)],-1).reshape(-1,2)
def shell(o,m,c,layers,R=I):
    return grid(o,m,np.stack([np.c_[p,np.full(len(p),z)]@R.T+c for z,w,d,r in layers
                            for p in [ring(w,d,r)]]),wrap=True,cap=True)
def slab(o,m,c,w,d,h,r,e=1,R=I):
    e=min(e,h*.48,r*.95)
    return shell(o,m,c,[(z,w-2*q,d-2*q,r-q) for z,q in [(0,e),(.27*e,.32*e),(e,0),(h-e,0),(h-.27*e,.32*e),(h,e)]],R)
def tube(o,m,c,profile,R=I,n=36):
    a=np.arange(n)*2*pi/n
    return grid(o,m,np.stack([np.stack((r*np.cos(a),r*np.sin(a),a*0+z),1)@R.T+c for z,r in profile]),wrap=True,cap=True)

# x planes shared by each side of a transverse cut
def stations(k):
    return V([-108-4*k,-79-4*k,0,12.1,25.4,38,51.9,64,77,94+2*k],float)+V([0,0,0,.9,-.5,.55,-.9,.8,1,0])*k
def profile(x,a,k):
    # baby fruit, star-ribbed stalk and scalloped button scar
    x,a=np.broadcast_arrays(x,a)
    t=x-stations(k)[1]; u=x-stations(k)[-2]
    bulb=np.clip(x/77,0,1)
    y0=(1-2*k)*(6.3*bulb**2+.12*np.sin(pi*x/(79+4*k)))
    r=9.71+.18*k+.16*np.sin(x/18+k)+bulb*(5.5+k*.5)+.5*np.sin(bulb*pi)
    r=np.where(t<0,np.interp(t,[-35,-32,-28,-22,-16,-12,-10,-6,0],[3,4.3,4.15,5,5.1,6.4,7.2,9,9.55+.34*k]),r)
    r*=np.where(u>0,np.sqrt(np.maximum(.018,1-(u/(17+1*k))**2)),1)
    a1=a+.003*x+.7*k
    ribs=(.014*np.sin(5*a1)+.009*np.sin(10*a1+.5)+.006*np.cos(17*a1+x*.17)+.003*np.sin(29*a+x*.8))
    r*=1+ribs+np.clip((-t-4)/10,0,1)*(.16*np.cos(5*a1)+.05*np.cos(10*a1))
    return y0+r*np.cos(a),r*np.sin(a)*(.99+.016*np.cos(x/12+k))
@lru_cache(None)
def seeds(k):
    rng=np.random.default_rng(223+k)
    return V([(x, (1-2*k)*(6.3*max(0,x/77)**2+.12*np.sin(pi*x/(79+4*k)))+r*np.cos(a),r*np.sin(a),rng.uniform(2.4,3.55),rng.uniform(.7,1.18),rng.uniform(.42,.67),a)
              for row in range(6) for x in np.arange(19)*8.15-74+rng.uniform(0,6)+rng.normal(0,.44,19)
              for a in [[.065,.43,1.70,2.19,4.07,4.79][row]+.036*k+.0029*x+rng.normal(0,.04)]
              for r in [(4.65+.029*max(0,x))+rng.normal(0,.22)]])
def anatomy(p,k):
    x,y,z=p.T
    y=y-(1-2*k)*(6.3*np.clip(x/77,0,1)**2+.12*np.sin(pi*x/(79+4*k)))
    a=np.arctan2(z,y); r=np.hypot(y,z)
    R=9.75+.18*k+.16*np.sin(x/18+k)+np.clip(x/77,0,1)*(5.5+k*.5)+.5*np.sin(np.clip(x/77,0,1)*pi)
    r0=R*(1+.014*np.sin(5*(a+.003*x+.7*k))+.009*np.sin(10*(a+.003*x+.7*k)+.5))
    mat=np.where(r>r0-.78,10,np.where(r<R*(.52+.116*np.cos(3*(a-.3*k-.0029*x))),14,11))
    for X,Y,Z,L,U,D,A0 in seeds(k):
        j=np.where((abs(x-X)<L)&(abs(p[:,1]-Y)<1.6)&(abs(z-Z)<1.6))[0]
        dy=p[j,1]-Y; dz=z[j]-Z
        t=((x[j]-X)/L)**2+((dy*np.cos(A0)+dz*np.sin(A0))/U)**2+((dz*np.cos(A0)-dy*np.sin(A0))/D)**2
        mat[j[t<=1]]=15
    return mat
def fruit(k):
    tag='c'+str(k+1)
    xs=stations(k)
    P=[]
    # Radial sectors meet at the true y=0 and z=0 planes in the straight section.
    for i,(lo,hi) in enumerate(zip(xs,xs[1:])):
        for q in (range(4) if i==1 else [None]):
            o=tag+('_stem' if i==0 else '_q'+str(q) if i==1 else '_tip' if i==8 else '_r'+str(i-2))
            a=np.linspace(0,2*pi,97) if q is None else np.linspace(q*pi/2,(q+1)*pi/2,25)
            x=np.linspace(lo,hi,int((hi-lo)/1.48)+3)
            def surf(x,a):
                y,z=profile(x,a,k)
                if q is not None:
                    # intersect mild bow with central plane
                    y=np.where(abs(np.cos(a))<1e-6,0,y)
                    z=np.where(abs(np.sin(a))<1e-6,0,z)
                return np.stack(np.broadcast_arrays(x,y,z),-1)
            pts=surf(x[:,None],a)
            if i==0:
                j=np.searchsorted(x,hi-10)
                P.extend([grid(o,12,pts[:j+1]),grid(o,10,pts[j:])])
            elif i==8:P.extend([grid(o,10,pts[:-1]),grid(o,13,pts[-2:])])
            else:P.append(grid(o,10,pts))
            for side in [0,1]:
                X=[lo,hi][side];b=i+side
                # Matched slightly fibrillated surfaces. Only the central section has sector boundaries.
                edge=pts[-side]; cen=V([X,0 if b<=2 else np.mean(edge[:-1,1]),0])
                F=np.linspace(0,1,23)[:,None,None]
                p=cen+F*(edge-cen)
                if b==0 or b==9:
                    p[:,:,0]+=(1-F[:,:,0])*(.7 if b==0 else .3)
                else:
                    p[:,:,0]+=.032*np.sin(p[:,:,1]*3.2)*np.sin(p[:,:,2]*2.1)*np.sin(F[:,:,0]*pi)
                P.append(grid(o,12 if b==0 else 13 if b==9 else 11,p,tag+'x'+str(b) if 0<b<9 else '',bool(side)))
            if q is not None:
                for side in [0,1]:
                    e=pts[:,-side]
                    cen=e.copy(); cen[:,1:]=0
                    p=cen[:,None,:]+np.linspace(0,1,23)[None,:,None]*(e-cen)[:,None,:]
                    s=tag+('y' if (q+side)%2 else 'z'+('p' if q in (0,3) else 'm'))
                    P.append(grid(o,11,p,s,bool(side)))
    return P

def vessel(o,w,d,h,m):
    return [shell(o,m,[0,0,0],[(0,w-17,d-17,17),(1,w-14,d-14,18),(4,w-12,d-12,19),(h-4,w-6,d-6,21),
           (h-3,w-1,d-1,22),(h-2,w,d,22),(h-.4,w-.7,d-.7,22),(h,w-2,d-2,21),(h,w-8,d-8,20),
           (h-1,w-10,d-10,19),(h-3,w-11,d-11,18),(6,w-16,d-16,17),(4,w-18,d-18,16),(3,w-22,d-22,14)])]
def tools():
    P=[]; add=P.append
    # Maple juice channel machined into the board
    add(shell('board',0,[0,0,0],[(0,510,335,15),(1,515,340,17),(3,518,343,19),(13,518,343,19),(15.4,516,341,18),(16,512,337,16),(16,496,321,15),(15.6,494,319,14),(14,491,316,13),(13.5,488,313,12),(14,485,310,11),(15.6,482,307,10),(16,480,305,9)]))
    # stone counter with a through hole
    for x,y,w,d in [(-1430,0,1550,1800),(970,0,1450+530,1800),(-455,545,400,710),(-455,-545,400,710)]:
        if x==970:x=845;w=2200
        add(slab('stone',1,[x,y,-45],w,d,45,.2,.07))
    add(shell('sink',19,[-455,0,0],[(-174,331,307,43),(-169,360,330,44),(-13,390,368,48),(1,399,379,12),(3,410,391,14),(4,411,392,14),(5,407,389,14),(5,394,376,15),(4,389,370,47),(0,385,367,45),(-145,357,333,38),(-158,340,310,34),(-163,320,293,29)]))
    add(tube('drain',3,[-449,0,-163],[(0,47),(1,46),(2,44),(2,36),(.4,34)]))
    for j in range(17):add(tube('drain',2,[-449+26*np.cos(j*2*pi/17),26*np.sin(j*2*pi/17),-162.6],[(0,3.2),(.1,3)]))
    # bent gooseneck
    a=np.linspace(0,2*pi,33)
    curve=[(211,0,0),(211,277,0)]+[(105.5+105.5*np.cos(t),277+105.5*np.sin(t),t) for t in np.linspace(.06,pi,40)]+[(0,274,pi)]
    add(grid('tap',3,np.stack([np.stack((-449+12*np.cos(a),y+12*np.sin(a)*np.cos(t),z+12*np.sin(a)*np.sin(t)),1) for y,z,t in curve])))
    add(tube('tap',3,[-449,211,0],[(0,27),(2,27),(4,21),(60,21),(63,18),(65,12)]))
    add(tube('tap',3,[-449,0,268],[(0,13),(1,15),(24,15),(28,12)]))
    add(tube('tap',2,[-449,0,267],[(0,11),(1,11)]))
    # dual channel bench scale
    add(slab('scale',2,[393,0,0],249,433,23,25,4))
    add(slab('scale',19,[393,0,23],246,430,5,24,2))
    for j,(pan,o) in enumerate([(A,'tub_a'),(B,'tub_b')]):
        add(tube('scale',2,pan-[0,0,9],[(0,57),(4,56)]))
        add(slab('pan'+str(j),3,pan-[0,0,5],218,191,5,21,1.7))
        P+=vessel(o,212,184,29,7 if j==0 else 8)
        add(slab(o,18 if j==0 else 9,[0,-90.5,9],86,2.2,14,1,.75))
        add(slab('lcd'+str(j),17,pan+[116,0,-8.95],15,91,1.6,3,.5))
        add(tube('scale',9,pan+[116,-60,-9],[(0,6),(2,6),(2.5,5)]))
    for p in vessel('bin',286,131,55,9):
        p.p+=BIN;add(p)
    # blind mortise with bottom stop
    add(shell('block',5,BLOCK,[(0,96,85,8),(2,99,88,10),(183,93,83,10),(186,90,80,9),(187,87,77,8),(187,59,9,2),(185,55,6,1.8),(30,55,6,1.8)]))
    # full tang knife, tapering spine, ground bevel, forged bolster and scales
    x=np.array([-57,-56,-54,-46,-18,20,43,55,66,78,89,98,105,110,113])
    bot=V([1,.2,0,0,0,0,0,.3,1.1,3.4,7,11,15,19,22])
    top=V([43,44,44.5,44.6,44.8,44.7,44.3,43.8,43,41.5,39,36,32,27,22.25])
    t=np.interp(x,[-57,20,80,113],[1.22,1,.69,.08])
    sections=np.array([np.stack([x,t*y,bot+(top-bot)*z],1) for y,z in [(-.04,0),(-.39,.09),(-1,.98),(-.95,1),(.95,1),(1,.98),(.39,.09),(.04,0),(-.04,0)]]).transpose(1,0,2)
    for j in range(8):add(grid('knife',4 if j in (0,2,3,4,6,7) else 3,sections[:,j:j+2],rev=True))
    for j in [0,-1]:add(Patch('knife',3,sections[j],[[0,h,h+1] for h in range(1,7)]))
    def grip(mat,prof):
        add(grid('knife',mat,np.stack([np.c_[np.full(40,x),ring(w,h,r)+[0,z]] for x,w,h,r,z in prof]),wrap=True,cap=True))
    grip(3,[(-74,17,26,6,31),(-68,18,25,6,31),(-62,14,23,6,32),(-57,4,24,1.8,32)])
    grip(5,[(-184,13,19,5,28),(-182,19,25,7,28),(-178,20,27,7,29),(-164,19,25,7,30),(-151,18,23,7,31),(-115,19,25,7,32),(-86,17,24,7,32),(-74,17,26,6,31)])
    for j,x in enumerate([-166,-122,-85]):
        add(tube('knife',6,[x,0,30.5], [(-[9.9,9.8,8.9][j],2.7),(0,3),([9.9,9.8,8.9][j],2.7)],rot('x',90)))
    return P
@lru_cache(None)
def model():return tools()+fruit(0)+fruit(1)
def points(o):return np.vstack([p.p for p in model() if p.owner==o])
def solids():
    out={}
    for o in dict.fromkeys(p.owner for p in model() if p.owner.startswith('c')):
        ps=[p for p in model() if p.owner==o]
        mesh=tm.util.concatenate([tm.Trimesh(p.p,p.f,process=False) for p in ps])
        mesh.merge_vertices(digits_vertex=6);mesh.update_faces(mesh.nondegenerate_faces())
        if mesh.volume<0:mesh.invert()
        assert mesh.is_watertight and mesh.is_winding_consistent,(o,mesh.volume,mesh.is_watertight)
        out[o]=mesh
    return out
