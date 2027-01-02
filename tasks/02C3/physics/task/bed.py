"""Local starch surface. Metres above pot floor. Same field drives mesh and contacts."""
from .model import A, POT, np, pile_height

def sp(x,n):return np.sign(x)*np.abs(x)**n

def relief(x,y,z):
    sin,cos=np.sin,np.cos
    a=328*x-177*y+263*z+.68*sin(614*y+78*z)
    b=150*x+395*y-139*z+.42*sin(618*x-539*z)
    c=814*x+1174*y+331*z+.75*sin(589*y+745*z)
    d=1052*x-876*y-835*z+.61*cos(932*x+83*y)
    return (.00145*sp(sin(a)*cos(b),.63)+.00086*sin(1.85*b+.32*cos(c))*cos(1.8*a)
            +.00065*sp(sin(c+.26*d)*cos(d),.58)+.00047*sin(1.71*c-1.23*d)*sin(.58*c+d)
            +.00032*cos(2.17*c-.71*b)*cos(2.07*d-.55*a))

class Bed:
    # Work density interpolated in deformed pan coordinates, 5 mm node pitch.
    axis=np.linspace(-.080,.080,33)
    X,Y=np.meshgrid(axis,axis)
    def __init__(self):
        self.J=np.zeros_like(self.X)
        self.beat=np.zeros_like(self.X)
        self.dent=np.zeros_like(self.X)

    def load(self,tip,joules,beat=False):
        d2=(self.X-tip[0])**2+(self.Y-tip[1])**2
        radius=.050 if beat else .071
        weight=np.maximum(0.,1-d2/radius**2)**2
        field=self.beat if beat else self.J
        field+=joules*weight/max(1.,weight.sum())

    def remove(self,tip,g):
        # Sample volume from estimated 0.76 g/ml cooked mash.
        w=np.exp(-((self.X-tip[0])**2+(self.Y-tip[1])**2)/(2*.006**2))
        self.dent+=w/w.sum()*g/(760000*.005**2)

    def weights(self,x,y):
        # All three fields use exactly the same footprint and arithmetic.
        u,v=np.clip(16+x*200,0.,31.99999),np.clip(16+y*200,0.,31.99999)
        i,j=np.asarray(u,int),np.asarray(v,int)
        u,v=u-i,v-j
        return u,v,i,j,i+1,j+1

    def sample(self,field,w):
        u,v,i,j,ip,jp=w
        return (1-v)*((1-u)*field[j,i]+u*field[j,ip])+v*((1-u)*field[jp,i]+u*field[jp,ip])

    def height(self,x,y):
        # Fluffy starch, swept furrows, then local bulking and ridges as
        # the fish enters the matrix. No area is driven by total fork load.
        w=self.weights(x,y)
        strain=1.-np.exp(-self.sample(self.J,w)/.00072)
        beat=1.-np.exp(-self.sample(self.beat,w)/.0018)
        h=.032+beat*.0017*np.sin(207*y+58*x)*np.cos(99*x)-self.sample(self.dent,w)
        h=h+(pile_height(x,y)-h)*strain
        return h+.72*relief(x,y,h-.016)

    def patch(self,x,y):
        # Five points under a curled myotome. The outside can overhang
        # the starch, but only actual bearing points can supply support.
        dx=A(0,-.011,.011,0,0)
        dy=A(0,0,0,-.004,.004)
        sx,sy=np.asarray(x)[...,None]+dx,np.asarray(y)[...,None]+dy
        weight=((abs(sx)<=.070*(1-.145*(sy/.070)**6))&
                (abs(sy)<=.070*(1-.072*(sx/.070)**6)))*A(4,1,1,1,1)
        total=weight.sum(axis=-1)
        return (self.height(sx,sy)*weight).sum(axis=-1)/np.maximum(1,total)

    def seams(self):
        t=np.r_[np.linspace(-.0698,-.0002,16),np.linspace(.0002,.0698,16)].reshape(2,16)
        return np.stack([self.height(0*t,t),self.height(t,0*t)])
