"""Reconstruction of gravy retained on the two plates. One mm plan cells."""
from .anatomy import *
from scipy.ndimage import maximum_filter, distance_transform_edt

class Plate:
    def __init__(self,i,b):
        self.i=i
        self.origin=PL[i,:2]-.13
        self.y,self.x=np.mgrid[0:261,0:261]*.001
        self.x+=self.origin[0]
        self.y+=self.origin[1]
        self.rim=np.hypot(self.x-PL[i,0],self.y-PL[i,1])
        self.floor=PL[i,2]+np.interp(self.rim,[.0923,.10366,.12638,.139],[0,.001,.00612,.015])
        self.owner=np.full(self.floor.shape,-1,int)
        self.center=plate_xy(i).copy()
        self.grams=self.vol=self.rad=0.
        self.mesh=None
        self.pigment=None
        self.bed=np.zeros_like(self.floor)
        # Measure the solids currently on the plate, including the actual
        # edges of the rice serving. Preserve interstitial space on the sides.
        for j in list(range(i*9,i*9+9))+list(range(18+5*i,23+5*i))+[R+i,L+i]:
            if j==R+i:
                pts=grains(i)[0]+b.p[j]
                v=pts
            else:
                pts,faces,_,_=meat(j,b) if j<18 else onion(j-18,b) if j<28 else turn(lime(i),b.p[j])
                v=np.vstack([pts,pts[faces].mean(1)])
            ix=np.rint((v[:,:2]-self.origin)*1000).astype(int)
            ok=(ix>=0).all(1)&(ix<261).all(1)
            z=np.zeros_like(self.floor)
            np.maximum.at(z,(ix[ok,1],ix[ok,0]),v[ok,2])
            if j>=18:z=maximum_filter(z,size=3)
            sel=z>self.floor
            self.owner[sel]=j
            self.floor[sel]=z[sel]
        self.surface=self.floor.copy()
        self.base=self.floor-PL[i,2]
        self.relief=noise(i,31,self.x-1.,self.y-PL[i,1],.010,.012)
        self.fine=noise(i,32,self.x-1.,self.y-PL[i,1],.003,.0025)
        self.speck=noise(i,33,self.x-1.,self.y-PL[i,1],.0014,.0013)
        meat_mask=(self.owner>=0)&(self.owner<18)
        self.dist=distance_transform_edt(~meat_mask)*.001
        self.edge=np.exp(-self.dist/.0027)
        self.target=0.
    def sample(self,x,y):
        if np.isscalar(x) and np.isscalar(y):
            # Single ballistic packet. Same nearest one-mm cell as the
            # vector form for a flexible leaf, without a temporary stack.
            X=max(0,min(260,round((x-self.origin[0])*1000)))
            Y=max(0,min(260,round((y-self.origin[1])*1000)))
            return self.surface[Y,X],-2 if self.bed[Y,X]>.00002 else self.owner[Y,X]
        X,Y=np.clip(np.rint((np.stack([x,y],-1)-self.origin)*1000),0,260).astype(int).T
        return self.surface[Y,X],np.where(self.bed[Y,X]>.00002,-2,self.owner[Y,X])
    def add(self,p,g):
        self.center+=(p[:2]-self.center)*g/(self.grams+g)
        self.grams+=g
        # Gravity-driven spread arrested by yield stress and the rolled rim.
        self.target=min(.112,.013+math.sqrt(self.grams*1e-6/(pi*.0068)))
    def spread(self,b,dt):
        if self.grams<=0:return
        dx=self.x-self.center[0]
        dy=self.y-self.center[1]
        self.rad=min(self.target,self.rad+dt*math.sqrt(.024*9.81))
        a=ANGLE[self.i]
        r=np.hypot(1.04*(dx*cos(a)+dy*sin(a)),.86*(dy*cos(a)-dx*sin(a)))
        # Wetted distance to either the spreading front or the dish perimeter.
        wick=.010*np.exp(-self.dist/.012)*min(1.,self.grams/75)
        margin=np.minimum(self.rad-r+wick,.119-self.rim)+.0051*self.relief+.00127*self.fine
        w=smooth(margin/min(.019,.44*self.rad))
        ripple=.00104*self.relief+.00041*self.fine+.000165*self.speck
        meniscus=.00064*np.exp(-np.maximum(margin,0)/.004)+.00069*self.edge
        # Solve the displaced volume, leaving high chicken surfaces exposed.
        # The thin film on the raised meat is carried by its own tissue mesh.
        z0=meniscus+w*ripple
        lo,hi=0.,.12
        for _ in range(22):
            level=(lo+hi)/2
            d=np.maximum(0.,w*(level+z0)-self.base)
            if d.sum()>self.grams:hi=level
            else:lo=level
        # At first contact all liquid can still sit atop the receiving piece.
        # Retain it locally until it can flow down onto the ceramic.
        if d.sum()<.98*self.grams:
            d+=w*(self.grams-d.sum())/max(w.sum(),1.e-12)
        self.bed=d*(self.grams/d.sum())
        self.vol=float(self.bed.sum())
        self.surface=self.floor+self.bed
        # Continue the free surface a cell into contact with the actual tissue.
        # Never extrude a vertical skirt up a dry chicken or rice boundary.
        self.visible=PL[self.i,2]+w*(level+z0)
        self.visible=np.where(self.bed>0,self.surface,self.visible)
        self.mesh=None
    def pool(self,b,color):
        if self.pigment is None:
            # The bowl pigment and plate-local pulp do not change during
            # service. The support and contact boundary still move every step.
            w=self.relief*.074+self.fine*.069+self.speck*.042
            base=mix(mix(color,[.59,.114,.012],.43),[.959,.405,.049],np.clip(.14+.15*self.relief+.14*self.fine,0,.7))
            col=mix(base,[.427,.038,.003],np.clip((self.fine+.34*self.speck-.81)*.64,0,.89))
            col=mix(col,[.083,.142,.012],np.clip((self.speck+.37*self.relief-1.57)*1.8,0,.92))
            col*=np.clip(1+w,.58,1.3)[...,None]
            self.pigment=col.reshape(-1,3)
        if self.mesh is None:
            f=grid(*self.x.shape,False)
            # Close subcell gaps at the contact line beneath sloped sides.
            valid=maximum_filter(self.bed>.000012,size=5).ravel()
            f=f[valid[f].any(1)]
            used=np.zeros(self.x.size,dtype=bool)
            used[f]=True
            ids=np.flatnonzero(used)
            index=np.empty(used.size,dtype='i')
            index[ids]=np.arange(len(ids),dtype='i')
            v=np.stack([a.ravel()[ids] for a in (self.x,self.y,self.visible)],axis=1)
            self.mesh=(v,index[f],self.pigment[ids])
        v,f,c=self.mesh
        return v,f,c,np.broadcast_to(b.tp[self.i],(len(v),))
