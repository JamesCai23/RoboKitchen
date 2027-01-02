"""Small-volume syrup model, kg and m. Solutes well mixed on each round.
Each cell spans one sixteenth of an annulus. Inner and outer face, edge,
and underside share fluxes. Only an actual wet contact can feed the dish.
"""
from .scene import *
M=16
TH=np.arange(M)*2*pi/M
DIR=np.stack((np.cos(TH),np.sin(TH)),1)
TANGENT=np.stack((-np.sin(TH),np.cos(TH)))
class Film:
    def __init__(self):
        self.r=np.array([rm(i)-.00056 for i in range(N)])
        self.arc=(self.r*2*pi/M)[:,None,None]*np.array([.42,.81,1.,.74])[None,:,None]
        disk=pi*self.r**2
        self.area=np.stack((.38*disk,.62*disk,2*pi*self.r*W,disk),1)[:,:,None]/M
        self.cell=np.zeros((N,4,M))
        self.dish=np.zeros((N,4))
        self.foot=np.zeros((N,3))
        self.foot_R=np.zeros((N,3,3))
        self.contact_C=np.full(N,21.)
        self.flux=np.zeros(N)
        self.flow=np.zeros(N)
        self.tilt=np.zeros(N)
        self.rho=np.full(N,1040.)
        # Slight differences in capillary uptake along exposed vascular rays.
        phase=np.arange(N)[:,None]*.81
        self.affinity=1+.23*np.sin(3*TH+phase)+.125*np.cos(7*TH-2*phase)
        w=self.area*np.array([1.4,1.75,.69,.46])[None,:,None]*self.affinity[:,None,:]
        self.uptake=w/w.sum((1,2),keepdims=True)
    def depth(self):
        return self.cell/(self.rho[:,None,None]*self.area)
    def boundary(self,h):
        # Rigid pose and support are fixed during a heat solve, including
        # all its thermal subdivisions. Rebuild at every new mechanics tick.
        Rk=np.asarray([h.R[k] for k in FOODS])
        gravity=-Rk[:,2,:2]
        self.tilt=np.arccos(np.clip(Rk[:,2,2],-1,1))
        p=np.asarray([h.x[k] for k in FOODS])
        foot=(p-.00489*Rk[:,:,2]-h.x['plate'])@h.R['plate']
        touching=np.array(['plate|'+k in h.contact_summary for k in FOODS])
        near=touching&(np.linalg.norm(foot[:,:2],axis=1)<.087)&(np.abs(foot[:,2]-.006)<.00045)
        return Rk,gravity@DIR.T,gravity@TANGENT,foot,near

    def step(self,a,boundary,dt,added):
        m=self.cell
        m+=self.uptake*added[:,None,None]
        totals=a.coat.sum(1)
        fraction=a.coat[:,1]/np.maximum(totals,1.e-12)
        self.rho[:]=1000.+420.*fraction
        # Apparent viscosity rises as the film cools and concentrates.
        mu=.00068*np.exp(3.75*fraction+.015*(100.-a.cells[:,-1]))
        Rk,slope,tan,foot,near=boundary
        depth=self.depth()
        velocity=np.minimum(.025,(self.rho*9.81/(3*mu))[:,None,None]*depth**2)
        # Upwind flux from gravity along the two faces and around the rim.
        flow=np.clip(velocity*tan[:,None,:]*dt/self.arc,-.32,.32)
        adv=m*flow
        pos=np.maximum(adv,0.);neg=np.maximum(-adv,0.)
        m+=np.roll(pos,1,2)+np.roll(neg,-1,2)-pos-neg
        radial=np.clip(velocity[:,0]*slope*dt/(.47*self.r[:,None]),-.28,.28)
        f=np.maximum(radial,0.)*m[:,0]+np.minimum(radial,0.)*m[:,1]
        m[:,0]-=f;m[:,1]+=f
        outer=np.maximum(0.,m[:,1]-self.area[:,1]*self.rho[:,None]*.000058)
        down=outer*np.minimum(.33,velocity[:,1]*dt*(.024+np.maximum(slope,0.))/(.28*self.r[:,None]))
        m[:,1]-=down;m[:,2]+=down
        edge=np.maximum(0.,m[:,2]-self.area[:,2]*self.rho[:,None]*.000048)
        drain=edge*np.clip(velocity[:,2]*dt*Rk[:,2,2,None]/W,0.,.35)
        m[:,2]-=drain;m[:,3]+=drain
        self.flux=(abs(adv).sum((1,2))+(abs(f)+down+drain).sum(1))
        self.flow+=self.flux
        # Wettable foot. A capillary bridge transfers the excess only at
        # support, leaving pinned liquid behind when the piece is lifted.
        excess=np.maximum(0.,m[:,3]-self.area[:,3]*self.rho[:,None]*.000016)
        leak=excess*near[:,None]*(-np.expm1(-dt*2.35))
        m[:,3]-=leak
        kg=leak.sum(1)
        first=(self.dish.sum(1)==0.)&(kg>0)
        self.foot[first]=foot[first]
        self.foot_R[first]=Rk[first]
        q=a.coat*(kg/np.maximum(1.e-14,totals))[:,None]
        self.contact_C+=(a.cells[:,0]-self.contact_C)*kg/np.maximum(1.e-14,self.dish.sum(1)+kg)
        self.contact_C+=(21.-self.contact_C)*(-np.expm1(-dt*.135))
        self.dish+=q
        a.coat-=q
    def interface(self,i):
        # Interpolate local thickness to the end grain and curved wall.
        t=np.linspace(0,M,len(T))
        d=self.depth()[i]
        q=np.array([np.interp(t,np.arange(M+1),np.r_[row,row[0]]) for row in d])
        return q
