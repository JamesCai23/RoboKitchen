"""Conservative pre-bake surface transport and finite-capacity tin contact."""
import numpy as np
from scipy.ndimage import gaussian_filter

AREA = .296*.196
RHO = .99e6  # g/m3 of folded batter
WET = .00006 # m, resolvable mobile film

class Wetting:
    def init_wet(self, X, Y):
        self.X,self.Y = X,Y
        self.cell_area = AREA/X.size
        self.m_to_z = 1./(RHO*self.cell_area)
        self.tin_T = 21.
        self.paper_T = 21.
        self.tin_heat_J = 0.
        self.tin_capacity = 390*.90 + 5*2.0
        self.fruit = np.empty((0,5))
        self.cust = np.empty((0,5))
        self.pending = {'jam':[], 'cream':[]}
        self.icing = []
        self.charge = 0
        self.white = np.empty((0,6))
        self.icing_index = None
        self.impact = None
        self.base_heat = self.base.copy()
        self.depth_map = self.base.copy()

    def pour_hit(self,xy,m,T):
        # Finite contact radius. No Gaussian tail reaching an empty wall.
        x,y = xy
        k = np.maximum(0.,1.-((self.X-x)**2+(self.Y-y)**2)/.030**2)**1.5
        amount = k*(m/k.sum())
        self.base += amount
        self.base_heat += amount*T

    def surface_height(self,xy):
        x = max(0.,min(59.999,(xy[0]/.296+.5)*60))
        y = max(0.,min(39.999,(xy[1]/.196+.5)*40))
        i,j = int(x),int(y)
        rx,ry = x-i,y-j
        z = self.depth_map if self.started else self.base
        val = (z[j,i]*(1-rx)+z[j,i+1]*rx)*(1-ry)+(z[j+1,i]*(1-rx)+z[j+1,i+1]*rx)*ry
        return val if self.started else val*self.m_to_z

    def flow(self,h):
        if self.icing:
            self.white = np.vstack((self.white,self.icing))
            self.icing.clear()
            self.icing_index = self.cell_ids(self.white,self.shrink)
        if self.started or not self.base.any():return
        for kind,key in [('jam','fruit'),('cream','cust')]:
            buf = self.pending[kind]
            if buf:
                setattr(self,key,np.vstack((getattr(self,key),buf)))
                buf.clear()
        # Lubrication approximation: gravity mobility ~ thickness cubed,
        # bounded explicit face flux with donor enthalpy and closed walls.
        M,E = self.base,self.base_heat
        span = np.ptp(M)
        if span>1.e-6:
            n = max(1,int(np.ceil(h/.002))) if M.max()>.44 else max(1,int(np.ceil(h/.005)))
            for _ in range(n):
                T = E/np.maximum(1e-15,M)
                dm,de = np.zeros_like(M),np.zeros_like(M)
                for a,b in [(np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])]:
                    thickness = np.maximum(M[a],M[b])*self.m_to_z
                    mobility = np.minimum(.21,(h/n)*62.*(thickness/.016)**3)
                    q = (M[a]-M[b])*mobility
                    e = q*np.where(q>=0,T[a],T[b])
                    dm[a] -= q
                    dm[b] += q
                    de[a] -= e
                    de[b] += e
                M += dm
                E += de
        self.T[:] = np.divide(E,M,out=np.full_like(E,self.paper_T),where=M>1.e-11)

    @staticmethod
    def cell_ids(q,scale=1.):
        x = np.clip(np.rint((q[:,0]/(.296*scale)+.5)*60).astype(int),0,60)
        y = np.clip(np.rint((q[:,1]/(.196*scale)+.5)*40).astype(int),0,40)
        return y*61+x

    def exchange(self,seq,idx,temp,capacity,h,tau,cp):
        # All parcels landing in a cell share its finite thermal reservoir.
        if not len(seq):return
        m = seq[:,2]*cp
        cap = capacity.ravel()
        load = np.bincount(idx,m,minlength=cap.size)
        q = (temp.ravel()[idx]-seq[:,3])*(-np.expm1(-h/tau))
        q *= cap[idx]/np.maximum(1e-12,cap[idx]+load[idx])
        seq[:,3] += q
        joules = np.bincount(idx,q*m,minlength=cap.size)
        temp -= (joules/np.maximum(1.e-12,cap)).reshape(temp.shape)

    def preheat(self,h):
        if not self.base.any():return
        C = self.base*2.5
        T = self.T[2]
        self.exchange(self.fruit,self.cell_ids(self.fruit),T,C,h,32.,3.2)
        self.exchange(self.cust,self.cell_ids(self.cust),T,C,h,24.,3.6)
        # Wet contact through parchment, convection only on occupied cells.
        wet = np.minimum(1.,self.base*self.m_to_z/.001)
        into_tin = h*np.minimum(.0031*wet,.35*C/h)*(T-self.tin_T)
        into_room = h*.00024*wet*(T-21.)
        self.tin_T += (into_tin.sum()-h*3.7*(self.tin_T-21.))/self.tin_capacity
        self.tin_heat_J += into_tin.sum()
        self.paper_T += (self.tin_T-self.paper_T)*(-np.expm1(-h/1.6))
        self.base_heat[:] = self.base*T-(into_tin+into_room)/2.5
        self.T[:] = np.divide(self.base_heat,self.base,out=np.full_like(T,self.paper_T),where=self.base>1.e-11)

    def bottom_flux(self,t,air,ds,on_tin):
        # Metal is a lumped mass; heat withdrawn by the slab leaves the metal.
        # Conductances in W/K. The board takes over after the liner is lifted.
        into_slab = (self.tin_T-t)*(.0031 if air>90 else .0052) if on_tin else .00315*(21.-t)
        q = ds*((3.0 if air>90 else 18.)*(air-self.tin_T)-(into_slab.sum() if on_tin else 0.))
        self.tin_T += q/self.tin_capacity
        self.tin_heat_J += q
        boundary = self.tin_T if on_tin else 21.
        self.paper_T += (boundary-self.paper_T)*(-np.expm1(-ds/1.6))
        return into_slab

    def fields(self,temperature=False):
        def field(q,r):
            if not len(q):return self.X*0,self.X*0
            ix = self.cell_ids(q)
            def kernel(x):
                a = np.bincount(ix,x,minlength=self.X.size).reshape(self.X.shape)
                return gaussian_filter(a,r)
            g = kernel(q[:,2])
            d = kernel(q[:,2]*q[:,3 if temperature else 4])
            return g,np.divide(d,g,out=np.zeros_like(g),where=g>1e-14)
        F,fd = field(self.fruit,1.75)
        C,cd = field(self.cust,1.65)
        return F,C,fd,cd

    def report(self):
        depth = self.base*self.m_to_z
        solid = depth>WET
        return dict(tin_C=self.tin_T,paper_C=self.paper_T,tin_net_J=self.tin_heat_J,
                    deposited_mix_g=self.base.sum(),wet_fraction=solid.mean(),area_cm2=solid.sum()*self.cell_area*1.e4,
                    max_raw_mm=depth.max()*1000,impact=self.impact,
                    custard_g=self.cust[:,2].sum(),custard_parcel_C=None if self.started or not len(self.cust)
                    else np.average(self.cust[:,3],weights=self.cust[:,2]),
                    icing_g=self.white[:,2].sum(),icing_parcels=len(self.white))
