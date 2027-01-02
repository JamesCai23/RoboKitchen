"""SI fluxes, grams and J/g for water and dry matter. Estimated porous contact laws."""
import ctypes as C
import numpy as np
from .design import AMBIENT, PLATE

class Glaze:
    # The receptor is stationary. Each annulus retains its heat when the
    # pancake slides on/off. A backing layer and neighbouring rings conduct.
    dr=.009
    def __init__(self):
        edge=np.arange(17)*self.dr
        self.area=np.pi*np.diff(edge**2)
        self.r=edge[1:-1]
        self.cap=2300.*840.*self.area*np.array([[.0015],[.0025]])
        self.T=np.full((2,len(self.area)),AMBIENT)
        self.received=self.loss=self.peak_W=0.
        self.watts=0.
    def rings(self,r):
        return np.minimum(len(self.area)-1,(r/self.dr).astype(int))
    def step(self,dt,cell,load,coverage):
        inc=np.bincount(cell.ravel(),weights=load.ravel(),minlength=len(self.area))
        covered=np.bincount(cell.ravel(),weights=coverage.ravel(),minlength=len(self.area))
        exposed=np.array([np.maximum(self.area-covered,0.),self.area])
        qair=dt*exposed*(self.T-AMBIENT)*11.
        q=-qair
        q[0]+=inc
        qz=dt*1.5*self.area/.002*(self.T[0]-self.T[1])
        q[0]-=qz
        q[1]+=qz
        qr=dt*1.5*2*np.pi*self.r*np.array([[.0015],[.0025]])*np.diff(self.T)/self.dr
        q[:,:-1]+=qr
        q[:,1:]-=qr
        self.T+=q/self.cap
        self.received+=inc.sum()
        self.loss+=qair.sum()
        self.watts=inc.sum()/dt
        self.peak_W=max(self.peak_W,self.watts)
    def readings(self):
        return dict(surface_rings_C=self.T[0].tolist(),back_rings_C=self.T[1].tolist(),
            dr_m=self.dr,received_J=self.received,transfer_W=self.watts,peak_W=self.peak_W,
            ambient_loss_J=self.loss,balance_J=self.received-self.loss-((self.T-AMBIENT)*self.cap).sum())

class Thermal:
    def setup_heat(self,lib):
        self.heat_columns=lib.heat_columns
        arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        self.heat_columns.argtypes=[C.c_int,C.c_double]+8*[arr]
        self.heat_columns.restype=C.c_int
        self.layers=np.full((3,self.n,self.m),AMBIENT)
        self.water=np.zeros_like(self.layers)
        self.solids=self.water.copy()
        self.fraction=np.array([.087,.087,.826])[:,None,None]
        self.portion=self.weight*(1.19-.36*self.rad**3+.055*self.pores)
        self.portion/=self.portion.sum()
        self.plate=Glaze()
        self.qpan=self.qair=self.qoil=self.vapour=self.free_peak=self.brown_wet_g=0.
        self.dry_peak=AMBIENT
        self.peak_core=AMBIENT
        self.evap=np.zeros(3)
        self.oil_g=0.
        # These two fields depend only on the immutable authored pore chart.
        # Water, solids, thickness and pan/dish contact remain live.
        self._relief=np.clip(1+.30*self.pores-.31*self.rad**4,.34,1.75)
        self._brown_factor=np.clip(1+.47*self.pores,.25,2.1)*np.clip(1.45-1.11*self.rad**4,0,1)
        self._thickness=None

    @property
    def temp(self):
        return self.layers[:2]

    def receive(self,g,oil,Tpan):
        # Oil absorbed on contact enters the first skin at pan temperature.
        added=self.portion*self.fraction*g
        cap=self.solids*1.76+self.water*4.18
        enthalpy=cap*self.layers+added*(.34*1.76+.66*4.18)*AMBIENT
        enthalpy[0]+=self.portion*oil*1.76*Tpan
        self.solids+=.34*added
        self.solids[0]+=self.portion*oil
        self.water+=.66*added
        self.layers[:]=enthalpy/(self.solids*1.76+self.water*4.18)
        self.qoil+=oil*1.76*(Tpan-AMBIENT)
        self.oil_g+=oil
        self._thickness=None
        self.drymass+=.34*g+oil

    def thermal(self,dt,Tpan):
        if not self.mass_in:return 0.
        nz,contact=self.planes()
        side=np.maximum(0,np.stack([nz,-nz]))
        pan=side*(contact==1)[None]
        dish=side*(contact==2)[None]
        area=np.pi*self.radius**2*self.weight
        # Thin wet dough conducts readily. A dry porous crust and air gaps
        # increase both resistances, independently on either material face.
        moisture=np.minimum(1.,self.water[:2]/(self.mass_in*.66*self.portion*.087))
        wet=np.sqrt(moisture)
        relief=self._relief
        hp=pan*area*(146+435*wet)*relief
        ha=(1-pan-dish)*area*14.
        hd=dish*area*(315+120*wet)
        links=area*(.062+.36*wet)/np.maximum(.00036,.48*self.thickness())
        conduct=np.zeros_like(self.layers)
        source=np.zeros_like(conduct)
        conduct[:2]=hp+ha+hd
        source[:2]=hp*Tpan+ha*AMBIENT
        on_dish=dish.any()
        if on_dish:
            radius=np.linalg.norm((getattr(self,"_heat_grid",None) or self.coords(False))[0][...,:2]-PLATE[:2],axis=2)
            rings=self.plate.rings(radius)
            receptor=self.plate.T[0,rings]
            source[:2]+=hd*receptor
        loss=np.empty_like(source)
        energy=np.empty_like(source)
        err=self.heat_columns(self.n*self.m,dt,self.layers,self.water,self.solids,
                              links,conduct,source,loss,energy)
        if err:raise ArithmeticError('boiling active set column '+str(err))
        qpan=dt*(hp*(Tpan-self.temp)).sum()
        self.qpan+=qpan
        self.qair+=dt*(ha*(self.temp-AMBIENT)).sum()
        if on_dish:
            self.plate.step(dt,rings,dt*(hd*(self.temp-receptor)).sum(0),area*dish.sum(0))
        elif self.plate.received:
            self.plate.step(dt,np.array([0]),np.zeros(1),np.zeros(1))
        self.evap+=loss.sum(axis=(1,2))
        self.vapour=self.evap.sum()
        self.sizzle=loss.sum()/dt
        self.free_peak=max(self.free_peak,np.max(self.layers,where=self.water>0,initial=AMBIENT))
        self.dry_peak=max(self.dry_peak,np.max(self.temp,where=self.water[:2]==0,initial=AMBIENT))
        self.peak_core=max(self.peak_core,self.layers[2].max())
        self.gel+=dt*(1-self.gel)*np.maximum(0,self.layers[2]-62)*.009
        np.clip(self.gel,0,1,out=self.gel)
        reaction=pan*(self.water[:2]==0)*np.maximum(self.temp-112,0)*.00115
        reaction*=self._brown_factor
        self.brown+=dt*reaction*(1-self.brown)
        self.face_s+=dt*(pan*self.weight).sum(axis=(1,2))
        self._thickness=None
        return float(qpan/dt)

    def heat_record(self):
        stored=((self.layers-AMBIENT)*(1.76*self.solids+4.18*self.water)).sum()
        latent=self.vapour*2257.
        steam=self.vapour*4.18*(100-AMBIENT)
        remaining=(self.water+self.solids).sum()
        return dict(order=['first','reverse','centre'],water_g=self.water.sum(),
            layer_water_g=self.water.sum(axis=(1,2)).tolist(),layer_vapour_g=self.evap.tolist(),
            layer_mean_C=(self.layers*self.weight).sum(axis=(1,2)).tolist(),
            layer_bounds_C=[[a.min(),a.max()] for a in self.layers],peak_wet_C=self.free_peak,
            peak_dry_face_C=self.dry_peak,peak_core_C=self.peak_core,
            dry_area_fraction=((self.water[:2]==0)*self.weight).sum(axis=(1,2)).tolist() if self.mass_in else [0.,0.],
            latent_J=latent,steam_sensible_J=steam,stored_J=stored,from_pan_J=self.qpan,
            from_oil_J=self.qoil,ambient_loss_J=self.qair,plate=self.plate.readings(),
            residual_g=self.mass_in+self.oil_g-self.vapour-remaining,
            residual_J=self.qoil+self.qpan-stored-latent-steam-self.qair-self.plate.received)
