"""Food model in SI. Inputs are instantaneous physical boundary conditions and witness contacts.
No control stage, success bit or timer is supplied to the material laws.
"""
from dataclasses import dataclass
import numpy as np
from .anatomy import Cut,Mesh
from .grains import intersect, deposited
from .fork_surface import exposed_fibres

@dataclass(frozen=True)
class Contact:
    pair:tuple[str,str]
    xyz_m:tuple
    normal_N:float
    shear_N:float
    slip_m:float
    impulse_Ns:float
    work_J:float
    released_J:float=0.
    moved_kg:float=0.
    def __post_init__(self):
        if not np.isfinite([*self.xyz_m,self.normal_N,self.shear_N,self.slip_m,self.impulse_Ns,self.work_J,self.released_J,self.moved_kg]).all():
            raise ValueError('nonfinite contact')
        if min(self.normal_N,self.slip_m,self.impulse_Ns,self.work_J,self.released_J,self.moved_kg)<0 or self.normal_N>32:
            raise ValueError('outside contact envelope')

class Fillet:
    def __init__(self,i):
        self.cut=c=Cut(i)
        self.key=c.key
        self.base=c.skin()
        self.mass0=c.measure()['mass_kg']
        self.shape=(5,c.n,9)
        a,b,h=self.shape
        u,v,w=np.meshgrid((np.arange(a)+.5)/a,(c.edges[1:]+c.edges[:-1])/2,(np.arange(h)+.5)/h,indexing='ij')
        self.center=c.xyz(u,v,w)
        d=np.stack(np.gradient(self.center,axis=(0,1,2)),-2)
        self.dx,self.dy,self.dz=np.linalg.norm(d,axis=-1).transpose(3,0,1,2)
        vol=np.linalg.det(d)
        if np.min(vol)<=0:raise ValueError('inverted control volume')
        self.vol=vol*(self.base.volume/vol.sum())
        fatfrac=c.fat[:-1]/(np.diff(c.edges)*c.length)
        self.fatfrac=np.broadcast_to(fatfrac[None,:,None],self.shape)+.26*c.end_fascia(u,v,w)
        weights=self.vol*(1058.-140.*self.fatfrac)
        self.m=self.mass0*weights/weights.sum()
        self.capacity=self.m*(3640-1300*self.fatfrac)
        self.water0=self.m*(.724-.62*self.fatfrac)
        self.fat0=self.m*(.043+.76*self.fatfrac)
        self.temperature=np.full(self.shape,6.+.4*i)
        self.set,self.dry,self.evaporated,self.drip,self.rendered,self.brown=[np.zeros_like(self.m) for _ in range(6)]
        self.coat={k:np.zeros((a,b)) for k in ('olive_oil','salt','black_pepper','juice')}
        self.top=self.center[:,:,-1].copy()
        self.top[:,:,2]=c.xyz(u[:,:,-1],v[:,:,-1],np.ones((a,b)))[:,:,2]
        # Approximate distance from each surface control volume centre to air.
        self.free=np.zeros_like(self.m)
        self.base_area=self.vol[:,:,0]/self.dz[:,:,0]
        self.area=self.vol[:,:,-1]/self.dz[:,:,-1]
        self.free[:,:,-1]=self.area
        for side in (0,-1):
            self.free[side,:,:]+=self.vol[side,:,:]/self.dx[side,:,:]
            self.free[:,side,:]+=self.vol[:,side,:]/self.dy[:,side,:]
        self.boundary_R=.5*np.minimum(np.minimum(self.dx,self.dy),self.dz)/(.514-.28*self.fatfrac)
        self.exposed_face=self.free>0
        self.seam_xyz=c.xyz(u[:,:-1],np.broadcast_to(c.edges[1:-1][None,:,None],u[:,:-1].shape),w[:,:-1])
        # Normal conductance across opposing faces, series resistance through myosepta.
        self.links=[]
        for axis,length in enumerate((self.dx,self.dy,self.dz)):
            left=[slice(None)]*3
            right=left.copy()
            left[axis]=slice(None,-1)
            right[axis]=slice(1,None)
            left,right=tuple(left),tuple(right)
            k=.514-.28*self.fatfrac
            resistance=.5*(length[left]/k[left]+length[right]/k[right])
            if axis==1:
                resistance+=c.fat[None,1:-1,None]*(1/.21-1/.514)+.000125/.30
            contact=.5*((self.vol/length)[left]+(self.vol/length)[right])
            self.links.append((left,right,contact/resistance,contact))
        self.gap=np.zeros((a,b-1,h))
        self.work=np.zeros_like(self.gap)
        self.edgeWork=0.
        self.contact_vapor=None
        self.heat_J=self.loss_J=self.sensible_J=0.
        self.runoff=0.
        self.edge_flow=np.zeros((2,b))
        self.grains=[]
        self.strokes=[]
        self._index()
        self._rawT=self.temperature.copy()

    def _index(self):
        m=self.base
        u,v,w=m.uvw.T
        a,b,h=self.shape
        self.idx=(np.minimum((u*a).astype(int),a-1),m.block,np.minimum((w*h).astype(int),h-1))
        left=np.isclose(v,self.cut.edges[m.block],atol=1e-10,rtol=0)
        right=np.isclose(v,self.cut.edges[m.block+1],atol=1e-10,rtol=0)
        inner=(left&(m.block>0))|(right&(m.block<b-1))
        # Paired walls are only submitted to rasterization where actually open.
        self.inside=np.all(inner[m.face],axis=1)
        # Two opposing V values cannot denote the same wall across the entire top, bottom or flank.
        self.inside&=np.ptp(v[m.face],axis=1)<1e-9
        self.top_faces=m.face[(~self.inside)&np.all(w[m.face]>.99999,axis=1)]
        self.upper,index=np.unique(self.top_faces.ravel(),return_inverse=True)
        self.upper_faces=index.reshape(-1,3)
        self.local=(v-self.cut.edges[m.block])/np.diff(self.cut.edges)[m.block]
        # Trilinear material coordinates with irregular spacing along myotomes.
        # An opened interface reduces exchange with the neighbouring flake without
        # introducing steps on either side of the fracture.
        X=np.clip(u*a-.5,0,a-1)
        Y=np.interp(v,(self.cut.edges[1:]+self.cut.edges[:-1])*.5,np.arange(b))
        Z=np.clip(w*h-.5,0,h-1)
        x,y,z=X.astype(int),Y.astype(int),Z.astype(int)
        dx,dy,dz=X-x,Y-y,Z-z
        indices=[]
        weights=[]
        own=[]
        gaps=[]
        for i in (0,1):
            for k in (0,1):
                ii=np.minimum(a-1,x+i)
                kk=np.minimum(h-1,z+k)
                side=(dx if i else 1-dx)*(dz if k else 1-dz)
                gaps.append((ii*(b+1)+m.block)*h+kk)
                own.append((ii*b+m.block)*h+kk)
                for j in (0,1):
                    jj=np.minimum(b-1,y+j)
                    indices.append((ii*b+jj)*h+kk)
                    weights.append(side*(dy if j else 1-dy))
        self.lookup=np.ascontiguousarray(np.stack(indices+gaps+own,axis=1),np.int32)
        self.coefficients=np.ascontiguousarray(np.stack(weights+[self.local,w**16],axis=1),np.float64)

        # Local fibre relief, capillary outlets and lipid conduits are
        # defined on the original cut coordinates. Both sides of every
        # unopened interface therefore have the same displacement.
        grain=self.cut.strand(u,v,w)
        ridge=np.sin(grain)+.41*np.cos(1.38*grain+8*u+3*w)
        mottled=.5+.5*np.sin(25*u+64*v+12*w+self.cut.phase+.8*np.cos(grain*.19))
        corner=np.maximum(abs(2*u-1)**4,abs(2*v-1)**11)
        conduit=self.cut.end_fascia(u,v,w)
        cleft=np.exp(-(np.minimum(self.local,1-self.local)/.086)**2)
        site=np.clip((.23+.77*mottled**2)*(.27*corner+.58*conduit+.79*cleft),0.,1.)
        # Anisotropic shortening deepens the seam groove and puckers the
        # neighbouring muscle. Nothing is displaced at the basal support.
        dz=(.000062*ridge*w**5+.000232*site*w**2-.000176*cleft*w**3)
        self.cook_map=np.column_stack([site,conduit,ridge,dz])
        self.upper_lookup=self.lookup[self.upper,:8]
        self.upper_weights=self.coefficients[self.upper,:8]
    def impact_surface(self):
        # Evaluate the same current 3-D upper tissue map as surface(). Dry
        # particles need only the position channels on incident triangles.
        if self.gap.max()>0:
            m=self.surface()[0]
            indices=m.face[np.all(m.uvw[m.face,2]>.99999,axis=1)]
            return indices,m.xyz[indices]
        fields=np.column_stack((self.set.ravel(),np.broadcast_to(self.film()[:,:,None],self.shape).ravel()))
        p=self.base.xyz[self.upper]
        values=np.zeros((len(p),2))
        for j in range(0,8,2):
            a,b=self.upper_lookup[:,j:j+2].T
            values+=fields[a]*self.upper_weights[:,j:j+1]+fields[b]*self.upper_weights[:,j+1:j+2]
        p*=1.-values[:,0:1]*np.array([.031,.022,.032])
        p[:,2]+=values[:,1]+values[:,0]*self.cook_map[self.upper,3]
        return self.top_faces,p[self.upper_faces]
    def film(self):
        return self.coat['olive_oil']/(910*self.area)+self.coat['juice']/(1000*self.area)

    def cell_data(self):
        film=np.broadcast_to(self.film()[:,:,None],self.shape)
        return np.ascontiguousarray(np.stack([self.set,self.dry,self.brown,self.temperature,film],-1),np.float64)
    def mapped(self):
        # Surface interpolation is a readout, without changing solver cells or mass.
        fields=self.cell_data().reshape(-1,5)
        gap=np.pad(self.gap,((0,0),(1,1),(0,0))).ravel()
        weights=self.coefficients
        values=np.zeros((len(weights),5))
        shift=np.zeros(len(weights))
        local=self.local
        for k in range(4):
            left=self.lookup[:,8+k]
            a=gap[left]
            b=gap[left+9]
            u=weights[:,2*k]
            v=weights[:,2*k+1]
            lo=self.lookup[:,2*k]
            hi=self.lookup[:,2*k+1]
            own=self.lookup[:,12+k]
            ca=u*(lo!=own)*a/(a+.00025)
            cb=v*(hi!=own)*b/(b+.00025)
            values+=fields[lo]*(u-ca)[:,None]+fields[hi]*(v-cb)[:,None]+fields[own]*(ca+cb)[:,None]
            shift+=.5*(u+v)*(a*(1-local)**2-b*local**2)
        return values,shift

    def step(self,dt,air_C,ceramic_C=None,air_h=25.):
        if not 0<dt<=.5 or not -5<=air_C<=300:raise ValueError('thermal boundary')
        t=self.temperature
        q=np.zeros_like(t)
        free=self.free
        if self.gap.max()>0:
            free=free.copy()
            extra=self.links[1][3]*np.clip(self.gap/.003,0,1)
            free[:,:-1]+=extra
            free[:,1:]+=extra
        for axis,(l,r,g,area) in enumerate(self.links):
            flux=(t[r]-t[l])*g
            if axis==1:flux/=1+self.gap/.00045
            q[l]+=flux
            q[r]-=flux
        oil=self.coat['olive_oil']
        cap=self.capacity.copy()
        cap[:,:,-1]+=oil*1980+self.coat['juice']*4180+self.coat['salt']*855+self.coat['black_pepper']*1520
        # Convective and radiative flux. Lower surface sees the ceramic only while supported.
        air_flux=free*(air_h*(air_C-t)+.92*5.6703744e-8*((air_C+273.15)**4-(t+273.15)**4))
        support=self.base_area*(12*(air_C-t[:,:,0]) if ceramic_C is None else 68*(ceramic_C-t[:,:,0]))
        q+=air_flux
        q[:,:,0]+=support
        self.heat_J+=float(dt*(air_flux.sum()+support.sum()))
        # Local finite water reservoirs. Only unoccluded cells evaporate.
        remaining=np.maximum(0,self.water0-self.evaporated-self.drip)
        shield=np.ones_like(t)
        shield[:,:,-1]=1-.49*np.minimum(oil/(self.area*.18),1)
        evap=np.minimum(.97*remaining,dt*free*shield*np.maximum(0.,(t-37)/60)**2.2*.00105)
        # Saturation consumes available enthalpy in wet cells. Steam escape is
        # represented as a local sink. The bound fraction remains in protein.
        free_water=np.maximum(0.,remaining-evap-.095*self.water0)
        excess_J=np.maximum(0.,(t-99.8)*cap+q*dt-evap*2260000)
        boiled=np.minimum(free_water,excess_J/2260000)
        # Attribute only the part of basal boiling that is energetically
        # supplied by actual ceramic contact. Air drying produces no source.
        self.contact_vapor=None
        if ceramic_C is not None and ceramic_C>99.8:
            supported=np.maximum(0.,support)*(dt/2260000.)
            self.contact_vapor=np.minimum(boiled[:,:,0],supported)
        evap+=boiled
        self.evaporated+=evap
        latent=evap*2260000
        self.loss_J+=float(latent.sum())
        energy=q*dt-latent
        self.sensible_J+=float(energy.sum())
        t+=energy/cap
        k=.011*np.clip((t-41)/16,0,4)**2.5
        ds=(1-self.set)*(-np.expm1(-k*dt))
        self.set+=ds
        self.drip+=np.minimum(remaining-evap,ds*.054*self.water0)
        self.rendered+=(self.fat0*.38-self.rendered)*(-np.expm1(-dt*np.maximum(t-36,0)*.000045))
        self.dry=(self.evaporated+self.drip)/self.water0
        # The moist face uses available heat for evaporation. As accessible
        # water runs out, the external half-cell dries and the same flux heats
        # its surface above the average control volume temperature. This
        # diagnostic reaction law adds no heat and cannot brown buried cells.
        head=np.divide(air_flux-latent/dt,free,out=np.zeros_like(t),where=free>0)
        skin=t+np.minimum(np.maximum(0,air_C-t),np.maximum(0,head)*self.boundary_R)
        rate=.00026*np.maximum(skin-98.,0.)*np.clip((self.dry-.31)/.62,0.,1.)
        self.brown+=(1-self.brown)*(-np.expm1(-dt*rate))*(free>0)
        return float(support.sum())

    def opening_profile(self):
        # Keep surface peeling separate from fracture area through the centre.
        # n=9 thickness cells, indexed from the supporting underside.
        area=self.links[1][3]
        opened=self.gap>2.e-6
        state=.5*(self.set[:,:-1]+self.set[:,1:])
        temp=.5*(self.temperature[:,:-1]+self.temperature[:,1:])
        def values(a):
            return [float(a[:,:,k][opened[:,:,k]].min()) if opened[:,:,k].any() else None for k in range(9)]
        return dict(peak_mm=(1000*self.gap.max((0,1))).tolist(),
                    open_sheet_mm2=(1.e6*(area*opened).sum((0,1))).tolist(),
                    slit_mm3=float(1.e9*(area*self.gap).sum()),
                    minimum_open_C=values(temp),minimum_open_set=values(state),
                    delivered_work_J=float(self.work.sum()))
    def summary(self):
        # Probe both thickest cross section and the coldest interior. No food-safety verdict.
        i,j=np.unravel_index(self.top[:,:,2].argmax(),self.top.shape[:2])
        interior=self.temperature[1:-1,1:-1,3:6]
        return dict(id=self.key,thickest_mm=float(self.top[i,j,2]*1000),probe_uvw_index=[int(i),int(j),4],
                    core_C=float(self.temperature[i,j,4]),min_interior_C=float(interior.min()),
                    top_C=[float(self.temperature[:,:,-1].min()),float(self.temperature[:,:,-1].max())],
                    top_set=float(self.set[:,:,-1].mean()),min_core_set=float(self.set[1:-1,1:-1,3:6].min()),
                    cooked_fraction=float((self.m*self.set).sum()/self.mass0),max_brown=float(self.brown.max()),
                    evaporated_g=float(1000*self.evaporated.sum()),drip_g=float(1000*self.drip.sum()),
                    rendered_g=float(self.rendered.sum()*1000),retained_fish_g=float(1000*(self.mass0-self.evaporated.sum()-self.drip.sum()-self.rendered.sum())),
                    retained_dose_g={k:float(1000*a.sum()) for k,a in self.coat.items()},runoff_g=self.runoff*1000,
                    largest_gap_mm=float(1000*self.gap.max()),heat_J=self.heat_J,latent_J=self.loss_J,sensible_J=self.sensible_J,
                    residual_J=self.heat_J-self.loss_J-self.sensible_J)

    def surface(self):
        m=self.base
        values,shift=self.mapped()
        phase,dry,brown,C,thickness=values.T
        # Scatter increasing short wavelengths as the proteins set. Opened
        # laminae retain a pale damp cut with glints rather than a browned crust.
        opened=np.minimum(1.,np.abs(shift)/.00076)
        sites,lipid,ridge,pucker=self.cook_map.T
        # Heat suppresses the deep pigmented transmission path. Fibre
        # scattering and protein at the mouths of the connective tracts
        # dominate as tissue sets, densifies and loses free water.
        scatter=phase*(.718+.109*dry+.046*lipid)
        lit=(1+.068*ridge-.065*dry)[:,None]*np.array([.932,.435,.269])
        color=m.rgb+scatter[:,None]*(lit-m.rgb)
        color+=opened[:,None]*phase[:,None]*(np.array([.998,.747,.515])-color)*.41
        # Thermally induced protein haze is strongest near the edges where water has left.
        haze=np.clip(phase*(.042+.272*dry+(.53+.26*dry)*sites),0,.78)[:,None]
        color+=haze*(np.array([.987,.882,.760])-color)
        color*=1-(brown*(1-.72*opened))[:,None]*np.array([.54,.78,.905])
        wet=(1-np.exp(-thickness/.000091))*(m.uvw[:,2]**16)
        p=m.xyz.copy()
        # Symmetric displacement for co-located unopened faces avoids spontaneous fissures.
        shrink=phase
        p[:,0]*=1-.031*shrink
        p[:,1]*=1-.022*shrink
        p[:,1]+=shift
        p[:,2]*=1-.032*shrink
        p[:,2]+=phase*pucker
        p[:,2]+=np.abs(shift)*(.64+1.87*m.xyz[:,0]+4.3*m.xyz[:,2])+thickness*m.uvw[:,2]**16
        vis=~self.inside|(np.max(abs(shift[m.face]),axis=1)>2e-6)
        # A finite layer smooths the air interface without forcing all
        # wetted muscle bundles to the same minimum roughness.
        rough=np.clip((m.rough+phase*(.190-.084*lipid+.019*ridge)+.221*dry)*(1.-.772*wet)+.017*wet-.130*opened,.049,.84)
        skin=Mesh(p,m.face[vis],np.minimum(1.,color*(1-.048*wet[:,None])),rough,m.uvw,m.region,m.block)
        exposed_fibres(self,skin,shift)
        return skin,C

    def grains_mesh(self,tissue,C=None):
        return deposited(self,tissue,C)

    def add(self,key,kg,weights,temp=21.):
        if kg<=0:return
        if weights.sum()<=0:raise ValueError('no deposition area')
        incoming=weights*(kg/weights.sum())
        t=self.temperature[:,:,-1]
        cap=self.capacity[:,:,-1].copy()
        cp=dict(olive_oil=1980,salt=855,black_pepper=1520,juice=4180)
        for k in cp:cap+=cp[k]*self.coat[k]
        t+=(temp-t)*incoming*cp[key]/(cap+incoming*cp[key])
        self.coat[key]+=incoming

    def pry(self,tip,delta_m,normal_N,shear_N,dt=.05):
        """Single tine witness in local metres. Only work near an engaged seam can open tissue."""
        tip=np.asarray(tip)
        if not 0<=normal_N<=4 or abs(shear_N)>1.2 or abs(delta_m)>.008:raise ValueError('fork load limit')
        # Through-thickness seam centre samples advect with thermal shrinkage.
        # Several tines can hit between thermal updates. The constitutive
        # coefficients depend only on the local coagulation field. Slip,
        # work, remaining ligaments and the opening are resolved per hit.
        cached=getattr(self,'pry_state',None)
        if cached is None or not np.array_equal(cached[0],self.set):
            fraction=.5*(self.set[:,:-1]+self.set[:,1:])
            seams=self.seam_xyz*(1-fraction[...,None]*[.031,.022,.032])
            area=self.links[1][3]
            unbound=1.-fraction
            ligament=np.sum(area*unbound,axis=2,keepdims=True)/area.sum(2,keepdims=True)
            reach=.005+.0034*(1.-ligament)
            resistance=(6.8+173.*unbound**1.6+198.*ligament**1.35)*area
            stiffness=51.+350.*ligament+140.*unbound
            limit=.59*np.minimum(self.dy[:,:-1],self.dy[:,1:])
            self.pry_state=(self.set.copy(),seams,reach,resistance,stiffness,limit)
        _,seams,reach,resistance,stiffness,limit=self.pry_state
        r=seams-tip
        d=np.linalg.norm(r,axis=3)
        index=np.unravel_index(d.argmin(),d.shape)
        i,j,k=index
        deep=self.top[i,j,2]*(1-.032*self.set[i,j,-1])-tip[2]
        if d[index]>.0068 or deep<=0 or tip[2]<=0 or normal_N<=0:return None
        if delta_m<=0 or shear_N<=0:return None
        # A weak, set sheet peels over a longer transfer distance. A still
        # elastic layer bridging the same myotome tethers the outer cells.
        # Both are local constitutive estimates, independent of the oven plan.
        # Only the struck interface has nonzero slip weights. On every
        # other interface min(extension, old_gap + 0) cannot grow a gap.
        # Keep the full reduction order for normalization of the work.
        local=r[:,j]
        zone=np.zeros_like(self.work)
        weight=zone[:,j]
        weight[:]=np.exp(-.5*((local[:,:,0]/.0057)**2+(local[:,:,1]/.0057)**2+
                              (local[:,:,2]/reach[:,j])**2))
        weight[:,:2]=0
        energy=max(0.,shear_N*delta_m)*min(1.,normal_N/.65)
        # J/m2 of new sheet, and N/m effective compliance of the lifted,
        # still attached flap. Include the cost of bending the lips.
        self.work[:,j]+=energy*weight/max(zone.sum(),1.)
        previous=self.gap[:,j].copy()
        extension=np.sqrt(np.maximum(0,2*(self.work[:,j]-resistance[:,j])/stiffness[:,j]))
        # A crack starts at the loaded mouth. A deeper cell cannot open
        # through a still-intact sheet even if it sits under the point load.
        advancing=np.logical_and.accumulate((extension>0)[:,::-1],axis=1)[:,::-1]
        step=np.minimum(extension,np.minimum(limit[:,j],previous+delta_m*weight))
        self.gap[:,j]=np.maximum(previous,np.where(advancing,step,0.))
        released=float(resistance[:,j][(previous==0)&(self.gap[:,j]>0)].sum())
        return Contact(('fork',self.key),tuple(tip),normal_N,shear_N,abs(delta_m),normal_N*dt,energy,released)

class Kitchen:
    """Finite lot reservoirs for use by a host contact solver. All masses in kg."""
    brush_capacity=.0034125
    def __init__(self):
        self.fish=[Fillet(i) for i in range(4)]
        self.available=dict(olive_oil=.01365,salt=.001,black_pepper=.0003)
        self.brush=0.
        self.residue={k:0. for k in (*self.available,'juice')}
        self.lemon_water=np.array([.0156,.0142,.0168,.0152])*.48
        self.rng=np.random.default_rng(304888)
        self.oven_C=self.tray_C=21.
        self.oven_Wh=0.

    def thermal(self,dt,watts,door_fraction,rack_contact_N,support_N):
        if not 0<=watts<=3200 or not 0<=door_fraction<=1:raise ValueError('oven envelope')
        if len(support_N)!=4:raise ValueError('support measurements')
        # Chamber effective capacitance includes internal fittings. Heat only rolls into actual supports.
        room=21.
        air=self.oven_C if rack_contact_N>0 else room
        oven_to_dish=(air-self.tray_C)*(5.9 if rack_contact_N>0 else 1.4)
        tray_net=oven_to_dish
        chamber=watts-(10+88*door_fraction)*(self.oven_C-room)
        if rack_contact_N>0:chamber-=oven_to_dish
        for f,N in zip(self.fish,support_N):
            h0=f.heat_J
            q=f.step(dt,air if N>0 else room,self.tray_C if N>0 else None,17.5 if N>0 and rack_contact_N>0 else 7.)
            if N>0:tray_net-=q
            if N>0 and rack_contact_N>0:chamber-=(f.heat_J-h0)/dt-q
        self.oven_C+=dt*chamber/5100.
        self.oven_Wh+=watts*dt/3600.
        self.tray_C+=dt*tray_net/(.86*895)

    def dip(self,bristle_tip_local,dt=.05):
        x,y,z=bristle_tip_local
        from .objects import fill_height
        level=.004+fill_height(self.available['olive_oil'])
        if np.hypot(x,y)>.024 or not .00365<=z<level:return None
        # Resolve wetting at the first actual fibre tip. Small elastic tip compression
        # cannot expose more depth than the local oil film above the bowl floor.
        depth=max(0.,level-max(.004,z))
        rate=12*np.sqrt(depth/.004)
        take=min(self.available['olive_oil'],(self.brush_capacity-self.brush)*(-np.expm1(-dt*rate)))
        self.available['olive_oil']-=take
        self.brush+=take
        return Contact(('brush','olive_oil'),tuple(bristle_tip_local),.03,0,0,.03*dt,0.,moved_kg=take)

    def stroke(self,i,bristle_tip_local,slip_m,normal_N,dt=.05):
        if not 0<=normal_N<=2. or abs(slip_m)>.022:raise ValueError('brush load limit')
        f=self.fish[i]
        x,y,z=bristle_tip_local
        dx,dy,dz=(f.top-[x,y,z]).transpose(2,0,1)
        w=np.exp(-.5*((dx/.010)**2+(dy/.007)**2))*((dz>0)&(dz<.011)&(abs(dx)<.018)&(abs(dy)<.013))
        if w.sum()==0 or not normal_N:return None
        drag=.37*normal_N
        take=min(self.brush,abs(slip_m)*drag*.078)
        self.brush-=take
        f.add('olive_oil',take,w)
        spill=np.maximum(0,f.coat['olive_oil']-.00085*910*f.area)
        f.runoff+=float(spill.sum())
        f.edge_flow[0]+=spill[:2].sum(0)+.5*spill[2]
        f.edge_flow[1]+=spill[3:].sum(0)+.5*spill[2]
        f.coat['olive_oil']-=spill
        f.strokes.append((x,y,take))
        return Contact(('brush',f.key),tuple(bristle_tip_local),normal_N,drag,abs(slip_m),normal_N*dt,abs(slip_m)*drag,moved_kg=take)

    def sprinkle(self,i,lot,origin,requested_kg,*,from_pinch=False):
        # Uncaught grains enter tray residue.
        if lot not in ('salt','black_pepper') or not 0<requested_kg<=.0004:raise ValueError('dry dose')
        take=requested_kg if from_pinch else min(requested_kg,self.available[lot])
        if take<=0:return []
        if not .032<origin[2]<=.22:raise ValueError('release point outside model')
        f=self.fish[i]
        if not from_pinch:self.available[lot]-=take
        n=int(np.ceil(take/(1.7e-6 if lot=='salt' else .36e-6)))
        masses=self.rng.uniform(.34,1.46,n)
        masses*=take/masses.sum()
        arrived=[]
        speeds=self.rng.normal(0,[.084,.207],size=(n,2))
        surface=f.surface()[0]
        hits=intersect(surface,origin,speeds)
        for m,landed,idx,bary,z,xy in zip(masses,*hits):
            v=np.sqrt(2*9.81*(origin[2]-z))
            if landed:
                nearest=idx[bary.argmax()]
                rc=(f.idx[0][nearest],f.idx[1][nearest])
                w=np.zeros_like(f.area)
                w[rc]=1
                f.add(lot,m,w)
                f.grains.append((lot,m,idx,bary))
            else:self.residue[lot]+=m
            arrived.append(Contact((lot,f.key if landed else 'dish'),(*xy,z),m*v/.0005,0.,0.,m*v,m*v*v*.5,moved_kg=m))
        return arrived

    def compress(self,i,wedge_idx,force_N,closure_m,origin,dt=.05):
        if not 0<=force_N<=18 or not 0<=closure_m<=.007 or not .035<origin[2]<.22:raise ValueError('squeeze envelope')
        work=max(0,force_N-3)*closure_m
        dose=min(self.lemon_water[wedge_idx],work*.051)
        self.lemon_water[wedge_idx]-=dose
        f=self.fish[i]
        dist=np.linalg.norm(f.top[:,:,:2]-origin[:2],axis=2)
        w=np.exp(-.5*(dist/.007)**2)*(dist<.015)
        if w.sum():f.add('juice',dose,w)
        else:self.residue['juice']+=dose
        return Contact((f'lemon_{wedge_idx+1:02d}',f.key if w.sum() else 'dish'),tuple(origin),force_N,0.,closure_m,force_N*dt,work,moved_kg=dose)
