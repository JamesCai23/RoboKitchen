"""Shelf-local finite-volume rinse, soluble milk, textile uptake and sensible heat."""
import math
import numpy as np

CW = 4.18
CM = 1.03 * 3.83


class WetSurface:
    def __init__(self):
        self.x = np.linspace(-.274, .274, 47)
        self.y = np.linspace(-.241, .241, 43)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.dx, self.dy = self.x[1]-self.x[0], self.y[1]-self.y[0]
        self.area = np.full(self.X.shape, self.dx*self.dy)
        self.area[:, [0,-1]] *= .5
        self.area[[0,-1], :] *= .5
        self.water, self.bound, self.solute, self.energy = np.zeros((4,*self.X.shape))
        self.ux, self.uy = np.zeros((2,*self.X.shape))
        self.drag_x,self.drag_y=np.zeros((2,*self.X.shape))
        self.speed = 0.
        self.jet_site = np.array([-.17,-.14])
        self.press_N = 0.
        self.press_xy = np.zeros(2)
        self.press_Pa = 0.
        self.compression = 0.
        self.contact_area = 0.
        self.last_wipe = np.zeros(2)
        self.soak(7.4, [-.177,-.174], 5.4, initial=True)
        self.wipe_sites=np.array([(x,y) for y in (-.116,-.041,.041,.116) for x in (-.182,-.070,.070,.182)])
        self.patches=np.array([np.exp(-.5*(((self.X-x)/.067)**2+((self.Y-y)/.083)**2))*
            ((abs(self.X-x)<.098)&(abs(self.Y-y)<.132)) for x,y in self.wipe_sites])

    def soak(self, ml, xy, temp, initial=False):
        # A pinned spill with a main lobe and a downslope tongue. New
        # impacts enter at their actual point on the moving pane.
        u,v=self.X-xy[0],self.Y-xy[1]
        if initial:
            head=np.maximum(0.,1-(u/.062)**2-(v/.034)**2)
            tongue=np.maximum(0.,1-((u+.025)/.031)**2-((v+.023)/.035)**2)
            k=np.maximum(head,tongue)
            k=np.maximum(0.,k+.13*np.sin(self.X*107+self.Y*81)*np.minimum(1,k*5))
        else:
            k=np.exp(-.5*((u/.012)**2+(v/.012)**2))
        amount=k*self.area
        amount*=ml/amount.sum()
        self.bound+=amount
        self.energy+=CM*temp*amount

    def temperature(self,glass):
        cap=CW*self.water+CM*(self.bound+self.solute)
        return np.divide(self.energy,cap,out=np.full_like(cap,glass),where=cap>1e-14)

    def inlet(self,ml,xy,temp):
        self.jet_site=np.asarray(xy).copy()
        k=np.exp(-.5*(((self.X-xy[0])/.013)**2+((self.Y-xy[1])/.013)**2))*self.area
        added=k*(ml/k.sum());self.water+=added;self.energy+=CW*temp*added

    def exchange(self,glass,glass_capacity,dt):
        milk=self.bound+self.solute
        vol=self.water+milk;cap=CW*self.water+CM*milk
        # Subcell contact line tapers to zero area below a 25 micrometre film.
        area=np.minimum(self.area,vol*1e-6/.000025)
        depth=np.divide(vol*1e-6,area,out=np.zeros_like(vol),where=area>0)
        G=area/(.0045/1.05+.5*depth/.60)
        active=cap>1e-12
        heat=np.zeros_like(vol)
        heat[active]=(self.energy[active]-glass*cap[active])*(-np.expm1(-G[active]*dt/cap[active]))
        # The glass and all contacting liquid cells exchange identical joules.
        self.energy-=heat
        water_share=np.divide(CW*self.water+CM*self.solute,cap,out=np.zeros_like(cap),where=active)
        wet=float(np.sum(heat*water_share));total=float(heat.sum())
        return total/glass_capacity,wet,total-wet

    def flow(self,arriving,gravity,dt):
        self.speed+=(min(1.,arriving/(.080e3*dt))*.50-self.speed)*(-math.expm1(-dt/.15))
        if self.water.sum()<1e-9:return []
        u=self.X-self.jet_site[0];v=self.Y-self.jet_site[1]
        dist=np.sqrt(u*u+v*v+.00005)
        speed=self.speed/(1+(dist/.112)**2)
        depth=(self.water+self.bound+self.solute)*1e-6/self.area
        sy,sx=np.gradient(depth,self.dy,self.dx)
        mobility=np.clip(self.water*1e-6/(self.area*.00012),0,1)
        relaxation=-math.expm1(-dt/.08)
        self.ux+=(mobility*(speed*u/dist+.065*(gravity[0]-9.81*sx)+self.drag_x)-self.ux)*relaxation
        self.uy+=(mobility*(speed*v/dist+.065*(gravity[1]-9.81*sy)+self.drag_y)-self.uy)*relaxation
        # Dissolution is local to wet milk. Solute and sensible enthalpy
        # subsequently travel with the same upwind volume fluxes.
        wet=self.water/(self.water+self.bound+.002)
        mixed=self.bound*(-np.expm1(-18*dt*wet))
        self.bound-=mixed;self.solute+=mixed
        fx=self.ux*dt/self.dx;fy=self.uy*dt/self.dy
        # At a free lip the adjacent cell spans half a width. The liquid
        # head discharges into air beyond the contact-line retention depth.
        for fraction,thickness,direction,spacing in ((fx[:,0],depth[:,0],-1,self.dx),(fx[:,-1],depth[:,-1],1,self.dx),
                                                    (fy[0,:],depth[0,:],-1,self.dy),(fy[-1,:],depth[-1,:],1,self.dy)):
            discharge=.62*np.sqrt(2*9.81*np.maximum(0.,thickness-.000040))*dt/(.5*spacing)
            fraction[:]=direction*np.maximum(direction*fraction,discharge)
        scale=np.maximum(1.,(abs(fx)+abs(fy))/.89)
        fx/=scale;fy/=scale
        moving_cap=CW*self.water+CM*self.solute
        energy=self.energy*np.divide(moving_cap,moving_cap+CM*self.bound,out=np.zeros_like(moving_cap),where=moving_cap>0)
        mass=np.stack((self.water,self.solute,energy));change=np.zeros_like(mass)
        emitted=[]
        for axis,sign,frac in [(2,1,np.maximum(fx,0)),(2,-1,np.maximum(-fx,0)),(1,1,np.maximum(fy,0)),(1,-1,np.maximum(-fy,0))]:
            flux=mass*frac
            change-=flux
            if axis==2:
                if sign>0:change[:,:,1:]+=flux[:,:,:-1]
                else:change[:,:,:-1]+=flux[:,:,1:]
                edge=flux[:,:,-1 if sign>0 else 0];coord=self.y
            else:
                if sign>0:change[:,1:,:]+=flux[:,:-1,:]
                else:change[:,:-1,:]+=flux[:,1:,:]
                edge=flux[:,-1 if sign>0 else 0,:];coord=self.x
            w,m,e=edge.sum(axis=1);amount=w+m
            if amount>0:
                along=float((coord@(edge[0]+edge[1]))/amount)
                site=[sign*.274,along,.0045] if axis==2 else [along,sign*.241,.0045]
                direction=[sign*.11,0.,-.035] if axis==2 else [0.,sign*.11,-.035]
                emitted.append((site,direction,w,m,e/(w*CW+m*CM),axis*sign))
        self.water+=change[0];self.solute+=change[1];self.energy+=change[2]
        return emitted

    def textile(self,L,contacts,dt,free):
        total=sum(f for p,f in contacts)
        self.press_N=total
        self.press_Pa=0.;self.contact_area=0.
        self.drag_x.fill(0);self.drag_y.fill(0)
        target=0.
        uptake=np.zeros(3)
        if total>.005:
            cop=sum(np.asarray(p)*f for p,f in contacts)/total
            self.press_xy=(L.R['Cloth'].T@(cop-L.p['Cloth']))[:2]
            center=L.R['Shelf'].T@(L.p['Cloth']-L.p['Shelf'])
            rel=L.R['Shelf'].T@L.R['Cloth']
            x=(self.X-center[0])*rel[0,0]+(self.Y-center[1])*rel[1,0]
            y=(self.X-center[0])*rel[0,1]+(self.Y-center[1])*rel[1,1]
            inside=(np.abs(x)<.100)&(np.abs(y)<.134)
            shape=np.exp(-.5*(((x-self.press_xy[0])/.052)**2+((y-self.press_xy[1])/.071)**2))*inside
            effective=float((shape*self.area).sum())
            if effective>1e-8:
                self.contact_area=effective;self.press_Pa=total/effective
                pressure=self.press_Pa*shape
                relative=L.R['Shelf'].T@(L.v['Cloth']-L.v['Shelf'])
                shear=.55*pressure/(60+pressure)
                self.drag_x[:]=relative[0]*shear;self.drag_y[:]=relative[1]*shear
                target=.62*(-math.expm1(-self.press_Pa/210))
                take=-np.expm1(-dt*free*11*pressure/(30+pressure))
                self.last_wipe=np.array(center[:2])
                uptake=np.array([np.sum(self.water*take),np.sum((self.bound+self.solute)*take),np.sum(self.energy*take)])
                self.water*=1-take;self.bound*=1-take;self.solute*=1-take;self.energy*=1-take
        self.compression+=(target-self.compression)*(-math.expm1(-dt/(.04 if target else .095)))
        return uptake

    def wipe_target(self,previous,loaded):
        mass=self.water+self.solute+self.bound
        coverage=np.sum(self.patches*mass,axis=(1,2))
        best=int(coverage.argmax())
        if previous is None or (loaded and coverage[best]>3.5*coverage[previous]):return best
        return previous

    def corners(self):
        mass=self.water+self.solute+self.bound
        return [float(mass[ys,xs].sum()) for ys in (slice(0,5),slice(-5,None)) for xs in (slice(0,5),slice(-5,None))]


class FilmMesh:
    """Clip the native liquid free surface at its wetting front."""
    def __init__(self,surface,meshes):
        from pxr import Sdf,UsdGeom
        self.meshes={key:meshes[key] for key in ('MilkFilm','WaterFilm')}
        self.opacity={name:UsdGeom.PrimvarsAPI(g).CreatePrimvar('displayOpacity',Sdf.ValueTypeNames.FloatArray,'vertex')
                      for name,g in self.meshes.items()}
        self.xy=np.column_stack((surface.X.ravel(),surface.Y.ravel()))
        ny,nx=surface.X.shape
        ids=np.arange(ny*nx,dtype=np.int32).reshape(ny,nx)
        a,b,c,d=(ids[:-1,:-1].ravel(),ids[:-1,1:].ravel(),ids[1:,1:].ravel(),ids[1:,:-1].ravel())
        self.tris=np.concatenate((np.stack((a,b,c),axis=1),np.stack((a,c,d),axis=1)))
        pairs=self.tris[:,[(0,1),(1,2),(2,0)]]
        self.edges,mapping=np.unique(np.sort(pairs.reshape(-1,2),axis=1),axis=0,return_inverse=True)
        self.edge_ids=mapping.reshape(-1,3)
        self.indices={}
        self.last_mass=None
        for mesh in self.meshes.values():mesh.SetNormalsInterpolation('vertex')

    def publish(self,s):
        from pxr import Vt
        milk=s.bound+s.solute
        mass=np.stack((milk,s.water))
        if self.last_mass is not None and np.array_equal(mass,self.last_mass):return
        self.last_mass=mass
        thickness=(milk+s.water)*1e-6/s.area
        gradient_y,gradient_x=np.gradient(thickness,s.dy,s.dx)
        normal=np.stack((-gradient_x,-gradient_y,np.ones_like(thickness)),axis=-1)
        normal/=np.linalg.norm(normal,axis=2)[:,:,None]
        h=thickness.ravel();zmin=.0000015
        optical_milk=(milk*1e-6/s.area).ravel()
        opacity=.048+.947*(-np.expm1(-optical_milk*7600.))
        attributes=np.column_stack((self.xy,h+.004506,opacity,normal.reshape(-1,3)))
        tri=self.tris;wet=h[tri]>zmin
        state=wet[:,0].astype('u1')+2*wet[:,1]+4*wet[:,2]
        aqueous=s.water.ravel()[tri].sum(axis=1)>.018*(s.bound+s.solute).ravel()[tri].sum(axis=1)
        left,right=self.edges.T
        split=(h[left]>zmin)!=(h[right]>zmin)
        a,b=left[split],right[split]
        alpha=((zmin-h[a])/(h[b]-h[a]))[:,None]
        shoreline=attributes[a]+(attributes[b]-attributes[a])*alpha
        verts=np.vstack((attributes,shoreline)).astype('f')
        edge_vertices=np.cumsum(split,dtype=np.int32)+len(attributes)-1
        xyz=np.ascontiguousarray(verts[:,:3])
        normals=np.ascontiguousarray(verts[:,4:])
        optical=np.ascontiguousarray(verts[:,3])
        for name,g in self.meshes.items():
            which=aqueous if name=='WaterFilm' else ~aqueous
            faces=[tri[(state==7)&which]]
            for i in range(3):
                for two in (False,True):
                    active=(state==((7^(1<<i)) if two else (1<<i)))&which
                    if not np.any(active):continue
                    t=tri[active];edges=self.edge_ids[active]
                    ab=edge_vertices[edges[:,i]];ac=edge_vertices[edges[:,(i+2)%3]]
                    if two:
                        faces.extend((np.column_stack((ab,t[:,(i+1)%3],t[:,(i+2)%3])),
                                      np.column_stack((ab,t[:,(i+2)%3],ac))))
                    else:faces.append(np.column_stack((t[:,i],ab,ac)))
            indices=np.concatenate(faces).ravel().astype(np.int32,copy=False)
            old=self.indices.get(name)
            if old is None or not np.array_equal(old,indices):
                if old is None or len(old)!=len(indices):
                    g.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(indices)//3,3,np.int32)))
                g.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
                self.indices[name]=indices
            if not len(indices):
                if old is None or len(old):
                    g.GetPointsAttr().Set(Vt.Vec3fArray())
                    g.GetNormalsAttr().Set(Vt.Vec3fArray())
                    self.opacity[name].Set(Vt.FloatArray())
                continue
            g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
            g.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
            self.opacity[name].Set(Vt.FloatArray.FromNumpy(optical))
            g.GetExtentAttr().Set([xyz.min(0).tolist(),xyz.max(0).tolist()])
