"""Ballistic milk parcels, a surface mixing pool, runoff and cloth sorption."""
import math
import numpy as np
from pxr import UsdGeom,Vt
from .spec import *

from .wet_surface import WetSurface, FilmMesh, CW, CM

class Fluids:
    def __init__(self,stage):
        self.stage=stage
        self.stock=789.98;self.milk=7.4;self.water=0.;self.pan=0.;self.escaped=0.;self.eggs=0.
        self.dissolved=0.;self.drain_packets=[];self.edge_flow=0.
        self.stream=[];self.transfers=[];self.jet_surface=.729
        self.waste_milk=0.;self.waste_water=0.;self.escaped_water=0.;self.abs_milk=0.;self.abs_water=0.
        self.soil={};self.rinse=0.;self.feed=0.;self.neck=.02;self.rate=0.;self.hits=0.;self.q=0.;self.drips=[]
        self.pan_center=np.zeros(2)
        self.T={k:(5.3 if k in EGGS or k in ('Shelf','Holder','Intact','Leaker','Chiller') else 20.7) for k in NAMES}
        self.static_mass=dict(Temporary=.31,RailLeft=.24,RailRight=.24,WashRack=.38,Sink=4.6,ColdLiner=2.9)
        self.T.update({k:(5.3 if k.startswith('Rail') or k=='ColdLiner' else 20.7) for k in self.static_mass})
        self.capacity={k:MASS[k]*(3500 if k in EGGS or k in ('Intact','Leaker') else 780) for k in NAMES}
        self.capacity.update({k:mass*520 for k,mass in self.static_mass.items()})
        self.thermal_links=[]
        self.thermal_exchange_J = dict(jet_to_glass=0., film_to_glass=0., milk_to_glass=0.)
        # Absolute heat capacities in J/K and interface conductances in W/K.
        # The shell, white and yolk conserve their exchanged energy.
        for k in EGGS:
            white=k+'/Albumen';yolk=k+'/Yolk'
            self.T[white]=self.T[yolk]=self.T[k]
            self.capacity[k]=.10*MASS[k]*850
            self.capacity[white]=.60*MASS[k]*3650
            self.capacity[yolk]=.30*MASS[k]*3060
            self.thermal_links.extend([(k,white,.63),(white,yolk,.18)])
        for k,volume in [('Leaker',790.),('Intact',820.)]:
            liquid=k+'/Contents';self.T[liquid]=self.T[k]
            self.capacity[k]=(MASS[k]-.00103*volume)*1330
            self.capacity[liquid]=.00103*volume*3830
            self.thermal_links.append((k,liquid,1.15))
        self.T.update(MilkFilm=5.4,WaterFilm=16.,CapturedMilk=17.,Drops=5.3,Jet=16.)
        self.shape_counts={};self.last_points={};self.topologies={}
        angle=np.arange(48)*(2*math.pi/48)
        self.rim=np.column_stack((np.cos(angle),np.sin(angle)))
        self.rim_noise=.5*np.sin(3*angle+.3)+.3*np.sin(5*angle)
        self.geos={n:UsdGeom.Mesh.Get(stage,path) for n,path in FILM_PATHS.items()}
        self.jet_visibility=self.geos['Jet'].CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        self.parcel_visibility={n:self.geos[n].CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                                for n in ('Runoff','CapturedMilk','EggMilk','Drops')}
        self.surface=WetSurface()
        self.film_mesh=FilmMesh(self.surface,self.geos)
        self.cloth_meshes=[UsdGeom.Mesh.Get(stage,PATHS['Cloth']+'/'+part) for part in ('Weave','Hem')]
        self.cloth_rest=[np.array(g.GetPointsAttr().Get(),dtype='f') for g in self.cloth_meshes]
        self.cloth_state=None
        self.prev_shelf_v=np.zeros(3)
        self.T['EggMilk']=5.3;self.T['Runoff']=16.
        self.contents=UsdGeom.Mesh.Get(stage,PATHS['Leaker']+'/Contents')
        self.fill_scale=self.contents.GetPrim().GetAttribute('xformOp:scale')
    def source(self,L):
        return L.p['Leaker']+L.R['Leaker']@np.array([-.011,-.038,-.079])
    def update_head(self,L):
        head=max(0.,(self.stock*1e-6/.071**2-.021)*L.R['Leaker'][2,2]+.038*L.R['Leaker'][2,1])
        self.rate=.63*.79*math.sqrt(2*9.81*head)
    def impact_load(self,L,body,point,velocity,kg,label):
        surface=L.v[body]+np.cross(L.w[body],point-L.p[body])
        self.transfers.append((body,point.copy(),kg*(velocity-surface)/STEP,label))

    def deposit(self,L,prev,pos,ml,velocity):
        path_length=math.dist(prev,pos)
        for i,k in enumerate(EGGS):
            c=L.p[k]
            if math.dist(pos,c)>.032+path_length:continue
            rot=L.R[k];u=rot.T@(prev-c)/RAD[i];v=rot.T@(pos-prev)/RAD[i]
            def shell(t):
                q=u+t*v
                return (q[0]**2+q[1]**2)/(1-.145*q[2])**2+q[2]**2-1
            t=float(np.clip(-u@v/max(v@v,1.e-10),0,1))
            if shell(t)>0:continue
            lo,hi=0.,t
            for _ in range(12):
                mid=(lo+hi)*.5
                if shell(mid)>0:lo=mid
                else:hi=mid
            site=u+hi*v
            site[:2]/=1-.145*site[2]
            site/=max(1.e-10,np.linalg.norm(site))
            total,location=self.soil.get(k,(0.,site))
            self.soil[k]=(total+ml,(total*location+ml*site)/(total+ml))
            self.eggs+=ml
            self.impact_load(L,k,prev+hi*(pos-prev),velocity,ml*.00103,'milk_impact')
            return True
        s=L.p['Shelf'];R=L.R['Shelf']
        a=R.T@(prev-s);b=R.T@(pos-s)
        if a[2]>=.004 and b[2]<=.005 and abs(b[0])<.274 and abs(b[1])<.241:
            self.surface.soak(ml,b[:2],self.T['Drops'])
            self.milk+=ml
            fraction=np.clip((a[2]-.0045)/max(1.e-10,a[2]-b[2]),0,1)
            self.impact_load(L,'Shelf',prev+fraction*(pos-prev),velocity,ml*.00103,'milk_impact')
            return True
        local=L.R['Catch'].T@(pos-L.p['Catch']);before=L.R['Catch'].T@(prev-L.p['Catch'])
        if before[2]>=0 and local[2]<=0 and catch_margin(local[:2])>=0:
            self.pan_center=(self.pan*self.pan_center+ml*local[:2])/(self.pan+ml)
            self.pan+=ml
            fraction=before[2]/max(1.e-10,before[2]-local[2])
            self.impact_load(L,'Catch',prev+fraction*(pos-prev),velocity,ml*.00103,'milk_impact')
            return True
        if pos[2]<.71:
            self.escaped+=ml;return True
        return False
    def step(self,L,pairs,cloth_contacts):
        h=STEP;old_pan=self.pan;self.hits=0.;self.transfers=[];self.update_head(L)
        emit=min(self.stock,self.rate*h);self.stock-=emit;self.neck+=emit
        p=self.source(L)
        if self.neck>=.038:
            launch=L.v['Leaker']+np.cross(L.w['Leaker'],p-L.p['Leaker'])
            self.drips.append([p.copy(),launch,self.neck]);self.neck=0.
        airborne=[]
        for old,v,ml in self.drips:
            new=old+v*h+[0,0,-4.905*h*h];v[2]-=9.81*h
            if self.deposit(L,old,new,ml,v):self.hits+=ml
            else:airborne.append([new,v,ml])
        self.drips=airborne
        s=L.p['Shelf'];r=L.R['Shelf'];sp=s+r[:,2]*.0045
        z=sp[2]-(r[0,2]*(TIP[0]-sp[0])+r[1,2]*(TIP[1]-sp[1]))/max(.1,r[2,2])
        self.impact=np.array([TIP[0],TIP[1],z])
        loc=(r.T@(self.impact-s))[:2]
        # The closing ceramic ports remain overlapped for the first two degrees.
        self.q=91.*np.clip((L.angle('WaterValve')-2.)/70.,0,1)
        on_shelf=abs(loc[0])<.274 and abs(loc[1])<.240 and z<TIP[2] and z>.729
        self.jet_surface=z if on_shelf else .729
        volume=self.q*h
        self.feed+=volume
        if volume>0:self.stream.append((-.5*h,volume))
        arriving=0.;momentum=0.;in_flight=[]
        for age,ml in self.stream:
            age+=h
            height=TIP[2]-1.45*age-4.905*age*age
            if height>self.jet_surface:in_flight.append((age,ml))
            elif on_shelf:
                arriving+=ml;momentum+=ml*(1.45+9.81*age)
            else:self.waste_water+=ml
        self.stream=in_flight
        if on_shelf and arriving>0:
            self.impact_load(L,'Shelf',self.impact,np.array([0.,0.,-momentum/arriving]),arriving*.001,'rinse_impact')
            self.rinse+=arriving
            capacity = arriving*CW
            glass_capacity = self.capacity['Shelf']
            heat = .58*(self.T['Jet']-self.T['Shelf'])/(1/capacity+1/glass_capacity)
            self.T['Shelf'] += heat/glass_capacity
            self.thermal_exchange_J['jet_to_glass'] += heat
            self.surface.inlet(arriving,loc,self.T['Jet']-heat/capacity)
        surf=self.surface
        acceleration=(L.v['Shelf']-self.prev_shelf_v)/h
        self.prev_shelf_v=L.v['Shelf'].copy()
        gravity=r.T@(np.array([0.,0.,-9.81])-acceleration)
        self.edge_flow=0.
        for site,direction,water,milk,temperature,edge_id in surf.flow(arriving,gravity,h):
            self.edge_flow+=(water+milk)/h
            self.drain_packets.append((s+r@site,r@direction,water,milk,temperature,edge_id))
        dT,water_heat,milk_heat=surf.exchange(self.T['Shelf'],self.capacity['Shelf'],h)
        self.T['Shelf']+=dT
        self.thermal_exchange_J['film_to_glass']+=water_heat
        self.thermal_exchange_J['milk_to_glass']+=milk_heat
        falling=[]
        for xyz,vel,w,m,temperature,edge_id in self.drain_packets:
            end=xyz+vel*h+[0,0,-4.905*h*h];vel[2]-=9.81*h
            if end[2]>.729:falling.append((end,vel,w,m,temperature,edge_id))
            elif .43<end[0]<1.31 and .219<end[1]<.59:
                self.waste_water+=w;self.waste_milk+=m
            else:self.escaped_water+=w;self.escaped+=m
        self.drain_packets=falling
        free=max(0.,1-(self.abs_milk+self.abs_water)/238.)
        water,milk,energy=surf.textile(L,cloth_contacts,h,free)
        self.abs_water+=water;self.abs_milk+=milk
        uptake_capacity=water*CW+milk*CM
        self.T['Cloth']+=(energy-uptake_capacity*self.T['Cloth'])/(self.capacity['Cloth']+uptake_capacity)
        self.capacity['Cloth']+=uptake_capacity
        self.water=float(surf.water.sum());self.dissolved=float(surf.solute.sum());self.milk=self.dissolved+float(surf.bound.sum())
        temps=surf.temperature(self.T['Shelf'])
        for key,weight in [('MilkFilm',surf.bound),('WaterFilm',CW*surf.water+CM*surf.solute)]:
            if weight.sum()>1e-12:self.T[key]=float((weight*temps).sum()/weight.sum())
        for k in NAMES:
            env=5.2 if L.p[k][1]>2.08 and (1.24<L.p[k][0]<1.86) else 20.7
            gain=.045/self.capacity[k] if k in EGGS else .32/self.capacity[k] if k in ('Leaker','Intact') else .0012
            self.T[k]+=(env-self.T[k])*h*gain
        for k in self.static_mass:
            env=5.2 if k.startswith('Rail') or k=='ColdLiner' else 20.7
            self.T[k]+=(env-self.T[k])*.14*h/self.capacity[k]
        for a,b in pairs:
            if a in self.capacity and b in self.capacity:
                flux=(self.T[b]-self.T[a])*.85*h
                self.T[a]+=flux/self.capacity[a];self.T[b]-=flux/self.capacity[b]
        self.capacity['Leaker/Contents']=max(.01,(self.stock+self.neck)*.00103*3830)
        for a,b,conductance in self.thermal_links:
            inverse_capacity=1/self.capacity[a]+1/self.capacity[b]
            energy=(self.T[b]-self.T[a])*(-math.expm1(-conductance*h*inverse_capacity))/inverse_capacity
            self.T[a]+=energy/self.capacity[a];self.T[b]-=energy/self.capacity[b]
        self.T['Drops']=self.T['Leaker/Contents']
        if self.soil:
            shell_temp=sum(v*self.T[k] for k,(v,_) in self.soil.items())/self.eggs
            self.T['EggMilk']+=(shell_temp-self.T['EggMilk'])*(1-math.exp(-2.5*h))
        self.T['CapturedMilk']+=(self.T['Drops']-self.T['CapturedMilk'])*(self.pan-old_pan)/max(self.pan,1.e-6)
        self.T['CapturedMilk']+=(self.T['Catch']-self.T['CapturedMilk'])*h*.045
        if falling:
            capacity = sum(w*CW + m*CM for _,_,w,m,_,edge in falling)
            self.T['Runoff'] = sum((w*CW + m*CM)*t for _,_,w,m,t,edge in falling) / capacity
    def balance(self):
        return dict(milk_error_ml=797.4-(self.stock+self.milk+self.pan+self.escaped+self.eggs+self.abs_milk+
                    self.waste_milk+self.neck+sum(v for _,_,v in self.drips)+sum(m for _,_,w,m,_,edge in self.drain_packets)),
                    water_error_ml=self.feed-(self.water+self.abs_water+self.waste_water+self.escaped_water+sum(w for _,_,w,m,_,edge in self.drain_packets)+sum(ml for age,ml in self.stream)))
    def publish(self,L):
        # Caps have a finite volume. Their contact footprint and height vary with wetting.
        def caps(name,items,levels=None):
            # RTX may retain the latest nonempty mesh when its buffers become empty.
            if name in self.parcel_visibility:
                self.parcel_visibility[name].Set(UsdGeom.Tokens.inherited if len(items) else UsdGeom.Tokens.invisible)
                if not len(items):
                    return
            n=48
            levels=levels if levels is not None else [(1,0),(.90,.48),(.64,.83),(.035,1)]
            g=self.geos[name];nr=len(levels);key=(len(items),nr)
            if self.shape_counts.get(name)!=key:
                if key not in self.topologies:
                    ring=np.arange(n,dtype=np.int32)
                    a=ring+np.arange(nr-1,dtype=np.int32)[:,None]*n
                    b=np.roll(a,-1,axis=1)
                    walls=np.stack((a,b,b+n,a+n),axis=-1).ravel()
                    one=np.concatenate((ring[::-1],walls,ring+(nr-1)*n))
                    start=np.arange(len(items),dtype=np.int32)[:,None]*(nr*n)
                    indices=Vt.IntArray.FromNumpy((one+start).ravel())
                    counts=np.full((len(items),(nr-1)*n+2),4,np.int32)
                    counts[:,0]=n;counts[:,-1]=n
                    self.topologies[key]=(Vt.IntArray.FromNumpy(counts.ravel()),indices)
                counts,indices=self.topologies[key]
                g.GetFaceVertexCountsAttr().Set(counts);g.GetFaceVertexIndicesAttr().Set(indices)
                self.shape_counts[name]=key
            elif not items:return
            if items:
                radii,heights=np.asarray(levels).T
                base=np.empty((nr,n,3))
                base[:,:,:2]=radii[:,None,None]*self.rim
                base[:,:,2]=heights[:,None]
                centers,scales,rot,jitter=map(np.asarray,zip(*items))
                v=base[None,:,:,:]*scales[:,None,None,:]
                v[:,:,:,:2]*=(1+jitter[:,None]*self.rim_noise)[:,None,:,None]
                p=(v.reshape(len(items),-1,3)@rot.transpose(0,2,1)+centers[:,None,:]).reshape(-1,3).astype('f')
            else:p=np.empty((0,3),'f')
            if name in self.last_points and np.array_equal(p,self.last_points[name]):return
            self.last_points[name]=p
            g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p))
            if len(p):g.GetExtentAttr().Set([p.min(0).tolist(),p.max(0).tolist()])
        Id=np.eye(3);r=L.R['Shelf'];s=L.p['Shelf']
        surf=self.surface
        self.film_mesh.publish(surf)
        state=(surf.compression,*surf.press_xy)
        if self.cloth_state is None or max(abs(a-b) for a,b in zip(state,self.cloth_state))>1e-5:
            self.cloth_state=state
            for g,rest in zip(self.cloth_meshes,self.cloth_rest):
                xyz=rest.copy()
                patch=np.exp(-.5*(((rest[:,0]-surf.press_xy[0])/.052)**2+((rest[:,1]-surf.press_xy[1])/.071)**2))
                # Local pore collapse is shared by the optical surface and uptake law.
                xyz[:,2]*=1-surf.compression*patch
                g.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(xyz))
                g.GetExtentAttr().Set([xyz.min(0).tolist(),xyz.max(0).tolist()])
        collected=min(.064,math.sqrt(self.pan*.00013))
        caps('CapturedMilk',[(np.array([*self.pan_center,.0002]),[collected,collected*.8,max(.00015,self.pan*1e-6/(math.pi*collected**2*.55))],Id,.1)] if collected else [])
        self.fill_scale.Set((1.,1.,self.stock/790.))
        films=[]
        for k,(ml,local) in self.soil.items():
            i=EGGS.index(k);r=L.R[k];n=local/np.linalg.norm(local)
            taper=1-.145*n[2]
            shell=n.copy();shell[:2]*=taper
            grad=np.array([n[0]/taper,n[1]/taper,n[2]+.145*(1-n[2]**2)/taper])
            normal=r@(grad/RAD[i]);normal/=np.linalg.norm(normal)
            point=L.p[k]+r@(shell*RAD[i])+normal*.00008
            axis=np.cross(normal,[0,1,0]);axis/=np.linalg.norm(axis)
            axes=np.column_stack((axis,np.cross(normal,axis),normal))
            radius=min(.014,math.sqrt(ml*1e-6/(math.pi*.0004)))
            films.append((point,[radius,.75*radius,.00055],axes,.17))
        caps('EggMilk',films)
        profile=[(.04,0),(.70,.13),(1.,.34),(.89,.57),(.51,.81),(.05,1)]
        coefficient=math.pi*sum((b-a)*(u*u+u*v+v*v)/3 for (u,a),(v,b) in zip(profile,profile[1:]))
        drops=[]
        for p,velocity,ml in self.drips:
            radius=(ml*1.e-6/(2.5*coefficient))**(1/3)
            drops.append((p-[0,0,1.11*radius],[radius,radius,2.5*radius],Id,0))
        if self.neck>.001:
            radius=(self.neck*1.e-6/(2.5*coefficient))**(1/3)
            drops.append((self.source(L)-[0,0,2.45*radius],[radius,radius,2.5*radius],Id,0))
        caps('Drops',drops,profile)
        spray=[]
        # Coherent parcels share the trajectory of a real wet edge. Adjacent
        # parcel faces meet halfway along the falling stream at their measured flux.
        for edge in (-2,2,-1,1):
            parcels=[q for q in self.drain_packets if q[-1]==edge and q[2]+q[3]>.0001]
            for j,(pos,velocity,w,m,temp,edge_id) in enumerate(parcels):
                first=pos+.5*STEP*velocity if j==0 else .5*(pos+parcels[j-1][0])
                last=pos-.5*STEP*velocity if j+1==len(parcels) else .5*(pos+parcels[j+1][0])
                axis=last-first;length=max(.0001,np.linalg.norm(axis))
                ez=axis/length;ex=np.cross([0.,1.,0.],ez);ex/=max(1e-12,np.linalg.norm(ex))
                rot=np.column_stack((ex,np.cross(ez,ex),ez))
                radius=math.sqrt((w+m)*1e-6/(math.pi*length))
                spray.append((first,[1.6*radius,radius/1.6,length],rot,.025))
        caps('Runoff',spray,[(1.,0.),(1.,1.)])
        # Zero-length point/index buffers can leave RTX drawing its last
        # valid mesh. Publish explicit USD visibility instead. Valve closure
        # alone is insufficient while the last parcels are still in flight.
        if self.stream:
            # The stream tapers as the actual falling water accelerates.
            # Its leading and trailing edges continue to move after valve release.
            edges=[]
            for age,ml in self.stream:
                t=age+.5*STEP
                height=max(self.jet_surface,TIP[2]-1.45*t-4.905*t*t)
                radius=math.sqrt(ml*1.e-6/(STEP*math.pi*(1.45+9.81*t)))
                edges.append((radius,height))
            age,ml=self.stream[-1];t=max(0.,age-.5*STEP)
            edges.append((math.sqrt(ml*1.e-6/(STEP*math.pi*(1.45+9.81*t))),TIP[2]-1.45*t-4.905*t*t))
            low=edges[0][1];length=edges[-1][1]-low
            levels=[(radius,(height-low)/max(length,1.e-8)) for radius,height in edges]
            caps('Jet',[(np.array([*TIP[:2],low]),[1.,1.,length],Id,0)],levels)
            self.jet_visibility.Set(UsdGeom.Tokens.inherited)
        else:
            self.jet_visibility.Set(UsdGeom.Tokens.invisible)
