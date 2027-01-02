"""Finite mass water parcels in the tap and pressurised loop, SI with ml volumes."""
import numpy as np
from math import pi,sqrt,sin,cos
from functools import lru_cache
from .spec import *
CAPACITY=np.asarray(list(MASS.values()))*np.asarray([500,850,1500,590,850,850,510,480,700,650]+[3200]*12)
@lru_cache(maxsize=512)
def heat_body(path):
    name=path.split('/')[2] if path.startswith('/World/') else ''
    return NAMES.index(name) if name in MASS else -1
CONTACT_SKIN=np.array([.00013 if k in SCRAPS else 0. for k in NAMES])
def conduct(temperature,contacts,h):
    """Exchange heat only across touching material or a loaded rest contact."""
    before=temperature.copy()
    for a,b,_,_,impulse,separation,_,_ in contacts:
        if separation>=0. and not (impulse[0] or impulse[1] or impulse[2]):continue
        j=heat_body(a);k=heat_body(b)
        if j<0 or k<0 or separation>CONTACT_SKIN[j]+CONTACT_SKIN[k]+2e-6:continue
        heat=(temperature[j]-temperature[k])*.012*h
        temperature[j]-=heat/CAPACITY[j]
        temperature[k]+=heat/CAPACITY[k]
    return (temperature-before)*CAPACITY

class Circuit:
    def __init__(self,stage):
        from .receiver import Receiver
        self.receiver=Receiver(stage)
        self.tap=self.spray=self.rinse=self.leak=self.impact=self.drain=self.inlet=self.outlet=self.ran=0.
        self.pool=450.;self.p=np.empty((0,8))
        self.jet=self.drops=self.last_topology=None
        self.film=np.zeros(len(NAMES));self.hit=self.film.copy();self.surface_hits=[]
        self.rng=np.random.default_rng(303)
        self.r=np.array(JET);self.rotor=0.;self.wet={};self.reactions=[];self.returned=0.;self.filtered=0.;self.bypass=0.;self.sump=0.;self.capacity=0.;self.mesh_C=21.;self.endpoints={}
        # Elastic storage in the outlet feed, reported as part of pool water.
        # Thin-wall hoop compliance, nominal pump head inferred from nozzle speed.
        radius=.005
        feed_length=.40
        wall=.001
        modulus=5e6
        self.compliance_ml_pa=2*pi*radius**3*feed_length*1e6/(wall*modulus)
        self.line_ml=0.
        self.drive=False
        self.nozzle_speed=0.

    def discharge(self,L):
        h=L.h
        area=len(JET)*pi*.00068**2
        speed=4.*min(1.,self.pool/100.)
        self.drive=L.pose[8,1]>.768 and L.latched and self.pool>3.
        if self.drive:
            pressure=.5*999.*speed**2
            self.line_ml=min(self.pool,pressure*self.compliance_ml_pa)
            issued=min(self.pool-self.line_ml,area*speed*h*1e6)
        elif self.line_ml>0:
            pressure=self.line_ml/self.compliance_ml_pa
            rate=area*sqrt(2*pressure/999.)*1e6
            # Integrate dV/dt = -A sqrt(2 V/(rho C)) to atmospheric pressure.
            remaining=self.line_ml*max(0.,1.-h*rate/(2*self.line_ml))**2
            issued=self.line_ml-remaining
            self.line_ml=remaining
        else:issued=0.
        self.pool-=issued
        self.ran+=issued
        self.spray=issued/h
        self.nozzle_speed=self.spray*1e-6/area
        if L.angle(0)>=.004 or L.depth()<.002:
            self.leak+=issued
    def exposure(self,L):
        return L.wash_load.exposure(L)
    def breakup(self,parents,remaining_s):
        """Split impinging flux with a zero-net-momentum velocity spread."""
        n=len(parents)
        if not n:return parents
        # The gauze breaks the tap stream across adjacent openings. A
        # characteristic released diameter of 1.35 capillary lengths gives
        # about 0.026 ml per drop for water at the measured supply temperature.
        if np.all(parents[:,7]==3):
            capillary_length=sqrt(.073/(999.*9.81))
            volume_ml=pi/6*(1.35*capillary_length)**3*1e6
            parts=max(2,int(np.ceil(parents[:,6].mean()/volume_ml)))
        else:
            parts=6
        share=self.rng.gamma(2.,1.,size=(n,parts))
        share/=share.sum(axis=1,keepdims=True)
        child=np.repeat(parents[:,None,:],parts,axis=1)
        child[:,:,6]*=share
        scatter=self.rng.normal(0.,1.,(n,parts,3))
        scatter[:,:,2]*=.33
        scatter-=(scatter*share[:,:,None]).sum(axis=1,keepdims=True)
        scale=np.sqrt((scatter**2*share[:,:,None]).sum(axis=(1,2)))
        # Use a portion of the speed lost on impact for breakup.
        rms=np.minimum(.34,.46*np.linalg.norm(parents[:,3:6],axis=1))
        spreading=scatter*(rms/scale)[:,None,None]
        child[:,:,3:6]+=spreading
        # The centres split at the measured hit, inside the substep. Advect
        # each secondary parcel for the remaining physical flight time.
        # Volume-weighted spreading has zero net momentum and displacement.
        child[:,:,:3]+=spreading*remaining_s[:,None,None]
        return child.reshape(-1,8)
    def intercept(self,L,j,index,fraction,old,normals=None,triangles=None):
        """Resolve a ballistic segment at impact and retain flight after impact."""
        if len(index)==0:return
        p=self.p
        h=L.h
        point=old[index]+fraction[:,None]*(p[index,:3]-old[index])
        for i,x in zip(index,point):self.endpoints[float(p[i,7])]=x.copy()
        incoming=p[index,3:6].copy()
        outgoing=incoming.copy()
        if j==3:
            outgoing[:,2]*=.52
            outgoing[:,:2]=self.rng.normal(0.,.20,size=(len(index),2))
        elif normals is not None:
            surface_velocity=L.v[j]+np.cross(L.w[j],point-L.com[j])
            relative=incoming-surface_velocity
            normal_speed=np.sum(relative*normals,axis=1)[:,None]*normals
            outgoing=surface_velocity+.28*(relative-normal_speed)-.18*normal_speed
            surface=L.wash_load.surfaces[j]
            for idx,tri,x,n in zip(index,triangles,point,normals):
                self.surface_hits.append([surface.part_names[surface.part_index[tri]],int(tri),
                    float(p[idx,7]),float(p[idx,6]),x,n])
        else:
            outgoing[:,2]*=-.18
            outgoing[:,:2]*=.28
        p[index,3:6]=outgoing
        remaining=(1.-fraction)*self.flight_s[index]
        self.remaining_s[index]=remaining
        p[index,:3]=point+remaining[:,None]*outgoing
        p[index,7]=3 if j==3 else 2
        if j is None:return
        mass=p[index,6]*.001
        self.hit[j]+=p[index,6].sum()
        force=(incoming-outgoing)*mass[:,None]/h
        for x,f in zip(point,force):self.reactions.append((j,x,f*h))
        if j==3:
            self.rinse+=self.hit[3]
            self.impact=-force[:,2].sum()
    def step(self,L,contacts):
        H=L.h
        self.receiver.begin()
        self.rotor=L.angle(2)
        self.tap=96.*max(0,min(1.,(L.angle(7)-.11)/.66))
        self.spray=0.;new=[];self.reactions=[];self.endpoints={};self.surface_hits=[]
        flight=None
        if self.tap>0:
            # Integrate the continuous inlet at six distinct discharge times.
            # Their weights recover the lever-controlled volume exactly.
            count=6
            residence=H*(np.arange(count)+.5)/count
            new.extend([*TIP,0.,0.,-1.62,self.tap*H/count,0] for _ in residence[::-1])
            flight=np.r_[np.full(len(self.p),H),residence[::-1]][:,None]
            self.inlet+=self.tap*H
        self.discharge(L)
        if self.spray:
            a=L.angle(2);s=sin(a);c=cos(a)
            for ix,r in enumerate(JET):
                vt=L.w[2,2]*r-self.nozzle_speed*(.21 if r>0 else -.21)
                new.append([A[0]+r*c,A[1]+r*s,.235,-vt*s,vt*c,self.nozzle_speed*sqrt(1.-.21**2),self.spray*H/len(JET),1+ix/16])
        # Keep immutable prior parcel snapshot for independent sensor reads.
        self.p=np.vstack((self.p,new)) if new else self.p.copy()
        self.hit[:]=0;self.impact=0
        if len(self.p):
            p=self.p;old=p[:,:3].copy();z0=old[:,2]
            if flight is None:
                p[:,5]-=9.81*H
                p[:,:3]+=p[:,3:6]*H
            else:
                if len(flight)<len(p):
                    flight=np.vstack((flight,np.full((len(p)-len(flight),1),H)))
                p[:,5]-=9.81*flight[:,0]
                p[:,:3]+=p[:,3:6]*flight
            self.flight_s=np.full(len(p),H) if flight is None else flight[:,0]
            self.remaining_s=np.zeros(len(p))
            coherent=p[:,7]<2
            tap=p[:,7]==0;up=(p[:,7]>=1)&(p[:,7]<2)
            fp=L.pose[3,:3];z=fp[2]+.005
            ii=np.flatnonzero(tap&(z0>z)&(p[:,2]<=z)&(L.M[3,2,2]>.95))
            if len(ii):
                t=(z-z0[ii])/(p[ii,2]-z0[ii])
                xy=old[ii,:2]+t[:,None]*(p[ii,:2]-old[ii,:2])
                aperture=np.sum((xy-fp[:2])**2,axis=1)<.027**2
                self.intercept(L,3,ii[aperture],t[aperture],old)
            if up.any():
                active=np.flatnonzero(up)
                owner,fraction,normals,triangles=L.wash_load.intercept(L,old[active],p[active,:3])
                for j in L.wash_load.surfaces:
                    selected=owner==j
                    if np.any(selected):
                        self.intercept(L,j,active[selected],fraction[selected],old,normals[selected],triangles[selected])
                ii=np.flatnonzero((p[:,7]>=1)&(p[:,7]<2)&(p[:,2]>=.545))
                if len(ii):self.intercept(L,None,ii,(.545-z0[ii])/(p[ii,2]-z0[ii]),old)
            # A tag 3 drop is born at the gauze well above the catch.
            # Only its post-breakup trajectory can reach a receiving surface.
            sink=np.zeros(len(p),dtype=bool)
            sink[self.receiver.resolve(L,p,old,self.flight_s,self.reactions)]=True
            ret=(p[:,2]<=.18)&(p[:,7]>=1)&(p[:,7]<3)
            self.sump+=p[ret,6].sum();self.returned+=p[ret,6].sum()
            broken=coherent&(p[:,7]>=2)&~(sink|ret)
            self.p=p[~(sink|ret|broken)]
            if broken.any():
                self.p=np.vstack([self.p,self.breakup(p[broken],self.remaining_s[broken])])
        tap_air=self.p[(self.p[:,7]==0)|(self.p[:,7]==3),6].sum()
        self.receiver.advance(L,self.inlet,tap_air)
        self.outlet=self.receiver.received
        # Drainage from the pan through the basket under pump suction.
        # 54 mm floor, crossed 0.86 mm wires on 2 mm pitch, loose solids
        # occlude projected area. An absent basket leaves an unfiltered path.
        if self.sump>0:
            near=np.linalg.norm(L.pose[3,:3]-S)<.003
            dirt=np.sum(np.linalg.norm(L.pose[10:,:3]-S,axis=1)<.036)
            area=pi*.027**2*(1-.00086/.002)**2
            if near:area=max(0.,area-dirt*pi*.0039**2)
            else:area=pi*.032**2
            self.capacity=1e6*.55*area*sqrt(2*9.81*(.003+self.sump*1e-6/.23))
            dv=min(self.sump,self.capacity*H)
            self.pool+=dv;self.drain+=dv;self.sump-=dv
            if near:self.filtered+=dv;self.hit[3]+=dv
            else:self.bypass+=dv
        self.film[:]=np.minimum(1.,self.film*(.998**(H/.01))+self.hit*.08)
        # Lumped contact heat balance, water heat capacity 4.18 J/(ml K).
        C=CAPACITY
        L.T+=(22.-L.T)*.003*H
        L.T+=(np.where((np.arange(len(C))==3)&(self.impact>0),15.,19.)-L.T)*(1-np.exp(-self.hit*1.02/C))
        self.contact_heat_J=conduct(L.T,contacts,H)
    def log(self):return dict(routing=self.receiver.log(),line_ml=self.line_ml,line_pressure_pa=self.line_ml/self.compliance_ml_pa,power=self.drive,nozzle_m_s=self.nozzle_speed,sump=self.sump,drain_capacity_ml_s=self.capacity,filtered=self.filtered,bypass=self.bypass,returned=self.returned,tap=self.tap,spray=self.spray,rinse=self.rinse,inlet=self.inlet,outlet=self.outlet,pool=self.pool,ran=self.ran,drain=self.drain,in_flight=self.p[:,6].sum(),hit=self.hit.copy(),film=self.film.copy())
    @staticmethod
    def _remove_surface(stage,surface):
        # host.py edits the session layer. Remove the populated rprim before
        # Hydra sees any empty topology, and check the composed stage too.
        path=surface.GetPath()
        if not stage.RemovePrim(path) or stage.GetPrimAtPath(path):
            raise RuntimeError(f'Could not retire discharged water geometry {path}')

    @staticmethod
    def _bind_water(stage,surface):
        from pxr import UsdShade
        material=UsdShade.Material.Get(stage,'/Finish/water')
        if not material or not UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material):
            raise RuntimeError(f'Cannot bind water material to {surface.GetPath()}')

    def publish(self,stage,catch_visible=True,door=None):
        from pxr import Sdf,Vt,UsdGeom
        edits=[]
        self.occlusion=dict(exterior=door is not None,spray_vertices=0,drops=0)
        def occluded(points,radius):
            # In door coordinates the camera lies at positive x. Cross
            # multiply ray intersections with the central plate. Bound the
            # numerator and denominator over each *entire* droplet sphere.
            eye,center,rotation,half=door
            q=(points-center)@rotation
            inside=q[:,0]+radius<-.001
            for j in (1,2):
                abs_num=abs(eye[0]*q[:,j]-eye[j]*q[:,0])
                inside &= (abs_num+radius*np.hypot(eye[0],eye[j]) <
                           (half[j]-.001)*(eye[0]-q[:,0]-radius))
            return inside
        def commit():
            # Resolve every USD attribute first. Only value writes occur
            # inside the change block, before Hydra consumes the new state.
            with Sdf.ChangeBlock():
                for attribute,value in edits:attribute.Set(value)
        # Only write changing fields. After the last parcel, clear the jets
        # once. Lens, render and all instrument reads still run on every exposure.
        for body,surfaces in WET_FINISHES.items():
            j=NAMES.index(body)
            wet=round(float(self.film[j]),6)
            if wet!=self.wet.get(j,0.):
                prim=stage.GetPrimAtPath(PATH[body])
                for material,dry in surfaces.items():
                    edits.append((prim.GetAttribute('primvars:roughness_'+material),dry*(1-.68*wet)))
                self.wet[j]=wet
        # The catch and hydraulic dynamics advance every substep. Only
        # submit camera-dependent refraction when its bounds can cast rays
        # into this exposure. Never report a cached optical measurement.
        if catch_visible:
            self.receiver.publish(stage,edits)
        else:
            self.receiver.optics.last=None
        if not len(self.p) and self.jet is None and self.drops is None:
            commit()
            return
        p=self.p
        # Reconstruct free surfaces from volume per unit length on each live jet.
        # Parcel centre order is oldest to newest. Returning spray breaks up into drops.
        paths=[];volumes=[];target_ml=[];topology=[];drop=(p[:,7]>=2)
        for ix in range(-1,len(JET)):
            tag=0 if ix<0 else 1+ix/16
            ii=np.where(p[:,7]==tag)[0]
            if not len(ii):continue
            path=p[ii,:3]
            r=JET[ix]
            source=TIP if ix<0 else (A[0]+r*cos(self.rotor),A[1]+r*sin(self.rotor),.235)
            vol=p[ii,6]
            # Include the current discharge throat and each measured
            # interception. At coarse step sizes even a one-parcel stream
            # can span the whole height from the spindle to a nearby wire.
            if (self.tap if ix<0 else self.spray)>0:
                path=np.vstack([path,source]);vol=np.r_[vol,vol[-1]]
            if tag in self.endpoints:
                point=self.endpoints[tag]
                if .0002<np.linalg.norm(point-path[0])<.063:
                    path=np.vstack([point,path]);vol=np.r_[vol[0],vol]
            if len(path)<2:
                drop[ii]=True;continue
            paths.append(path);volumes.append(vol);target_ml.append(p[ii,6].sum())
            topology.append((len(path),ix<0))
        if paths:
            lengths=np.asarray([len(path) for path in paths])
            group=np.repeat(np.arange(len(paths)),lengths)
            first=np.r_[0,np.cumsum(lengths[:-1])]
            last=first+lengths-1
            path=np.concatenate(paths)
            vol=np.concatenate(volumes)
            tangent=(np.roll(path,-1,axis=0)-np.roll(path,1,axis=0))*.5
            tangent[first]=path[first+1]-path[first]
            tangent[last]=path[last]-path[last-1]
            dz=np.maximum(np.linalg.norm(tangent,axis=1),.003)
            radius=np.sqrt(1e-6*vol/(pi*dz))
            edge=np.flatnonzero(group[:-1]==group[1:])
            radius0=radius[edge];radius1=radius[edge+1]
            ds=np.linalg.norm(path[edge+1]-path[edge],axis=1)
            represented=np.bincount(group[edge],weights=ds*(pi/3)*(radius0**2+radius0*radius1+radius1**2),minlength=len(paths))
            radius*=np.sqrt(np.asarray(target_ml)*1e-6/np.maximum(represented,1e-14))[group]
            t=np.arange(12)[None,:]*(pi/6)
            phase=path[:,2:3]*84
            radii=radius[:,None]*(1+.053*np.cos(phase+3*t)+.035*np.cos(phase*1.82-5*t))
            x=path[:,0:1]+radii*np.cos(t);y=path[:,1:2]+radii*np.sin(t)
            xyz=np.stack((x,y,np.broadcast_to(path[:,2:3],x.shape)),axis=2).reshape(-1,3).astype('f')
        else:xyz=np.empty((0,3),'f')
        if door is not None and len(xyz) and occluded(xyz,0.).all():
            self.occlusion['spray_vertices']=len(xyz)
            xyz=np.empty((0,3),'f')
            topology=[]
        # Cull optical geometry only after solving the full flow. Mask
        # individual spheres, never approximate visible jets with a proxy.
        d=p[drop]
        w=np.cbrt(6e-6*d[:,6]/pi)
        if door is not None and len(d):
            hidden=occluded(d[:,:3],w*.5)
            self.occlusion['drops']=int(hidden.sum())
            d=d[~hidden]
            w=w[~hidden]
        # A coherent column can end while the broken drops are still in
        # flight. Retire each independently at this frozen exposure, outside
        # the attribute change block. Keep the catch film and wet finishes.
        if not len(xyz) and self.jet is not None:
            self._remove_surface(stage,self.jet)
            self.jet=self.last_topology=None
        if not len(d) and self.drops is not None:
            self._remove_surface(stage,self.drops)
            self.drops=None
        if len(xyz):
            if self.jet is None:
                self.jet=UsdGeom.Mesh.Define(stage,'/World/JetSurface')
                self.jet.CreateSubdivisionSchemeAttr('none')
                self.jet.CreateDoubleSidedAttr(True)
                self._bind_water(stage,self.jet)
            edits.append((self.jet.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(xyz)))
        if len(xyz) and topology!=self.last_topology:
            faces=[]
            offset=0
            for rings,downwards in topology:
                edge=np.arange((rings-1)*12,dtype='i').reshape(-1,12)+offset
                other=np.roll(edge,-1,axis=1)
                corners=(edge,other,other+12,edge+12) if downwards else (edge,edge+12,other+12,other)
                faces.append(np.stack(corners,axis=-1).reshape(-1,4));offset+=12*rings
            quads=np.concatenate(faces)
            edits.append((self.jet.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(quads.ravel())))
            edits.append((self.jet.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(quads),4,'i'))))
            self.last_topology=topology
        if len(d):
            if self.drops is None:
                self.drops=UsdGeom.Points.Define(stage,'/World/Water')
                self.drops.CreateWidthsAttr()
                self.drops.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                self._bind_water(stage,self.drops)
            positions=d[:,:3].astype('f')
            diameters=w.astype('f')
            edits.append((self.drops.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(positions)))
            edits.append((self.drops.GetWidthsAttr(),Vt.FloatArray.FromNumpy(diameters)))
            radii=diameters[:,None]*.5
            extent=np.array([(positions-radii).min(0),(positions+radii).max(0)],'f')
            edits.append((self.drops.GetExtentAttr(),Vt.Vec3fArray.FromNumpy(extent)))
        commit()
