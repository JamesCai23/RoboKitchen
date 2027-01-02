"""Surface geometry for liquid in flight and on the counter, from the live balances."""
import math
import numpy as np
from pxr import UsdGeom,UsdShade,Vt
from .scene import points,TOP,TIP,ROOM,H

class Transient:
    """A live, non-colliding surface owned entirely by the session layer."""
    def __init__(self, stage, path, material):
        self.stage, self.path, self.material = stage, path, material
        self.mesh = self.topology = None
        assert not stage.GetPrimAtPath(path), path

    def ensure(self, double_sided=False):
        if self.mesh is not None:
            return
        self.mesh = UsdGeom.Mesh.Define(self.stage, self.path)
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(double_sided)
        self.mesh.SetNormalsInterpolation('vertex')
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(self.material)

    def retire(self):
        if self.mesh is None:
            return
        # An empty topology can leave the last valid RTX triangle buffer alive.
        # Send visibility first, then a prim removal notice to USD/Fabric. On
        # rewetting even an identical count must rebuild the entire topology.
        self.mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        if not self.stage.RemovePrim(self.path) or self.stage.GetPrimAtPath(self.path):
            raise RuntimeError("Could not retire " + self.path)
        self.mesh = self.topology = None

    def commit(self, p, normals):
        self.mesh.GetNormalsAttr().Set(points(normals))
        self.mesh.GetPointsAttr().Set(points(p))
        self.mesh.GetExtentAttr().Set(points([p.min(0), p.max(0)]))
        self.mesh.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited)


class Drops(Transient):
    def __init__(self,s,parent,material):
        super().__init__(s,parent,material)
        # Smooth closed ellipsoid rings; an oblate cap occupies the observed wet footprint.
        lon=np.arange(12)*(2*np.pi/12)
        lat=np.linspace(-np.pi/2,np.pi/2,7)
        self.unit=np.array([(np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)) for a in lat for b in lon])
        self.faces=np.array([[12*i+j,12*i+(j+1)%12,12*(i+1)+(j+1)%12,12*(i+1)+j] for i in range(6) for j in range(12)])
        a,b,c,d=self.unit[self.faces].transpose(1,0,2)
        volume=abs(np.einsum('ij,ij->',a,np.cross(b,c)+np.cross(c,d)))/6
        self.unit*=((4*np.pi/3)/volume)**(1/3)
    def publish(self,centres,radii):
        n=len(centres)
        if not n:
            return self.retire()
        self.ensure(double_sided=True)
        if n!=self.topology:
            self.mesh.GetFaceVertexCountsAttr().Set([4]*(len(self.faces)*n))
            indices = self.faces[None,:,:]+len(self.unit)*np.arange(n)[:,None,None]
            self.mesh.GetFaceVertexIndicesAttr().Set(indices.ravel().tolist())
            self.topology=n
        p=(self.unit[None,:,:]*np.asarray(radii)[:,None,:]+np.asarray(centres)[:,None,:]).reshape(-1,3)
        normals=self.unit[None,:,:]/np.asarray(radii)[:,None,:]
        normals/=np.maximum(1e-12,np.linalg.norm(normals,axis=2,keepdims=True))
        self.commit(p,normals.reshape(-1,3))

class Streams(Transient):
    """Build a tube around consecutive live parcels from one emitter."""
    def __init__(self,stage,path,material):
        super().__init__(stage,path,material)
        self.angle=2*np.pi*np.arange(24)/24
        self.topology=None

    def publish(self,groups,nozzle_parcel=None):
        if not groups:
            return self.retire()
        self.ensure()
        vertices=[];normals=[];faces=[];face_sizes=[]
        shape=tuple(len(group) for group in groups)
        offset=0
        for group in groups:
            pos=np.array([p[0] for p in group])
            volume=np.array([p[2]*1e-6 for p in group])
            vel=np.array([p[1] for p in group])
            # Rows are ordered from oldest to newest, toward the lip.
            attached=group[-1] is nozzle_parcel
            top=TIP if attached else pos[-1]-vel[-1]*H/2
            centres=np.vstack((pos[0]+vel[0]*H/2,pos,top))
            vectors=np.diff(centres,axis=0)
            dist=np.maximum(np.linalg.norm(vectors,axis=1),.0001)
            directions=vectors/dist[:,None]
            axes=np.vstack((directions[0],directions[:-1]+directions[1:],directions[-1]))
            axes/=np.maximum(np.linalg.norm(axes,axis=1,keepdims=True),1e-10)
            basis=np.tile([1.,0.,0.],(len(centres),1))
            basis[abs(axes[:,0])>.85]=[0.,1.,0.]
            ex=np.cross(axes,basis);ex/=np.maximum(np.linalg.norm(ex,axis=1,keepdims=True),1e-10)
            ey=np.cross(axes,ex)
            ring=ex[:,None,:]*np.cos(self.angle)[None,:,None]+ey[:,None,:]*np.sin(self.angle)[None,:,None]
            span=(dist[:-1]+dist[1:])*.5
            span[0]+=.5*dist[0];span[-1]+=.5*dist[-1]
            radii=np.sqrt(volume/(np.pi*span))
            radii=np.r_[.18*radii[0],radii,radii[-1] if attached else .18*radii[-1]]
            # Measure the oriented triangles of the closed surface in local coordinates.
            # This also covers tapered and bent jets where the axis changes direction.
            origin=centres[0]
            base=centres-origin
            target=volume.sum()
            local=base[:,None,:]+radii[:,None,None]*ring
            for _ in range(3):
                low,high=local[:-1],local[1:]
                ln=np.roll(low,-1,axis=1);hn=np.roll(high,-1,axis=1)
                sides=(np.einsum('nki,nki->',low,np.cross(ln,hn))+
                       np.einsum('nki,nki->',low,np.cross(hn,high)))
                caps=np.dot(base[-1],np.cross(local[-1],np.roll(local[-1],-1,axis=0)).sum(0))
                caps-=np.dot(base[0],np.cross(local[0],np.roll(local[0],-1,axis=0)).sum(0))
                actual=abs(sides+caps)/6.
                if actual<=1e-14:break
                ratio=target/actual
                if abs(ratio-1.)<1e-5:break
                radii*=np.sqrt(ratio)
                local=base[:,None,:]+radii[:,None,None]*ring
            vertices.append((origin+local).reshape(-1,3))
            normals.append(ring.reshape(-1,3))
            if shape!=self.topology:
                i=np.arange(len(centres)-1)[:,None]*24+offset
                j=np.arange(24)[None,:];k=(j+1)%24
                side=np.stack((i+j,i+k,i+k+24,i+j+24),axis=-1).reshape(-1,4)
                faces.extend((side.ravel(),offset+np.arange(24)[::-1],offset+(len(centres)-1)*24+np.arange(24)))
                face_sizes.extend((np.full(len(side),4,dtype=np.int32),[24,24]))
            offset+=len(centres)*24
        if shape!=self.topology:
            indices=np.asarray(np.concatenate(faces),dtype=np.int32)
            self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))
            self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.asarray(np.concatenate(face_sizes),dtype=np.int32)))
            self.topology=shape
        self.commit(np.vstack(vertices),np.vstack(normals))

class FlowGeometry:
    def __init__(self,s):
        from .scene import shade
        water=shade(s,'/Service/Materials/Water',(.79,.89,.91),.055)
        from pxr import Sdf
        sh=UsdShade.Shader(s.GetPrimAtPath('/Service/Materials/Water/Surface'))
        sh.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.42)
        soup=UsdShade.Material(s.GetPrimAtPath('/Service/Materials/Broth'))
        self.stream=Streams(s,'/Service/Pour',soup);self.splash=Drops(s,'/Service/BrownDrops',soup)
        from .counter import CounterFilm
        film=shade(s,'/Service/Materials/CounterFilm',(.51,.285,.101),.115)
        sh=UsdShade.Shader(s.GetPrimAtPath('/Service/Materials/CounterFilm/Surface'))
        sh.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.344)
        alpha=sh.CreateInput('opacity',Sdf.ValueTypeNames.Float)
        alpha.Set(.12)
        self.counter=CounterFilm(s,film,alpha)
        from .basin import RinseBath
        self.bath=RinseBath(s,water)
        self.off_counter=Drops(s,'/Service/FloorBroth',soup)
        UsdGeom.Xform.Define(s,'/Service/Rinse')
        self.jet=Streams(s,'/Service/Rinse/Jet',water)
        self.spray=Drops(s,'/Service/Rinse/Drops',water)
        self.runoff=Drops(s,'/Service/Runoff',water)
        self.parts=(self.stream,self.splash,self.jet,self.spray,self.runoff,self.off_counter)
        self.spots={}
    def update(self,L,flight_only=False):
        pos=[];rads=[]
        groups=[]
        for emitter in ('ladle','pot'):
            chain=[]
            for parcel in (p for p in L.parcels if p[5]==emitter):
                if chain:
                    age=parcel[4]-chain[-1][4]
                    gap=np.linalg.norm(parcel[0]-chain[-1][0])
                    reach=H*(np.linalg.norm(parcel[1])+np.linalg.norm(chain[-1][1]))*.70+.002
                    if age!=1 or gap>reach:
                        groups.append(chain);chain=[]
                chain.append(parcel)
            if chain:groups.append(chain)
        detached=[p for p in L.parcels if p[5]=='drop']+[g[0] for g in groups if len(g)==1]
        for x,v,ml,t,step,emitter in detached:
            r=(ml*1e-6*.75/np.pi)**(1/3);stretch=max(1.,min(2.,abs(v[2])*H*.45/max(r,.0001)))
            pos.append(x);rads.append([r/stretch**.5,r/stretch**.5,r*stretch])
        pours=[g for g in groups if len(g)>1]
        self.stream.publish(pours)
        self.splash.publish(pos,rads)
        if not flight_only:
            self.counter.publish()
            self.bath.publish()
        pos=[];rads=[]
        for x,y,ml,temp in L.floor_drops:
            h=min(.0013,(ml*1e-6*.75/np.pi)**(1/3))
            radius=(ml*1e-6*.75/(np.pi*h))**.5
            pos.append([x,y,L.floor_height+h*.50]);rads.append([radius*1.09,radius/1.09,h])
        self.off_counter.publish(pos,rads)
        pos=[];rads=[];groups=[];chain=[]
        for parcel in L.jet:
            x,v,ml,born=parcel
            radius=math.sqrt(ml*1e-6/(np.pi*np.linalg.norm(v)*H))
            # Four e-foldings of the fastest capillary instability of a water
            # cylinder. Thin portions detach first as the real faucet closes.
            breakup=4./.343*math.sqrt(999.*radius**3/.073)
            coherent=(L.tick-born+.5)*H<breakup
            if chain and (not coherent or born!=chain[-1][3]+1):
                groups.append(chain);chain=[]
            if coherent:
                chain.append(parcel)
            else:
                r=(ml*1e-6*.75/np.pi)**(1/3)
                pos.append(x);rads.append([r,r,r])
        if chain:groups.append(chain)
        attached=L.jet[-1] if L.jet and L.jet[-1][3]==L.tick else None
        self.jet.publish(groups,attached)
        self.spray.publish(pos,rads)
        runoff=[p for p in L.parcels if p[5]=='wash']
        radii=[(p[2]*1e-6*.75/np.pi)**(1/3) for p in runoff]
        self.runoff.publish([p[0] for p in runoff],[[r/1.12**.5,r/1.12**.5,1.12*r] for r in radii])
        # Exactly the same partition for native class IDs and thermal probes.
        # A singleton ladle stream is a BrownDrop, a wash impact is Runoff.
        self.spots={
            self.stream.path: [(p[0],p[3]) for group in pours for p in group],
            self.splash.path: [(p[0],p[3]) for p in detached],
            self.runoff.path: [(p[0],p[3]) for p in runoff],
            self.off_counter.path: [([x,y,L.floor_height],t) for x,y,ml,t in L.floor_drops],
            self.jet.path: [(p[0],17.) for group in groups for p in group],
            self.spray.path: [(x,17.) for x in pos],
        }
        for part in self.parts:
            if bool(self.spots[part.path]) != (part.mesh is not None):
                raise RuntimeError("Mismatched native liquid geometry " + part.path)


def publish_vessel(mesh,top,floor,ceramic=False):
    """Close the free surface at the real floor and sidewalls for optical absorption."""
    edge=top[-1]
    if ceramic:
        planar=edge[:,:2]/np.maximum(np.linalg.norm(edge[:,:2],axis=1,keepdims=True),1e-10)
        # Preserve every physical profile break below the current waterline.
        # Fill the spare rings inside the longest straight frustum.
        limit=max(floor+1e-8,float(edge[:,2].mean()))
        tiers=sorted({floor,limit,*[z for z in (.014,.019,.027,.068) if floor<z<limit]})
        while len(tiers)<6:
            gap=int(np.argmax(np.diff(tiers)));tiers.insert(gap+1,(tiers[gap]+tiers[gap+1])*.5)
        layers=[]
        for level in tiers[-2::-1]:
            z=np.minimum(edge[:,2],level)
            radius=np.interp(z,[.012,.014,.019,.027,.068],[.066,.070,.074,.075,.076])
            layers.append(np.column_stack((radius[:,None]*planar,z)))
    else:
        layers=[np.column_stack((edge[:,:2],np.full(len(edge),floor)))]
    from .optics635 import vessel
    if vessel(mesh,top,layers):return
    dr=np.gradient(top,axis=0)
    da=np.roll(top,-1,axis=1)-np.roll(top,1,axis=1)
    surface_normals=np.cross(dr,da)
    surface_normals/=np.maximum(np.linalg.norm(surface_normals,axis=2,keepdims=True),1e-12)
    side_normals=np.column_stack((edge[:,:2],np.zeros(len(edge))))
    side_normals/=np.maximum(np.linalg.norm(side_normals,axis=1,keepdims=True),1e-12)
    xyz=np.vstack((top.reshape(-1,3),*layers))
    normal=np.vstack((surface_normals.reshape(-1,3),*([side_normals]*len(layers))))
    mesh.GetNormalsAttr().Set(points(normal));mesh.GetPointsAttr().Set(points(xyz))
    mesh.GetExtentAttr().Set(points([xyz.min(0),xyz.max(0)]))
