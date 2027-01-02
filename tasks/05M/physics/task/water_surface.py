"""One optical mesh per emitter, carrying the identity of every liquid face."""
import numpy as np
from pxr import Gf,Sdf,UsdGeom as U,Vt
from .spec import pi


def droplet(n,bands):
    az=np.arange(n)*2*pi/n
    rings=[np.column_stack((np.cos(az)*np.sin(t),np.sin(az)*np.sin(t),np.full(n,np.cos(t)))) for t in np.arange(1,bands)*pi/bands]
    unit=np.vstack(([[0,0,1]],*rings,[[0,0,-1]]))
    tri=[]
    for j in range(n):
        k=(j+1)%n
        tri.extend([(0,1+j,1+k),(len(unit)-1,1+(bands-2)*n+k,1+(bands-2)*n+j)])
        for row in range(bands-2):
            a=1+row*n+j;b=1+row*n+k
            tri.extend([(a,a+n,b+n),(a,b+n,b)])
    tri=np.asarray(tri,dtype='i');a,b,c=unit[tri].transpose(1,0,2)
    volume=np.einsum('ij,ij->',a,np.cross(b,c))/6
    return unit,tri,(4*pi/(3*volume))**(1/3)


class LiquidSurface:
    def __init__(self,stage,path):
        self.stage=stage;self.path=path;self.active=False
        facets=(16,8) if path.endswith('MachineJets') else (24,12)
        self.unit,self.ball,self.correct=droplet(*facets)
        self.cached_spheres=np.empty((0,3),dtype=np.int32)
        self.cap=self.unit.copy();self.cap[:,2]=np.maximum(0.,self.unit[:,2])**2
        a,b,c=self.cap[self.ball].transpose(1,0,2)
        self.cap_volume=float(np.einsum('ij,ij->',a,np.cross(b,c))/6)
        self.theta=np.arange(16)*2*pi/16
        j=np.arange(16,dtype='i');k=(j+1)%16
        self.tube=np.concatenate((np.stack((j,k,k+16),1),np.stack((j,k+16,j+16),1),
                                  np.stack((np.full(16,32),k,j),1),np.stack((np.full(16,33),j+16,k+16),1))).astype('i')
        self.points=np.empty((0,3));self.tri=np.empty((0,3),dtype='i');self.last_sizes=None;self.tree=None
        # Keep the material binding and prim resident. Visibility follows
        # live parcel count, together with the geometry in one change block.
        self.mesh=U.Mesh.Get(stage,path)
        self.visible=self.mesh.CreateVisibilityAttr()
        self.visible.Set(U.Tokens.invisible)

    def update(self,pos,tail,ml,temp,serial,air,tubes,taper=None,steel=None,return_pan=False,edits=None):
        if not len(ml):
            if self.active:
                self.visible.Set(U.Tokens.invisible)
                self.active=False;self.last_sizes=None;self.tree=None
            return
        from . import _wash
        mesh=self.mesh
        drops=~tubes;dc=int(drops.sum());tc=int(tubes.sum())
        scale=(ml[drops]*3e-6/(4*pi))[:,None]**(1/3)*self.correct*np.where(air[drops,None],[.97,.97,1/.97**2],[1.8,1.8,1/1.8**2])
        center=pos[drops].copy()
        center[~air[drops],2]+=scale[~air[drops],2]
        if return_pan:
            from .wash_pan import CENTER, SLOPE, LIP, HALF_SLOT
            from .sink import steel_lens
            on_steel=steel[drops]
            vol=ml[drops][on_steel]
            rad=np.zeros(dc);height=np.zeros(dc)
            rad[on_steel]=steel_lens(vol)[0]
            height[on_steel]=vol*1.e-6/(self.cap_volume*rad[on_steel]**2)
            pts,normal=_wash.jet_drops(self.unit,self.cap,center,scale,rad,height,CENTER,SLOPE,LIP,HALF_SLOT)
        else:
            drop_points=center[:,None,:]+self.unit*scale[:,None,:]
            normals=self.unit/scale[:,None,:]
            if steel is not None and np.any(steel):
                from .sink import bed,steel_lens,COLLAR_SLOPE
                from .spec import DRAIN,FLANGE_R,BED_SLOPE
                on_steel=steel[drops];vol=ml[drops][on_steel]
                rad,_=steel_lens(vol)
                height=vol*1.e-6/(self.cap_volume*rad**2)
                xy=pos[drops][on_steel,None,:2]+rad[:,None,None]*self.cap[None,:,:2]
                delta=xy-DRAIN;r=np.linalg.norm(delta,axis=2)
                surface=bed(r)+height[:,None]*self.cap[:,2]
                grad=np.where(r>=FLANGE_R,BED_SLOPE,COLLAR_SLOPE)[:,:,None]*delta/np.maximum(1.e-12,r[:,:,None])
                drop_points[on_steel]=np.dstack((xy,surface))
                slope=2*(height/rad)[:,None,None]*self.cap[None,:,:2]
                roof=self.unit[:,2]>=0.
                n=np.dstack((slope-grad,np.ones_like(surface)))
                n[:,~roof,:2]=grad[:,~roof];n[:,~roof,2]=-1.
                normals[on_steel]=n
            pts=drop_points.reshape(-1,3)
            normals/=np.maximum(1.e-14,np.linalg.norm(normals,axis=2))[:,:,None]
            normal=normals.reshape(-1,3)
        front=pos[tubes];back=tail[tubes];delta=front-back
        length=np.linalg.norm(delta,axis=1);axis=delta/length[:,None]
        e=np.cross(axis,[1.,0.,0.]);bad=np.linalg.norm(e,axis=1)<.1;e[bad]=np.cross(axis[bad],[0.,1.,0.]);e/=np.linalg.norm(e,axis=1)[:,None]
        ring=np.cos(self.theta)[None,:,None]*e[:,None,:]+np.sin(self.theta)[None,:,None]*np.cross(axis,e)[:,None,:]
        ratio=np.ones(tc) if taper is None else taper[tubes]
        radius=np.sqrt(3*ml[tubes]*1e-6/(8*np.sin(pi/8)*length*(1+ratio+ratio**2)))
        off=radius[:,None,None]*ring
        tubes_xyz=np.concatenate((back[:,None,:]+off,front[:,None,:]+ratio[:,None,None]*off,back[:,None,:],front[:,None,:]),axis=1)
        self.points=np.vstack((pts,tubes_xyz.reshape(-1,3)),dtype='f')
        side=ring+((1-ratio)*radius/length)[:,None,None]*axis[:,None,:]
        side/=np.linalg.norm(side,axis=2)[:,:,None]
        normal=np.vstack((normal,np.concatenate((side,side,-axis[:,None,:],axis[:,None,:]),axis=1).reshape(-1,3)),dtype='f')
        joins=[]
        if tc>1:
            distance=np.linalg.norm(front[:,None,:]-back[None,:,:],axis=2)
            np.fill_diagonal(distance,np.inf)
            for first,second in np.argwhere((distance<.00005)&((axis@axis.T)>.995)):
                joins.append((int(first),int(second)))
        sizes=(dc,tc,tuple(joins))
        changed=sizes!=self.last_sizes
        if changed:
            count=dc*len(self.ball)
            if count>len(self.cached_spheres):
                size=max(dc,2*(len(self.cached_spheres)//len(self.ball)))
                self.cached_spheres=(self.ball[None,:,:]+np.arange(size,dtype='i')[:,None,None]*len(self.unit)).reshape(-1,3)
            sphere=self.cached_spheres[:count]
            tube=self.tube[None,:,:]+len(pts)+np.arange(tc,dtype='i')[:,None,None]*34
            keep=np.ones((tc,len(self.tube)),bool);collars=[];collar_owners=[]
            j=np.arange(16,dtype='i');k=(j+1)%16
            for first,second in joins:
                keep[first,48:64]=False;keep[second,32:48]=False
                a=len(pts)+first*34+16;b=len(pts)+second*34
                collars.extend((np.stack((a+j,a+k,b+k),1),np.stack((a+j,b+k,b+j),1)))
                collar_owners.extend([dc+first]*32)
            self.tri=np.vstack((sphere,tube[keep],*collars)).astype('i')
            self.face_owners=np.r_[np.repeat(np.arange(dc),len(self.ball)),
                                   np.broadcast_to(np.arange(dc,dc+tc)[:,None],keep.shape)[keep],
                                   collar_owners].astype('i')
            self.last_sizes=sizes
        # Each optical face maps to one exact droplet. Keep one value per
        # parcel and resolve that index for every actual sampled triangle.
        self.owner_temp=np.r_[temp[drops],temp[tubes]]
        self.owner_serial=np.r_[serial[drops],serial[tubes]]
        batch=[] if edits is None else edits
        if changed:
            batch.append((mesh.GetFaceVertexIndicesAttr(),Vt.IntArray.FromNumpy(self.tri.ravel())))
            batch.append((mesh.GetFaceVertexCountsAttr(),Vt.IntArray.FromNumpy(np.full(len(self.tri),3,'i'))))
        batch.append((mesh.GetPointsAttr(),Vt.Vec3fArray.FromNumpy(self.points)))
        batch.append((mesh.GetNormalsAttr(),Vt.Vec3fArray.FromNumpy(normal)))
        batch.append((mesh.GetExtentAttr(),[Gf.Vec3f(*xyz) for xyz in _wash.extent(self.points)]))
        if not self.active:
            batch.append((self.visible,U.Tokens.inherited))
            self.active=True
        if edits is None:
            with Sdf.ChangeBlock():
                for attribute,value in batch:attribute.Set(value)
        self.tree=None

    def sample(self,xyz):
        if not self.active or not len(self.tri):return None
        from . import _wash
        if self.tree is None:self.tree=_wash.OpticalIndex(self.points,self.tri,self.face_owners)
        face,dist=self.tree.query(xyz)
        owner=self.face_owners[face]
        return self.owner_temp[owner],self.owner_serial[owner],dist
