"""Independent geometry, mass census, and stable load readings."""
from spec import *
from scipy.spatial.transform import Rotation
from itertools import product
from shapely.geometry import MultiPoint,box as planar_box
from shapely.ops import unary_union

def thermal_raster(depth,body,surface,pose,temperature,cut,eye,world_to_camera,u,v):
    """Intersect each measured optical ray with the body's thermal-region plane."""
    valid=np.isfinite(depth)&(depth>0)
    thermal=np.zeros(depth.shape,dtype='<u2')
    thermal[valid&surface]=29515
    y,x=np.nonzero((body>=0)&valid)
    material=body[y,x]
    if len(material):
        q=pose[:,3:]
        up=np.column_stack((2*(q[:,0]*q[:,2]+q[:,1]*q[:,3]),
                            2*(q[:,1]*q[:,2]-q[:,0]*q[:,3]),
                            1.-2*(q[:,0]**2+q[:,1]**2)))
        camera_up=up@world_to_camera.T
        offset=np.einsum('ij,ij->i',eye-pose[:,:3],up)-cut
        slope=camera_up[material,0]*u[x]+camera_up[material,1]*v[y]+camera_up[material,2]
        high=offset[material]+depth[y,x]*slope>0.
        codes=np.rint((temperature+273.15)*100.).astype('<u2')
        thermal[y,x]=codes[material,high.astype(np.intp)]
    return thermal,material

class Geometry:
    def __init__(self,L,stage,cooked):
        from pxr import UsdGeom
        from scipy.spatial import ConvexHull
        self.L=L;self.path={k:0. for k in BOXES};self.start={};self.previous={};self.gain={}
        self.peak_intrusion=0.
        self.hulls={};self.surfaces={};self.surface_area={};self.volume={};self.thickness={}
        for k in FOOD:
            surface='/SteamedRice' if k in RICE else '/Buds' if k in CROWNS else '/Sprig'
            points=np.asarray(UsdGeom.Mesh.Get(stage,path(k)+surface).GetPointsAttr().Get())
            self.surfaces[k]=points
            hull=ConvexHull(points);self.hulls[k]=points[hull.vertices]
            self.surface_area[k]=float(hull.area);self.volume[k]=float(hull.volume)
            self.thickness[k]=float(np.ptp(points[:,2]))
        self.food_ids=np.array([L.index[k] for k in FOOD])
        counter=stage.GetPrimAtPath('/World/Servery/DiningTop_shape')
        bounds=UsdGeom.BBoxCache(0,['default']).ComputeWorldBound(counter).ComputeAlignedRange()
        self.counter_bounds=np.asarray([bounds.GetMin(),bounds.GetMax()])
        lo,hi=self.counter_bounds;self.counter_outline=planar_box(lo[0],lo[1],hi[0],hi[1])
        self.counter_name=str(counter.GetPath())
        self.stock_film=.00015
        self.stock_cache={};self.cooked_sectors={};self.cooked_envelopes={}
        for k in FOOD:
            sectors=[]
            for points in cooked[k]['vertices_m']:
                v=np.asarray(points);tri=ConvexHull(v).simplices
                edges=np.unique(np.sort(np.stack((tri,np.roll(tri,-1,axis=1)),axis=-1).reshape(-1,2),axis=1),axis=0)
                sectors.append((v,edges))
            self.cooked_sectors[k]=sectors
            cloud=np.vstack([v for v,_ in sectors])
            self.cooked_envelopes[k]=cloud[ConvexHull(cloud).vertices]
        self.cached_tick=-1;self.census={};self.headroom={};self.floor_gap={};self.clearance={}
        self.bases=np.empty((len(NAMES)+1,3,3));self.bases[-1]=np.eye(3)
        self.rim_corners=np.array([[x*.075,y*.075,-.001] for x,y in product((-1,1),repeat=2)])
        self.inner_planes={};self.bottom_outline={}
        for box in BOXES:
            wall=UsdGeom.Mesh.Get(stage,path(box)+'/Wall')
            rings=np.asarray(wall.GetPointsAttr().Get(),dtype=float).reshape(-1,36,3)
            bottom,rim=rings[-1],rings[-2]
            edges=np.roll(bottom,-1,axis=0)-bottom
            normals=np.cross(edges,rim-bottom);normals/=np.linalg.norm(normals,axis=1)[:,None]
            normals[np.einsum('ij,ij->i',-bottom,normals)<0.]*=-1.
            self.inner_planes[box]=(normals,abs(normals),np.einsum('ij,ij->i',normals,bottom))
            inward=normals[:,:2].copy();inward/=np.linalg.norm(inward,axis=1)[:,None]
            self.bottom_outline[box]=(inward,np.einsum('ij,ij->i',inward,bottom[:,:2]))
        self.drawn_contacts={}
        self.lid_bottom={}
        for lid in LIDS:
            plate=stage.GetPrimAtPath(path(lid)+'/Plate')
            self.lid_bottom[lid]=(plate.GetAttribute('xformOp:translate').Get()[2]
                                  -.5*plate.GetAttribute('xformOp:scale').Get()[2])
        from region import Inventory
        self.inventory=Inventory(self,FOOD,BOXES)

    @property
    def frames(self):
        L=self.L
        if self.cached_tick!=L.n:
            self.bases[:-1]=Rotation.from_quat(L.pose[:,3:]).as_matrix()
            self.census.clear();self.headroom.clear();self.floor_gap.clear();self.clearance.clear()
            self.cached_tick=L.n
        return self.bases
    def local(self,k,objects):
        L=self.L
        return (np.array([L.xyz(v) for v in objects])-L.xyz(k))@self.frames[L.index[k]]
    def stock_patch(self,k,pose=None):
        """Current wet footprint on the original low counter, in square metres."""
        if pose is None:pose=self.L.pose[self.L.index[k]]
        cached=self.stock_cache.get(k)
        if cached is not None and cached[0].tobytes()==pose.tobytes():return cached[1]
        lo,hi=self.counter_bounds;top=hi[2]
        rot=Rotation.from_quat(pose[3:]).as_matrix();polygons=[];lowest=np.inf
        if pose[2]+(self.cooked_envelopes[k]@rot[2]).min()>top+self.stock_film:
            self.stock_cache[k]=(pose.copy(),None)
            return None
        for vertices,edges in self.cooked_sectors[k]:
            world=vertices@rot.T+pose[:3];z=world[:,2]-(top+self.stock_film)
            lowest=min(lowest,world[:,2].min())
            if z.min()>0.:continue
            a,b=edges.T;cross=(z[a]<0)!=(z[b]<0)
            a,b=a[cross],b[cross]
            cuts=world[a,:2]+(world[b,:2]-world[a,:2])*(z[a]/(z[a]-z[b]))[:,None]
            xy=np.vstack((world[z<=0,:2],cuts))
            if len(xy)>=3:polygons.append(MultiPoint(xy).convex_hull)
        patch=None
        if polygons:
            footprint=unary_union(polygons).intersection(self.counter_outline)
            if footprint.area>0.:
                center=footprint.centroid
                point=rot.T@(np.array([center.x,center.y,top])-pose[:3])
                patch=(point,rot[2].copy(),max(0.,top-lowest),float(footprint.area))
        self.stock_cache[k]=(pose.copy(),patch)
        return patch
    def inside(self,box):
        L=self.L
        frames=self.frames
        if box not in self.census:
            bounds=self.inventory.measure(L.pose,frames,L.index[box])
            indices=np.flatnonzero(bounds[:,0])
            ids=[FOOD[n] for n in indices]
            gaps={FOOD[n]:float(bounds[n,0]-.004) for n in indices}
            top=float(bounds[:,1].max())
            self.census[box]=ids;self.floor_gap[box]=gaps
            self.headroom[box]=1000*(.051-top) if ids else None
        return self.census[box].copy()
    def fits_walls(self,box,points,minimum):
        normals,absolute,offset=self.inner_planes[box]
        lo=points.min(axis=0);hi=points.max(axis=0)
        bounds=normals@((lo+hi)*.5)-absolute@((hi-lo)*.5)-offset
        near=bounds<minimum
        return not near.any() or np.all(points@normals[near].T-offset[near]>=minimum)
    def release_target(self,item,box,target):
        """Select a nearby landing cell using the held surfaces and both pad sweeps."""
        L=self.L
        occupants=set(self.inside(box)).difference(L.parts(item))
        if not occupants:return target
        frames=self.frames;basis=frames[L.index[box]]
        angles=np.arange(12)*np.pi/12
        axes=np.column_stack((np.cos(angles),np.sin(angles)))
        def outline(name,points,origin):
            rotation=frames[L.index[name]]
            return ((points@rotation.T+L.xyz(name)-origin)@basis)[:,:2]
        def intervals(points):
            projected=points@axes.T
            return projected.min(0),projected.max(0)
        held=[outline(n,self.hulls[n],L.xyz(item)) for n in L.parts(item)]
        padding=np.array(list(product((-.002,.002),(-.011,.011),(-.011,.011))))
        midpoint=.5*(L.xyz(JAWS[0])+L.xyz(JAWS[1]))
        release_width=(.0215 if item in RICE else .0145)+.008
        for sign,n in zip((-1.,1.),JAWS):
            pad=outline(n,padding,L.xyz(item))
            open_center=midpoint+[sign*release_width,0.,.002]
            travel=(open_center-L.xyz(n))@basis
            held.append(np.vstack((pad,pad+travel[:2])))

        moving=[intervals(points) for points in held]
        residents=[intervals(outline(n,self.hulls[n],L.xyz(box))) for n in occupants]
        envelope=np.concatenate(held)
        nominal=(target-L.xyz(box))@basis
        shifts=np.array(list(product((0.,-.007,.007,-.014,.014),repeat=2)))
        candidates=nominal[:2]+shifts
        inward,bottom=self.bottom_outline[box]
        wall=((envelope@inward.T).min(axis=0)+candidates@inward.T-bottom).min(axis=1)
        offset=(candidates@axes.T)[:,None,None,:]
        lo,hi=np.asarray(moving).transpose(1,0,2)
        left,right=np.asarray(residents).transpose(1,0,2)
        gap=np.maximum(lo[:,None]+offset-right, left-hi[:,None]-offset).max(axis=-1)
        clearance=np.minimum(wall,gap.min(axis=(1,2)))
        if clearance[0]>=.003:return target
        score=np.minimum(.004,clearance)-.16*np.linalg.norm(shifts,axis=1)
        score[wall<.002]=-np.inf
        if not np.isfinite(score).any():return target
        best=candidates[np.argmax(score)]
        return L.xyz(box)+basis@np.array([*best,nominal[2]])
    def clear_drop(self,item,box):
        L=self.L
        frames=self.frames;basis=frames[L.index[box]]
        bottom=np.inf
        for name in L.parts(item):
            rot=frames[L.index[name]]
            local=self.hulls[name]@(rot.T@basis)+(L.xyz(name)-L.xyz(box))@basis
            if not self.fits_walls(box,local,.003):return False
            bottom=min(bottom,local[:,2].min())
        return .003<=bottom<=.024
    def food_lid_clearance(self,i,deformed=False):
        L=self.L;box=BOXES[i];lid=LIDS[i]
        if L.latches.get(lid)!=box:return None
        occupants=self.inside(box)
        if not occupants:return None
        if box not in self.clearance:
            up=self.frames[L.index[lid]][:,2]
            rest_top=-np.inf;deformed_top=-np.inf
            for k in occupants:
                axis=self.frames[L.index[k]].T@up
                origin=(L.xyz(k)-L.xyz(lid))@up
                top=(self.hulls[k]@axis).max()+origin
                fields=(L.contacts_local.get(k,{}),self.drawn_contacts.get(k,{}))
                # Only positive displacement along the lid normal can reduce
                # the gap. Each measured Gaussian contact weight is in [0,1].
                rise=max(sum(max(0.,float(n@axis)*d) for _,n,d in field.values()) for field in fields)
                ceiling=top+rise
                if ceiling>=self.lid_bottom[lid]:
                    vertices=self.surfaces[k];rest=vertices@axis+origin
                    radius=.0085 if k in RICE else .0055
                    ceiling=-np.inf
                    for field in fields:
                        heights=rest.copy()
                        for point,normal,depth in field.values():
                            diff=vertices-point
                            weight=np.exp(-np.einsum('ij,ij->i',diff,diff)/(2.*radius**2))
                            heights+=weight*(normal@axis)*depth
                        ceiling=max(ceiling,heights.max())
                rest_top=max(rest_top,top);deformed_top=max(deformed_top,ceiling)
            self.clearance[box]=(1000.*float(self.lid_bottom[lid]-rest_top),
                                 1000.*float(self.lid_bottom[lid]-deformed_top))
        return self.clearance[box][int(deformed)]
    def lid_gap(self,i):
        L=self.L;b=BOXES[i];lid=LIDS[i];frames=self.frames
        top=self.rim_corners@frames[L.index[lid]].T+L.xyz(lid)
        height=(top-L.xyz(b))@frames[L.index[b]][:,2]
        return float(np.max(abs(height-.051)))*1000
    def advance(self,carry):
        L=self.L
        for k in BOXES:
            p=L.xyz(k)
            if carry:
                if k not in self.start:self.start[k]=p.copy();self.gain[k]=0.
                self.path[k]+=np.linalg.norm(p-self.previous.get(k,p))
                self.gain[k]=max(self.gain[k],p[2]-self.start[k][2])
            self.previous[k]=p.copy()
        for pair,v in L.groups.items():
            if 'Pillar' in pair:self.peak_intrusion=max(self.peak_intrusion,-1000*v[3])
    def snapshot(self):
        L=self.L
        occupants={k:self.inside(k) for k in BOXES}
        masses={k:sum(L.masses[n] for n in v)*1000 for k,v in occupants.items()}
        ticket_offsets=[np.linalg.norm(self.local(lid,[t])[0]-[0,0,.006])*1000 for lid,t in zip(LIDS,TAGS)]
        return dict(occupants=occupants,mass_g=masses,rice_g=sum(L.masses[k]*1000 for k in RICE),
            floret_count={k:sum(n in FLORETS and n not in L.meter.breaks and ("Crown"+n[-2:]) in v for n in v) for k,v in occupants.items()},
            detached_buds=sorted(L.meter.breaks),lid_to_contents_mm=dict(self.headroom),
            measured_food_to_lid_mm=[self.food_lid_clearance(i) for i in range(3)],
            deformed_food_to_lid_lower_bound_mm=[self.food_lid_clearance(i,True) for i in range(3)],
            min_rice_g=min(sum(L.masses[n]*1000 for n in v if n in RICE) for v in occupants.values()),
            lid_gap_mm=[self.lid_gap(i) for i in range(3)],ticket_offset_mm=ticket_offsets,
            bay_error_mm=[np.linalg.norm(L.xyz(k)[:2]-b)*1000 for k,b in zip(BOXES,BAYS)],
            path_mm={k:v*1000 for k,v in self.path.items()},height_gain_mm={k:v*1000 for k,v in self.gain.items()},
            pillar_penetration_mm=self.peak_intrusion,load_readings_g=dict(L.net),empty_readings_g=dict(L.tares),
            latch_pairs=dict(L.latches),clip_contacts=dict(L.clip_witness),paper_bond_seats=dict(L.paper_seats))
