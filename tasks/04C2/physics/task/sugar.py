"""Finite volumes of deposited icing sugar. Positions are in the kitchen frame."""
from math import pi, sqrt
import numpy as np

PITCH=.00145
RADIUS=PITCH/sqrt(3.)
AREA=1.5*sqrt(3.)*RADIUS**2
DENSITY=540.
VERTICES_PER_CELL=14
CP=1250.

def sites_on_screen(xy):
    row=np.rint(xy[:,1]/(PITCH*sqrt(3.)/2)).astype('i4')
    col=np.rint(xy[:,0]/PITCH-.5*(row%2)).astype('i4')
    return np.column_stack((col,row)),np.column_stack(((col+.5*(row%2))*PITCH,row*(PITCH*sqrt(3.)/2)))

ROW_SPACING=PITCH*sqrt(3.)/2.

def landing_cloud(p):
    # Integrate a fine airborne parcel over the struck surface. The width
    # is the estimated scatter from the small hand sieve.
    sigma=.0048
    reach=2.7*sigma
    row0=int(np.floor((p[1]-reach)/ROW_SPACING))
    row1=int(np.ceil((p[1]+reach)/ROW_SPACING))
    col0=int(np.floor((p[0]-reach)/PITCH-.5))
    col1=int(np.ceil((p[0]+reach)/PITCH))
    col,row=np.meshgrid(np.arange(col0,col1+1,dtype='i4'),np.arange(row0,row1+1,dtype='i4'))
    x=(col+.5*(row%2))*PITCH
    y=row*ROW_SPACING
    d2=(x-p[0])**2+(y-p[1])**2
    inside=d2<reach**2
    w=np.exp(-.5*d2[inside]/sigma**2)
    return np.column_stack((col[inside],row[inside])),np.column_stack((x[inside],y[inside])),w/w.sum()

class Layer:
    def __init__(self):
        self.exchange=None
        self.site_indices={}
        self.charts={}
        self.count=0
        self.capacity=0
        self.points=np.empty((0,3))
        self.sites=np.empty(0,'i2')
        self.fields=np.empty((0,7))
        self.neighbours=np.empty((0,6),'i4')
        self.mass=np.empty(0)
        self.temp=np.empty(0)
    def reserve(self,n):
        if n<=self.capacity:return
        self.capacity=max(n,512,2*self.capacity)
        for name in ('points','sites','fields','mass','temp','neighbours'):
            old=getattr(self,name)
            out=np.empty((self.capacity,*old.shape[1:]),old.dtype)
            out[:self.count]=old[:self.count]
            setattr(self,name,out)
    def receiving_triangles(self,portion,cells,xy):
        from .cake_fields import crust_coordinates
        signature=(*portion.p[:2],portion.radius,portion.face)
        entry=self.charts.get(portion.id)
        if entry is None or entry[0]!=signature:
            # Only material coordinates are reusable. Height, temperature,
            # current support and the uppermost receiving surface stay live.
            reach=1.15*portion.radius+3*PITCH
            origin=np.floor((portion.p[:2]-reach)/[PITCH,ROW_SPACING]).astype('i4')-2
            upper=np.ceil((portion.p[:2]+reach)/[PITCH,ROW_SPACING]).astype('i4')+2
            nx,ny=upper-origin+1
            entry=(signature,origin,np.full((ny,nx),-1,'i1'),np.empty((ny,nx,7)))
            self.charts[portion.id]=entry
        _,origin,status,chart=entry
        col,row=(cells-origin).T
        missing=status[row,col]<0
        if missing.any():
            inside,field=crust_coordinates(portion,xy[missing])
            rr,cc=row[missing],col[missing]
            status[rr,cc]=inside
            chart[rr,cc]=field
        return status[row,col].astype(bool),chart[row,col]
    def site_grid(self,site,cells):
        # Each receiver owns its own address map. Keep a one-cell halo so
        # neighbour reads are valid even at a newly occupied boundary.
        low=cells.min(axis=0)-1
        high=cells.max(axis=0)+2
        lookup=self.site_indices.get(site)
        if lookup is not None:
            origin,grid=lookup
            end=origin+grid.shape[::-1]
            if (low>=origin).all() and (high<=end).all():return lookup
            low=np.minimum(low,origin)
            high=np.maximum(high,end)
        origin=(low//32)*32
        upper=((high+31)//32)*32
        nx,ny=upper-origin
        grid=np.full((ny,nx),-1,'i4')
        if lookup is not None:
            old_origin,old=lookup
            x,y=old_origin-origin
            grid[y:y+old.shape[0],x:x+old.shape[1]]=old
        self.site_indices[site]=origin,grid
        return origin,grid

    def settle_cloud(self,cells,points,sites,fields,amounts,T):
        # A parcel contributes once per hexagon. Assign new volume IDs in
        # arrival order so neighbours and per-material heat retain identity.
        if not len(cells):return
        ids=np.empty(len(cells),'i4')
        batches=[]
        for site in np.unique(sites):
            rows=np.flatnonzero(sites==site)
            origin,grid=self.site_grid(int(site),cells[rows])
            x,y=(cells[rows]-origin).T
            ids[rows]=grid[y,x]
            batches.append((rows,x,y,grid))
        new=ids<0
        dst=ids[~new]
        incoming=amounts[~new]
        self.mass[dst]+=incoming
        self.temp[dst]+=(T-self.temp[dst])*(incoming/self.mass[dst])
        if not new.any():return
        end=self.count+int(new.sum())
        self.reserve(end)
        ids[new]=np.arange(self.count,end,dtype='i4')
        insert=slice(self.count,end)
        self.points[insert]=points[new]
        self.sites[insert]=sites[new]
        self.fields[insert]=fields[new]
        self.mass[insert]=amounts[new]
        self.temp[insert]=T
        self.neighbours[insert]=-1
        self.count=end
        for rows,x,y,grid in batches:
            fresh=new[rows]
            if not fresh.any():continue
            members=ids[rows[fresh]]
            a,b=x[fresh],y[fresh]
            grid[b,a]=members
            odd=cells[rows[fresh],1]%2
            for side,(dx,dy) in enumerate(((1,0),(odd,1),(odd-1,1),(-1,0),(odd-1,-1),(odd,-1))):
                adjacent=grid[b+dy,a+dx]
                hit=adjacent>=0
                self.neighbours[members,side]=adjacent
                self.neighbours[adjacent[hit],(side+3)%6]=members[hit]

    def settle(self,cell,xy,site,fields,kg,T):
        self.settle_cloud(np.asarray(cell,dtype='i4').reshape(1,2),np.asarray(xy).reshape(1,3),
                          np.asarray([site]),np.asarray(fields).reshape(1,7),np.asarray([kg]),T)
    def contact(self,s,h):
        n=self.count
        if not n:return
        if self.exchange is not None:
            self.exchange(self,s,h)
            return
        groups=self.sites[:n]
        T=self.temp[:n]
        mass=self.mass[:n]
        cap=CP*mass
        receiver=np.where(groups==-2,21.,s.plate)
        portions=[]
        for r in s.rounds:
            member=np.flatnonzero(groups==r.id)
            if not len(member):continue
            edge=self.fields[member,3]
            layer=2*(1-r.face)
            centre,rim=r.temp[:,layer]
            receiver[member]=centre+(rim-centre)*edge
            bite=np.zeros(len(member),bool)
            if s.bite and s.bite.parent is r:
                bite=self.fields[member,4]>.38
                receiver[member[bite]]+=s.bite.temp-r.temp[0,1]
            portions.append((r,member,layer,edge,bite))
        g,air=110.*AREA,9.*AREA
        equilibrium=(g*receiver+air*21.)/(g+air)
        dT=(equilibrium-T)*(-np.expm1(-(g+air)*h/cap))
        heat=g*(receiver-equilibrium)*h+g/(g+air)*cap*dT
        T+=dT
        s.plate-=heat[groups==-1].sum()/495.
        for r,member,layer,edge,bite in portions:
            if bite.any():s.bite.temp-=heat[member[bite]].sum()/((s.bite.mass-s.bite_icing)*3470.)
            active=~bite
            powers=heat[member[active]]
            rim=edge[active]
            skin=r.m*3470.*.13
            r.temp[0,layer]-=powers@(1.-rim)/(.78*skin)
            r.temp[1,layer]-=powers@rim/(.22*skin)
    def state(self):
        if not self.count:return {}
        m=self.mass[:self.count];T=self.temp[:self.count]
        return dict(cells=self.count,kg=float(m.sum()),min_C=float(T.min()),max_C=float(T.max()),
                    peak_depth_m=float(m.max()/(DENSITY*AREA)))

class PowderExchange:
    def __init__(self,library):
        import ctypes as ct
        self.advance=ct.CDLL(str(library)).icing_exchange
        self.advance.argtypes=[ct.c_int,ct.c_double,ct.c_double]+[ct.c_void_p]*5+[ct.c_double]+[ct.c_void_p]*3
        self.advance.restype=ct.c_double
        self.prior=np.empty(0)
        self.factor=np.empty(0)
        self.dt=None
    def __call__(self,bed,s,h):
        if len(self.prior)<bed.count:
            self.prior=np.full(bed.capacity,-1.)
            self.factor=np.empty(bed.capacity)
        elif self.dt!=h:self.prior.fill(-1.)
        self.dt=h
        n=len(s.rounds)
        boundary=np.zeros((n,4))
        exchanged=np.zeros((n,3))
        for r in s.rounds:
            boundary[r.id,:2]=r.temp[:,2*(1-r.face)]
            if s.bite and s.bite.parent is r:
                boundary[r.id,2:]=1.,s.bite.temp-r.temp[0,1]
        plate_heat=self.advance(bed.count,h,AREA,bed.mass.ctypes.data,bed.temp.ctypes.data,
            bed.sites.ctypes.data,bed.fields.ctypes.data,boundary.ctypes.data,s.plate,
            exchanged.ctypes.data,self.prior.ctypes.data,self.factor.ctypes.data)
        s.plate-=plate_heat/495.
        for r,heat in zip(s.rounds,exchanged):
            layer=2*(1-r.face)
            skin=r.m*3470.*.13
            r.temp[0,layer]-=heat[0]/(.78*skin)
            r.temp[1,layer]-=heat[1]/(.22*skin)
            if s.bite and s.bite.parent is r:s.bite.temp-=heat[2]/((s.bite.mass-s.bite_icing)*3470.)

class CrystalMesh:
    def __init__(self,library):
        import ctypes as ct
        self.library=ct.CDLL(str(library))
        self.pack=self.library.sugar_vertices
        self.pack.argtypes=[ct.c_int,ct.c_double]+[ct.c_void_p]*9
        self.pack.restype=None
        self.place=self.library.icing_receivers
        self.place.argtypes=[ct.c_int]+[ct.c_void_p]*5+[ct.c_int,ct.c_double]+[ct.c_void_p]*4
        self.transfer=np.empty((0,8),dtype='f8')
        self.place.restype=None
    def receivers(self,s):
        bed=s.sugar_layer
        boundary=np.empty((len(s.rounds),10))
        for r in s.rounds:
            face=1-r.face
            boundary[r.id]=(*r.p,r.thickness,r.bend,r.set[0,1],*r.set[:,2*face],*r.brown[:,face])
        cut=s.bite.parent.id if s.bite else -1
        displacement=s.bite.p-s.bite.parent.p if s.bite else np.zeros(3)
        points=np.empty((bed.count,3))
        colour=np.empty((bed.count,3),'f4')
        split=np.empty(bed.count,'u1')
        if len(self.transfer)<bed.count:
            self.transfer=np.full((max(2*len(self.transfer),bed.count),8),np.nan,dtype='f8')
        self.place(bed.count,bed.points.ctypes.data,bed.sites.ctypes.data,bed.fields.ctypes.data,
                   bed.mass.ctypes.data,boundary.ctypes.data,cut,DENSITY*AREA*.00027,
                   points.ctypes.data,colour.ctypes.data,split.ctypes.data,self.transfer.ctypes.data)
        return points,colour,split,displacement
    def vertices(self,crystal,points,bed,colour,split,displacement):
        n=bed.count
        vertices=np.empty((n*VERTICES_PER_CELL,10),'f4')
        self.pack(n,DENSITY*AREA,crystal.ctypes.data,points.ctypes.data,bed.mass.ctypes.data,
                  bed.temp.ctypes.data,bed.neighbours.ctypes.data,colour.ctypes.data,
                  split.ctypes.data,displacement.ctypes.data,vertices.ctypes.data)
        return vertices

def crystal_template():
    phi=np.arange(6)*pi/3.+pi/6.
    xy=np.vstack((RADIUS*np.column_stack((np.cos(phi),np.sin(phi))),[0.,0.]))
    return np.ascontiguousarray(np.vstack((xy,xy)))

def topology(neighbours,split):
    n=len(neighbours)
    base=VERTICES_PER_CELL*np.arange(n,dtype='i4')
    triangles=[]
    for j in range(6):
        k=(j+1)%6
        triangles.append(base[:,None]+[6,k,j])
        triangles.append(base[:,None]+[13,7+j,7+k])
        # Edge from corner j to k faces the next neighbour.
        mate=neighbours[:,k]
        open_edge=(mate<0)|(split[np.maximum(mate,0)]!=split)
        edge=base[open_edge,None]
        triangles.extend((edge+[j,k,7+j],edge+[k,7+k,7+j]))
    return np.ascontiguousarray(np.concatenate(triangles),dtype='i4')

def vertices_reference(crystal,points,bed,colour,split,displacement):
    n=bed.count
    cells=np.empty((n,VERTICES_PER_CELL,10),'f4')
    cells[:,:,:2]=points[:,None,:2]+crystal[None,:,:]
    heights=bed.mass[:n]/(DENSITY*AREA)
    neighbours=bed.neighbours[:n]
    corners=np.zeros((n,6))
    for j in range(6):
        a,b=neighbours[:,j],neighbours[:,(j+1)%6]
        ia,ib=np.maximum(a,0),np.maximum(b,0)
        use_a=a>=0
        use_b=b>=0
        below=(points[:,2]+np.where(use_a,points[ia,2],0.)+np.where(use_b,points[ib,2],0.))/(1.+use_a+use_b)
        corners[:,j]=np.where(use_a&use_b,np.minimum(heights,np.minimum(heights[ia],heights[ib])),0.)
        cells[:,j,2]=below
        cells[:,7+j,2]=below+corners[:,j]
    cells[:,6,2]=points[:,2]
    cells[:,13,2]=points[:,2]+3.*heights-corners.sum(axis=1)/3.
    # Move the split material only after calculating its own material shape.
    # The material has already been rounded into its immutable float32 vertices.
    cells[split.astype(bool),:,:3]+=displacement.astype('f4')
    cells[:,:,3:6]=colour[:,None,:]
    cells[:,:,6]=bed.temp[:n,None]
    cells[:,:,7:]=(.81,0.,1.)
    return cells.reshape(-1,10)
