"""Persistent samples in local columns of the folded bed. All lengths in metres."""
import numpy as np
from collections import defaultdict
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter, map_coordinates
from . import support
from .thermometry import library

def column_beads(view,k,n,p,r,yaw,c,T,N=7,M=5):
    from .shapes import Surface
    from .fast import unit
    if k!='grain':return Surface.beads(view,k,n,p,r,yaw,c,T,N,M)
    assert (N,M)==(6,5)
    points=view.s.partition_buf
    if points is None or points.shape!=(len(p),M,N,3):
        points=np.empty((len(p),M,N,3),'d')
    view.s.partition_buf=None  # transfer sole ownership to the columns
    args=[np.ascontiguousarray(x,'d') for x in (p,r,np.cos(yaw),np.sin(yaw),unit())]
    library().column_grains(len(p),*(x.ctypes.data for x in (*args,points)))
    # Contact partitioning needs only the local surface and one tint per
    # kernel. Do not allocate faces, a full RGB buffer or thermal lookups here.
    # Columns.render expands the tint in the original vertex order.
    if n not in view.ids:
        view.ids[n]=len(view.names)
        view.names.append(n)
    view.buff[k].append((points,None,c,None,[view.ids[n]]))

def floor(x,y):
    return np.interp(np.hypot(x,y),[0,.096,.118,.135,.15],[0,.0004,.004,.014,.028])

class Columns:
    step=.002
    mid=80
    def __init__(self,s,centers):
        from .shapes import Surface
        # Partition precisely the surfaces in the pan at the end of folding.
        # Do not resample from vessel mass at pickup, in flight or on arrival.
        self.xy=centers
        self.names=['R'+str(i) for i in range(len(centers))]
        self.tree=cKDTree(centers)
        self.surface=[]
        self.parts=[]
        m=s.mass['rice']
        self.height=s.height('rice')
        self.volume=np.pi*.110**2*self.height
        self.phase=s.heat.mixed*1.1
        class ColumnSurface(Surface):
            beads=column_beads
        layer=ColumnSurface.__new__(ColumnSurface)
        layer.s=s
        layer.buff=defaultdict(list)
        layer.names=['unknown']
        layer.ids={}
        layer.tipping=None
        layer.layer('rice',np.zeros(3),s.stations['rice'][3],m)
        per={'long_grain_rice_rice':(5,6),'onion':(6,9),'parsley':(10,9),'fresh_coriander':(10,9)}
        for mat,buff in layer.buff.items():
            for p,f,c,t,ids in buff:
                label=layer.names[ids[0]]
                if label not in per:continue
                rows,cols=per[label]
                v=p.reshape(-1,rows*cols,3)
                # The ellipse poles are symmetric, unlike its duplicated seam.
                v=np.ascontiguousarray(v,'d')
                cent=np.empty((len(v),3),'d')
                radii=np.empty(len(v),'d')
                low=np.empty_like(radii)
                library().footprint(len(v),rows*cols,*(x.ctypes.data for x in (v,cent,radii,low)))
                ix=self.tree.query(cent[:,:2])[1]
                colors=c if mat=='grain' else c.reshape(v.shape)
                self.surface.append((mat,label,rows,cols,v,colors,ix,cent))
                self.parts.append((ix,cent[:,:2],radii))
                if mat=='grain':
                    self.count=np.bincount(ix,minlength=len(centers))
                    self.owners=ix
                    # Stratify the basal layer after stirring. Each column
                    # has a real floor sample. Preserve every kernel and XY.
                    order=np.lexsort((low,ix))
                    basal=order[np.r_[True,np.diff(ix[order])!=0]]
                    rise=np.maximum(.00052-low,0.)
                    rise[basal]=.00052-low[basal]
                    v[:,:,2]+=rise[:,None]
                    cent[:,2]+=rise
                    self.low=low+rise
        assert len(self.surface)==4 and self.count.min()>0
        self.share=self.count/self.count.sum()
        self.source_top=support.bed(s,'rice',*centers.T)
        self.landed=self.removed=0
        self.grid=np.zeros((161,161))
        self.mask=np.ones(len(centers),bool)
        self.norm=self.scatter(centers,self.share,.004)
        self.left=(self.norm>0).astype(float)
    def scatter(self,xy,v,sigma):
        a=np.zeros_like(self.grid)
        idx=np.rint(xy/self.step).astype(int)+self.mid
        np.add.at(a,tuple(idx.T),v)
        return gaussian_filter(a,sigma/self.step,mode='constant',truncate=2.8)
    def heights(self,k,x,y):
        x,y=np.broadcast_arrays(x,y)
        grid=self.grid if k=='dish' else self.left
        u=np.array([x.ravel(),y.ravel()])/self.step+self.mid
        th=map_coordinates(grid,u,order=1,mode='constant').reshape(x.shape)
        if k=='dish':return floor(x,y)+th
        return th
    def remove(self,s,batch):
        i=[int(n[1:]) for n in batch if n[0]=='R']
        if not i:return
        assert self.mask[i].all()
        self.removed+=1
        self.mask[i]=False
        self.left=self.scatter(self.xy,self.share*self.mask,.004)
        self.left=np.divide(self.left,self.norm,out=np.zeros_like(self.left),where=self.norm>0)
    def land(self,s,ids):
        if not ids:return
        i=[int(n[1:]) for n in ids]
        dest=np.array([s.pos[n][:2] for n in ids])
        # A compact pressure footprint per local deposit. No change beyond
        # the kernel on this impact, even when another scoop is on its way.
        self.landed+=1
        self.grid+=self.scatter(dest,self.share[i],.009)*self.volume/self.step**2
    def plan(self,s,r,ring):
        # Aperture test against the same kernels as the renderer, including
        # their finite radii. Evaluate the conservative in-plane envelopes once.
        extent=cdist(self.xy,ring)
        for (_,_,_,_,_,_,ix,cent),(_,_,rad) in zip(self.surface,self.parts):
            ids=np.ascontiguousarray(ix,'int64')
            library().reach(len(ids),len(ring),*(a.ctypes.data for a in (ids,cent,rad,ring,extent)))
        self.reach=extent<r-.0002
        assert self.reach.any(1).all(),np.where(~self.reach.any(1))[0]
    def verify(self,s,batch,r):
        ids=np.array([int(n[1:]) for n in batch if n[0]=='R'],int)
        if not len(ids):return {}
        pick=np.zeros(len(self.xy),bool)
        pick[ids]=True
        # Use actual relative transform after jaw closure, independent of plan.
        p=s.hand-s.center('rice')
        far=0.
        for ix,xy,rad in self.parts:
            keep=pick[ix]
            if keep.any():far=max(far,float((np.linalg.norm(xy[keep]-p[:2],axis=1)+rad[keep]).max()))
        base=self.low[pick[self.owners]].min()-p[2]
        top=self.source_top[ids].min()-p[2]
        assert far<=r and .00029<p[2]<.0007 and top>0 and abs(base-.00017)<.0003,(far,p,top,base)
        return dict(columns=ids,kernels=self.count[ids].sum(),outer_m=far,inside_margin_m=r-far,
                    floor_m=p[2],lowest_kernel_m=base,minimum_bed_above_jaws_m=top)
    def render(self,view,k,o):
        from .shapes import many,grid
        s=view.s
        use=np.zeros(len(self.xy),bool)
        centers=np.zeros((len(self.xy),3))
        for key in s.on[k]:
            if key[0]!='R':continue
            idx=int(key[1:])
            use[idx]=True
            centers[idx]=s.pos[key]
        if not use.any():return
        h=s.heat
        heat=h.service if k=='dish' else h.bed
        for mat,label,rows,cols,v,c,ix,cent in self.surface:
            sel=use[ix]
            n=int(sel.sum())
            if not n:continue
            owner=ix[sel]
            # At the first partition the complete grain column normally
            # remains at its own centre. No scatter or full-size copy then.
            local=(k=='rice' and n==len(ix) and np.array_equal(centers[use,:2],self.xy[use])
                   and not np.any(centers[use,2]) and not np.any(o))
            if local:p=v
            else:
                p=v[sel]
                p[:,:,:2]+=(centers[owner,:2]-self.xy[owner])[:,None,:]
            if k=='dish':
                # Compact against local support, preserving sample identity,
                # in-column order, horizontal position and original anatomy.
                # Measure translated vertices, including their actual low
                # points, without strided min/max scans or a second mesh.
                mid=np.empty((n,3),'d')
                low=np.empty(n,'d')
                radii=np.empty_like(low)
                library().footprint(n,rows*cols,*(a.ctypes.data for a in (p,mid,radii,low)))
                x,y=mid[:,:2].T
                bottom=floor(x,y)
                top=self.heights(k,x,y)
                frac=np.clip(cent[sel,2]/self.source_top[owner],0,1)
                z=bottom+(top-bottom)*frac
                if mat=='leaf':z=top+.0003
                dz=np.maximum(z-cent[sel,2],bottom-low+.00004)
                p[:,:,2]+=dz[:,None]
            elif not local:
                p[:,:,2]+=centers[owner,2,None]
            temp=heat if k=='dish' else h.core+(heat-h.core)*np.clip(cent[sel,2,None]/self.height,0,1)
            # Boolean selection above already owns a private vertex buffer.
            if np.any(o):p+=o
            tint=c if n==len(ix) else c[sel]
            if mat=='grain':
                tint=np.repeat(np.clip(tint.astype('f'),0.,1.),rows*cols,axis=0).reshape(p.shape)
            view.add(mat,label.removesuffix('_rice')+'_'+k,p,tint,temp,many(rows,cols,n))
        if k in ('rice','dish'):
            # Triangulate only occupied patches. Vacated cells expose the pan.
            axis=np.linspace(-.145,.145,129)
            x,y=np.meshgrid(axis,axis)
            z=support.bed(s,k,x,y)-.0037
            bottom=floor(x,y) if k=='dish' else 0.
            visible=(z>bottom)&(np.hypot(x,y)<(.134 if k=='dish' else .110))
            f=grid(*x.shape)
            f=f[visible.ravel()[f].all(1)]
            if len(f):
                points=np.stack([x,y,np.maximum(bottom,z)],2)
                color=np.array([.953,.476,.039])*(.62+.12*np.sin(x*946)*np.cos(y*1306))[:,:,None]
                view.add('grain','rice_interior_'+k,points+o,color,heat,f)
