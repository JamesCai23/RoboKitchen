"""Pick supported worktop positions from the immutable USD and composed scene."""
import numpy as np

def find(stage,key,prep,serve,n,board=None):
    from robokitchen.english.scene_detail import scan
    surfaces,obstacles,polygons=scan(stage,key[:2])
    if key[:2]=='09':
        # The prep line is 0.915 m high. The island's own butcher block
        # has a distinct top plane at 0.933 m and a recessed sink cutout.
        from pxr import UsdGeom as G,Usd
        top=stage.GetPrimAtPath('/World/Servery/ButcherBlock1_shape')
        box=G.BBoxCache(Usd.TimeCode.Default(),['default','render','guide','proxy'],False,True)
        b=box.ComputeWorldBound(top).ComputeAlignedRange()
        surfaces.append((np.asarray(b.GetMin()),np.asarray(b.GetMax()),str(top.GetPath())))
    points=[]
    for a,b,path in surfaces:
        grid=np.mgrid[a[0]+.048:b[0]-.048:.023,a[1]+.048:b[1]-.048:.023].reshape(2,-1).T
        points.append((grid,np.minimum(grid-a[:2],b[:2]-grid),float(b[2]),path))
    resolved=[]
    need=[(serve,.127,.145)]+[(prep,.072,.29)]*n+[(prep,.032,.235)]
    if board is not None:
        idx,half=board
        need[idx+1]=(prep,np.asarray(half),.21)
        need.append((prep,np.array([.042,.079]),.181))
    # Fit the most constrained sites first. Keep original return ordering.
    order=list(range(len(need)))
    if board is not None:
        order.remove(idx+1)
        order.insert(0,idx+1)
    for j in order:
        target,half,high=need[j]
        half=np.broadcast_to(half,(2,))
        options=[]
        for grid,edge,z,path in points:
            keep=(edge>half+.003).all(1)&(np.linalg.norm(grid-target[:2],axis=1)<(3.2 if key[:2]=='02' else 1.33))
            group=grid[keep]
            if not len(group):continue
            for a,b,_ in obstacles:
                if b[2]<z+.002 or a[2]>z+high+.004:continue
                if (b[0]+half[0]+.02 < grid[0,0] or b[1]+half[1]+.02<grid[0,1] or a[0]-half[0]-.02>grid[-1,0] or a[1]-half[1]-.02>grid[-1,1]):continue
                group=group[((group+half+.009<a[:2])|(group-half-.009>b[:2])).any(1)]
                if not len(group):break
            if path in polygons and len(group):
                import shapely
                g=half+.002
                group=group[shapely.covers(polygons[path],shapely.box(*(group-g).T,*(group+g).T))]
            if not len(group):continue
            d=np.linalg.norm(group-target[:2],axis=1)
            i=int(d.argmin())
            options.append((d[i],*group[i],z))
        if not options:
            raise ValueError(f'{key}: no supported worktop place for position {j}')
        d,x,y,z=min(options)
        p=np.array([x,y,z])
        resolved.append(p+[0.,0.,.001 if j==n+1 else .006])
        obstacles.append((p-np.r_[half,0.],p+np.r_[half,high],'equipment'))
    return np.array(resolved)[np.argsort(order)]
