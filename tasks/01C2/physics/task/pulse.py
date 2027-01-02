"""Batch the existing mill transforms. Templates are local, never a rendered state."""
from .surfaces import *

def rotate(a):
    # Shape (items, 3, 3), row-vector convention, equivalent to rz(a).T
    c,s=cos(a),sin(a)
    R=np.zeros((len(a),3,3))
    R[:,0,0]=R[:,1,1]=c
    R[:,0,1]=s;R[:,1,0]=-s;R[:,2,2]=1.
    return R

def repeats(tri,n,m):
    return (tri[None]+(np.arange(n)*m)[:,None,None]).reshape(-1,3)

def corners(f,lot,n):
    # Author leaf topology and material identifiers in the original order.
    # Every leaf, rib and both droplets keep their own original vertices.
    a=f.groups;f.groups=defaultdict(list)
    try:
        for j in range(n):f.leaf(lot,j,np.zeros(3),0.,0.)
    finally:
        f.groups=a
    sets=[f.cache.mill_leaf[lot,j] for j in range(n)]
    out=[]
    for mat in ('leaf','moist','film'):
        batch=[[g for g in groups if g[0]==mat] for groups in sets]
        positions=np.stack([np.concatenate([g[1] for g in groups]) for groups in batch])
        slopes=np.stack([np.concatenate([g[2] for g in groups]) for groups in batch])
        colors=np.concatenate([g[4] for groups in batch for g in groups])
        count=len(batch[0])
        m=len(batch[0][0][1])
        topology=repeats(batch[0][0][3],n*count,m)
        labels=np.repeat([f.idmap['mill/'+g[-1]] for groups in batch for g in groups],m).astype('i')
        out.append((mat,positions,slopes,topology,colors,labels))
    return out

def herbs(f,lot,n,scale,level):
    if scale<.05:return
    cache=f.cache.mill_batches
    if lot not in cache:
        j=np.arange(n)
        angles=j*2.399+len(lot)*4.438
        radius=.023+.021*abs(cos(j))
        if lot.startswith('coriander'):
            shape=corners(f,lot,n)
        else:
            d={'shallot':(.014,.013,.017),'galangal':(.013,.012,.002),'green_chilli':(.021,.005,.005),
               'garlic_clove':(.012,.007,.006),'lemongrass':(.008,.007,.0018),'shrimp_paste':(.013,.009,.007)}.get(lot,(.004,.004,.004))
            local_pts=np.stack([chopped(d,i).reshape(-1,3) for i in range(n)])
            topology=repeats(patch(10,18,True),n,180)
            name=f.idmap.setdefault('mill/'+lot,len(f.idmap)+1)
            shape=(local_pts,d[2],topology,name)
        cache[lot]=(j,angles,radius,shape)
    j,a,rad,shape=cache[lot]
    phase=a+f.b.phase*.068
    z=(.007+.033*(.52+.48*sin(4*phase)))*scale+level
    p=vec(rad*cos(phase),rad*sin(phase),z)
    if lot.startswith('coriander'):
        p[:,2]+=.005
        R=rotate(phase)
        for mat,X,D,index,c,ids in shape:
            pts=X+(.019*scale)*D
            if mat=='film':
                # Keep dew axes vertical. Only the centre rotates with its host.
                dew=pts.reshape(n,2,-1,3);mid=dew.mean(2)
                q=(dew+(mid@R-mid)[:,:,None,:]).reshape(pts.shape)
            else:q=pts@R
            pts=((q+p[:,None,:])@f.R.T+f.P).reshape(-1,3)
            f.groups[mat].append((pts,index,c,np.full(len(pts),f.T),ids))
    else:
        xyz,dz,index,code=shape
        q=scale*xyz
        q[...,1]+=.003*scale*sin(q[...,0]*105+j[:,None])
        p[:,2]+=dz*scale+.0014*(j%6)
        c=tint(shade(lot),.91+.13*sin(q[...,0]*735+j[:,None])).reshape(-1,3)
        x=((q@rotate(phase+.86)+p[:,None,:])@f.R.T+f.P).reshape(-1,3)
        f.groups['moist'].append((x,index,c,np.full(len(x),f.T),code))

def wall(f):
    if 'wall' not in f.cache.mill_batches:
        j=np.arange(16);a=2.399*j
        p=vec(.064*cos(a),.064*sin(a),.049+.034*cos(5*j))
        f.cache.mill_batches['wall']=(p,rotate(a),ell([.004,.008,.007],8).reshape(-1,3),repeats(patch(5,8,True),16,40))
    p,R,base,index=f.cache.mill_batches['wall']
    pts=(((base*min(1,f.b.wall*.8))@R+p[:,None,:])@f.R.T+f.P).reshape(-1,3)
    code=f.idmap.setdefault('mill/wall',len(f.idmap)+1)
    f.groups['moist'].append((pts,index,np.broadcast_to([.214,.24,.061],pts.shape),np.full(len(pts),f.T),code))
