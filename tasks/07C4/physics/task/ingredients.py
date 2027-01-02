"""Visible tissues in the contact solver's reference coordinates."""
import numpy as np
import kernels
from scipy.spatial import ConvexHull
from geometry import Kitchen,orient,rng,sleeve
from plan import xyz,BASE
def ovoid(n=10,m=7):
    y=np.linspace(.04,np.pi-.04,m)
    pts=np.array([[np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)]
        for a in y for b in np.arange(n)*np.pi*2/n])
    return pts,orient(pts,ConvexHull(pts))
def subdivide(p,f,n):
    p=p.copy()
    for _ in range(n):
        t=np.stack([f,np.roll(f,-1,axis=1)],axis=-1)
        ed,inv=np.unique(np.sort(t,axis=-1).reshape(-1,2),return_inverse=True,axis=0)
        a,b,c=inv.reshape(-1,3).T+len(p);i,j,l=f.T
        p=np.vstack([p,p[ed].mean(1)])
        f=np.vstack([np.c_[i,a,c],np.c_[a,j,b],np.c_[b,l,c],np.c_[c,a,b]])
    return p,f
def grain(k,idx,unit,tri):
    # Packing in material space. Relax nonuniform kernels inside a lobed,
    # slightly anisotropic envelope so hydration expands an irregular bed.
    from scipy.spatial import cKDTree
    parcel=k.food[idx]
    radius=parcel['nodes'][0][3]
    # Fine semolina (~0.6 mg dry). Every grain has its own disconnected
    # closed surface. The contact parcel carries the mass of all of them.
    n=max(108,round(parcel['kg']/.61e-6))
    parcel['kernels']=n
    r=rng.uniform(.00035,.00061,n)
    r*=radius*np.cbrt(.62/np.sum(r**3))
    stretch=rng.uniform(.76,1.25,3)
    stretch/=np.cbrt(stretch.prod())
    axis=rng.normal(size=(3,3))
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    p=rng.normal(size=(n,3))
    p*=radius*(rng.random(n)**(1./3)/np.linalg.norm(p,axis=1))[:,None]
    for _ in range(16):
        a,b=cKDTree(p).query_pairs(2.06*r.max(),output_type="ndarray").T
        diff=p[a]-p[b]
        d=np.maximum(np.linalg.norm(diff,axis=1),1.e-10)
        corr=.38*diff*np.maximum(0,1.03*(r[a]+r[b])/d-1)[:,None]
        np.add.at(p,a,corr);np.add.at(p,b,-corr)
        direction=p/np.maximum(np.linalg.norm(p,axis=1),1e-9)[:,None]
        contour=1.05+.078*np.sin(4*direction@axis.T).sum(1)
        p*=np.minimum(1.,(radius*contour-.24*r)/np.linalg.norm(p/stretch,axis=1))[:,None]
    size=r[:,None,None]*rng.uniform(.87,1.15,(n,1,3))
    from scipy.spatial.transform import Rotation
    orientated=unit@Rotation.random(n,random_state=rng).as_matrix()
    pts=p[:,None]+orientated*size*rng.uniform(.89,1.12,(n,len(unit),1))
    # Pale semolina with toasted flecks and modest pigment variation.
    amber=rng.beta(1.4,3.,(n,1))
    kernels.make(k,idx,p,pts,tri,amber)
def onion(k,i,data):
    dx,l,r,t=data;n=28
    u=np.arange(n)*2*np.pi/n
    for layer,(a,b) in enumerate([(1.,.83),(.817,.61),(.60,.39),(.38,.09+.255*t)]):
        p=[];col=[]
        for x,rr,off,cut in [(-dx/2,l,a,1),(dx/2,r,a,1),(dx/2,r,b,1),(-dx/2,l,b,1),(-dx/2,l,a,1)]:
            radius=rr*off*(1+.031*np.cos(3*u+.4)+.02*np.sin(u*5))
            p.extend(np.c_[np.full(n,x),radius*np.cos(u),radius*np.sin(u)])
            green=np.array([.085,.32,.043]) if layer==0 else np.array([.24,.51,.103])
            c=np.array([.68,.76,.48])*(1-t**.65)+green*t**.65
            col.extend(c[None,:]*(1+.09*np.cos(u*9)[:,None])*(.8 if off==b else 1.))
        k.surface(i,'Sheath%d'%layer,p,np.array(sleeve(n,5))[:,::-1],'cut',col)
def pepper(k,i,arr):
    # Lofted pericarp and wet, lighter cut margins on each wall strip.
    faces=[];tags=[]
    for n in range(2):
        for j in range(5):
            for x in range(2):
                q=j*3+x+18*n
                f=[q,q+1,q+4,q+3];faces.append(f if n==0 else f[::-1]);tags.append(n)
    for j in range(5):
        for x in [0,2]:
            q=j*3+x;faces.append([q,q+3,q+21,q+18]);tags.append(2)
    for j in [0,5]:
        for x in range(2):
            q=j*3+x;faces.append([q,q+1,q+19,q+18]);tags.append(2)
    pts=arr.reshape(-1,3);tint=rng.uniform(.87,1.09)
    for label,q,c,mat in [('Epicarp',0,[.77,.029,.006],'peel'),('Mesocarp',1,[.86,.112,.027],'cut'),('WetSection',2,[.94,.154,.023],'cut')]:
        f=np.array(faces)[np.array(tags)==q]
        tri=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
        # The skin turns around the shoulder. Orient locally against
        # its paired inner wall, even on deeply concave slices.
        cross=np.cross(pts[tri[:,1]]-pts[tri[:,0]],pts[tri[:,2]]-pts[tri[:,0]])
        keep=np.linalg.norm(cross,axis=1)>1.e-10
        tri=tri[keep];cross=cross[keep]
        ref=pts[tri].mean(1)
        if q<2:ref-=pts[(tri+18)%36].mean(1)
        rev=np.einsum('ij,ij->i',cross,ref)<0
        tri[rev]=tri[rev,::-1]
        uniq,ids=np.unique(tri,return_inverse=True);p,tri=subdivide(pts[uniq],ids.reshape(-1,3),1)
        colors=np.array(c)*rng.uniform(.87,1.09,(len(p),1))*tint
        k.surface(i,label,p,tri,mat,colors,True)
    if k.food[i]['part']=='stem':
        u,f=ovoid(16,10)
        k.surface(i,'Calyx',u*[.0049,.00485,.0024]+[0,0,.004],f,'leaf',smooth=True)
        stalk=u*[.0031,.0032,.0086]+[0,0,.0114]
        stalk[:,0]+=u[:,2]**2*.0013
        k.surface(i,'Stalk',stalk,f,'leaf',smooth=True)
        k.surface(i,'Placenta',u*[.0038,.0038,.0086]-[0,0,.010],f,'pith',smooth=True)
        for j in range(9):
            phi=j*2.4
            loc=[.00365*np.cos(phi),.00365*np.sin(phi),-.006-.001*j]
            k.surface(i,'Seed%d'%j,loc+u*[.00096,.00081,.00054],f,'seeds',smooth=True)
def cut(k,i,info,cheese):
    if cheese:p=info
    else:p,center,r=info
    h=ConvexHull(p);tri=orient(p,h)
    if cheese:
        # Crumbled curd surface with shallow fissures and small brine pores.
        p,tri=subdivide(p,tri,3)
        mag=np.linalg.norm(p,axis=1)
        amp=rng.uniform(-.00044,.00011,len(p))
        amp*=np.where(rng.random(len(p))<.13,1.55,.74)
        p=p*(.995+amp/(mag+.0002))[:,None]
        c=np.array([.94,.905,.803])*rng.uniform(.85,1.06,(len(p),1))
        c[amp<-.00037]*=.74
        k.surface(i,"Curd",p,tri,"brine",c,True)
        return
    skin=np.all(np.linalg.norm(p[tri][:,:,1:]+center[None,None,1:],axis=2)>r-.00006,axis=1)
    for peel in [False,True]:
        f=tri[skin==peel]
        if not len(f):continue
        uniq,ids=np.unique(f,return_inverse=True)
        q,f=subdivide(p[uniq],ids.reshape(-1,3),2 if peel else 3)
        y,z=(q[:,1:]+center[1:]).T;rho=np.hypot(y,z);angle=np.arctan2(z,y)
        if peel:
            stripes=np.cos(17*angle+center[0]*17)*.23+.19*np.sin(11*angle)
            color=np.array([.016,.129,.019])*(1+stripes[:,None]+rng.normal(0,.10,(len(q),1)))
            q+=rng.normal(0,.000046,q.shape)
        else:
            core=np.clip(1-(rho-.005)/.008,0,1)
            color=np.array([.37,.604,.186])*(1-core[:,None])+np.array([.562,.689,.319])*core[:,None]
            color+=np.clip((rho-.014)*330,0,1)[:,None]*np.array([-.242,-.29,-.127])
            color*=rng.uniform(.94,1.08,(len(q),1))
        k.surface(i,'Epidermis' if peel else 'JuicyFlesh',.99*q,f,'peel' if peel else 'cut',color,peel)
    # Matched locules on the two sides of each transverse cut.
    u,f=ovoid(8,5)
    for side in [-1,1]:
        x=side*.00575+center[0]
        for j in range(6):
            angle=np.pi*j/3+.13+x*4
            radius=.008+.0015*np.sin(184*x+j)
            loc=np.array([side*.00572,radius*np.cos(angle)-center[1],radius*np.sin(angle)-center[2]])
            if np.max(abs(loc[1:]))>.00465:continue
            pts=u*[.00028,.0007,.00142]
            pts[:,1:]=pts[:,1:]@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
            pts[:,0]=side*(-.00016+np.abs(pts[:,0]))
            k.surface(i,'Locule%d_%d'%(side+1,j),loc+pts,f,'seeds',smooth=True)
def build(s,cut_inventory=False):
    k=Kitchen(s,cut_inventory);k.tools()
    # Rounded and varied kernel facets.
    golden=(1+np.sqrt(5))/2
    p=np.array([[0.,a,b*golden] for a in (-1.,1.) for b in (-1.,1.)])
    p=np.vstack([p,np.roll(p,1,axis=1),np.roll(p,2,axis=1)])/np.sqrt(1+golden**2)
    tri=orient(p,ConvexHull(p));u,ff=ovoid(10,9)
    for r in k.food:
        i,lot,data=r['id'],r['lot'],r['mesh']
        if lot=='couscous':grain(k,i,p,tri)
        if lot=='spring_onion':onion(k,i,data)
        if lot=='red_pepper':pepper(k,i,data)
        if lot in ('feta','cucumber'):cut(k,i,data,lot=='feta')
        if lot=='pine_nuts':
            pts=u[:,[2,0,1]].copy()
            pts[:,1:]*=(1-rng.uniform(.14,.32)*pts[:,0:1])
            pts[:,1]+=rng.uniform(-.17,.17)*pts[:,0]**2
            toast=rng.uniform(.1,.62)+.34*abs(pts[:,:1])**4+.13*pts[:,1:2]
            c=[.996,.86,.536]-toast*[.35,.59,.46]
            k.surface(i,'Kernel',pts*([.0055,.00233,.00219]*rng.uniform(.93,1.07,3)),ff,'toast',c,True)
    return k
