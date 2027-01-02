"""Reconstruct a single free surface per wetted support from the live quadrature.
All lengths are in metres. Deposits partition the existing liquid, including
the submillimetre layer on the solids. No extra mass enters the contact solver.
"""
import numpy as np
from functools import lru_cache
from .surfaces import xyz, rgb, blend

class Layer:
    dynamic=True
    def __init__(self):
        self.clear()
    def clear(self):
        self.parts=[]
        self.n=0
        self.F=np.empty((0,3),'i')
        self.ids=np.empty(0,'i')
    def patch(self,v,f,c,temp,owner):
        # The first region already starts at zero. update() detaches
        # connectivity before this solve's compact scratch is ever reused.
        self.parts.append((v,f+self.n if self.n else f,c,temp,owner))
        self.n+=len(v)
    def update(self,sim,name):
        if not self.parts:
            return np.empty((0,3),'f'),np.empty((0,3),'f'),np.empty(0,'f')
        v,f,c,T,self.ids=[np.concatenate(a) for a in zip(*self.parts)]
        self.F=np.ascontiguousarray(f,'i')
        return np.ascontiguousarray(v,'f'),np.ascontiguousarray(c,'f'),T

@lru_cache(None)
def grid(r,d):
    cell=.00095 if r==.139 else .00175
    nx,ny=[2*int(np.ceil(a/cell))+1 for a in (r,d)]
    X,Y=np.meshgrid(np.linspace(-r,r,nx),np.linspace(-d,d,ny))
    i=np.arange(X.size,dtype='i').reshape(X.shape)[:-1,:-1]
    F=np.concatenate([xyz(i,i+1,i+nx),xyz(i+nx,i+1,i+nx+1)]).reshape(-1,3)
    return X,Y,F,4*r*d/((nx-1)*(ny-1))

def level_plate(X,Y,base,solid,line,z,H,E,area,V,q):
    # A shallow yield-stress film. Cell capacity accounts for displaced
    # volume under the food, gravity, and the raised porcelain. A residual
    # pressure gradient (about 0.3 kPa/m) pins the front. Spread is driven
    # by measured wetting, agitation and available mass, without a fixed
    # pool boundary or a uniform rescaling of a shrinking footprint.
    from scipy.ndimage import distance_transform_edt,gaussian_filter
    room=1.-solid
    source=H/np.maximum(H.max(),1.e-20)
    spread=float(V@q[:,28]/max(V.sum(),1e-20))
    smoothed=gaussian_filter(z,1.8)
    floor=base+.0008*solid
    # A finite capillary length anchors pools along the wetted cut faces.
    head=1.48e-3*smoothed+.00031*line*source**.28
    free=V.sum()
    if free<1e-15:return np.zeros_like(X),np.full_like(X,q[0,16])
    # At most about two capillary lengths in the open plate. Excess head
    # drives a larger front instead of increasing a local peak. Distance is
    # measured from actual arrival sites, including transferred ingredients.
    dist=distance_transform_edt(source<.036,sampling=np.sqrt(area))
    slope=.048-.021*min(1.,spread)
    potential=floor-head+dist*slope-.0016*source**.36
    # Conserved-volume hydrostatic fill with no-flow boundary in the lip.
    # Solve sum(area * porosity * max(0, level - potential)) = free.
    lo=potential.min();hi=np.max(potential)+free/np.sum(area*room)
    for _ in range(44):
        mid=.5*(lo+hi)
        if (np.maximum(0.,mid-potential)*room).sum()*area<free:lo=mid
        else:hi=mid
    depth=np.maximum(0.,.5*(lo+hi)-potential)
    volume=depth*room*area
    assert abs(volume.sum()-free)<1e-13
    # Keep local temperatures where possible. Advect the remaining mixed
    # enthalpy to newly wetted cells, preserving volume-weighted Celsius.
    mixed=V@q[:,16]/free
    local=np.divide(E,H,out=np.full_like(H,mixed),where=H>1.e-25)
    diff=local-volume.ravel()@local.ravel()/free
    gain=min(1.,(q[:,16].max()-mixed)/max(1e-9,diff.max()),
             (mixed-q[:,16].min())/max(1e-9,-diff.min()))
    temp=mixed+max(0.,gain)*diff
    assert abs(np.sum(volume*temp)-V@q[:,16])<1.e-10
    return depth,temp

def deposit(sim,mesh,coat_only=False,device=None):
    # Contact sampling consumes only the coating. Leave camera meshes
    # exclusively owned by the material worker.
    if not coat_only:
        for key in ('cream_pool','oil_pool','water_pool'):mesh[key].clear()
    p=sim.p
    coat=np.zeros((len(p),2))
    sim.partition=[]
    kind=p[:,7]
    stationary=((kind==5)|(kind==6)|(kind==12))&(p[:,6]>0)&(p[:,26]==0)&(p[:,8]>0)
    for j in np.unique(p[stationary,6]).astype(int):
        ids=np.where(stationary&(p[:,6]==j))[0]
        q=p[ids];a=sim.b[j];r,d=a[14:16]
        dense=(q[:,7]==6).any() or ((q[:,7]==12).any() and j in (3,4,5,6,21,22))
        key='cream_pool' if dense else 'oil_pool' if q[0,7]==5 else 'water_pool'
        if j in (5,6):r=d=.139
        # Staggered distances create a contact angle at a cut edge. Use the
        # actual orientation and remaining volume of each potato and leek.
        edible=(kind==1)|(kind==2)
        if dense:edible|=kind==3
        food=np.where((p[:,6]==j)&edible)[0]
        volumes=q[:,8]/np.where(q[:,7]==5,910.,np.where(q[:,7]==6,990.,1000.))
        available=volumes.copy()
        uptake={}
        if len(food):
            b=p[food]
            fish=b[:,7]==3
            dx=q[:,None,0]-b[:,0]
            dy=q[:,None,1]-b[:,1]
            sn=np.sin(b[:,12]);cs=np.cos(b[:,12])
            along=dx*sn-dy*cs
            across=dx*cs+dy*sn
            reach=np.hypot(across,np.maximum(0,abs(along)-.049*fish))-b[:,10]
            spread=q[:,28,None]
            reach_scale=.006+(.039 if dense else .022)*spread
            touch=np.exp(-np.square(np.maximum(0,reach)/reach_scale))
            gap=abs(q[:,None,2]-b[:,2])-np.where(fish,.005,b[:,11])
            touch*=np.exp(-np.maximum(0,gap)/.012)
            # Effective wettable areas include the split sidewalls of all
            # three laminae, the half potato and the long flanks of the fish.
            A=np.pi*b[:,10]**2*np.where(b[:,7]==1,2.9,np.where(fish,5.8,5.3))
            limit=A*np.where(fish,.00020,.00032 if dense else .00012)
            if dense:
                # Water and oil already mixed into the cream travel with it.
                # Redistribute excess only to other reachable surface area.
                budget=volumes*(.32+.38*q[:,28])
                # The four allocation iterations depend only on these
                # three exact arrays. Retain one result per support for the
                # optical worker. Distances, temperature, pool and contact
                # solver continue to use the current boundary every time.
                cache=getattr(device,'adsorption',None)
                prior=None if cache is None else cache.get(j)
                if (prior is not None and np.array_equal(touch,prior[0])
                        and np.array_equal(limit,prior[1]) and np.array_equal(budget,prior[2])):
                    ads=prior[3]
                else:
                    ads=np.zeros_like(touch)
                    for _ in range(4):
                        capacity=np.maximum(0,limit-ads.sum(0))
                        weights=touch*capacity[None,:]
                        share=weights/np.maximum(1.e-6,weights.sum(1)[:,None])
                        amount=share*np.maximum(0,budget-ads.sum(1))[:,None]
                        ads+=amount*np.minimum(1,capacity/np.maximum(1.e-16,amount.sum(0)))
                    if cache is not None:cache[j]=(touch,limit,budget,ads)
            else:
                ads=touch*(volumes*.35)[:,None]/np.maximum(1,touch.sum(1)[:,None])
                ads*=np.minimum(1,limit/np.maximum(1.e-16,ads.sum(0)))
            available-=ads.sum(1)
            coat[food,int(dense)]=ads.sum(0)/A
            uptake={str(int(k)):float(ads[:,b[:,7]==k].sum()*1e6) for k in np.unique(b[:,7])}
        if coat_only:continue
        if device is not None:
            device.pool(sim,mesh[key],key,j,r,d,dense,ids,q,a,p[food],volumes,available,uptake)
            continue
        X,Y,F,area=grid(r,d)
        radius=np.hypot(X,Y)
        wall=np.minimum(r-abs(X),d-abs(Y)) if j in (4,21,22) else r-radius
        base=.0008 if j==4 else 0.
        if j in (5,6):
            base=np.interp(radius,[.115,.12,.132,.144],[0,.0002,.005,.016])
        solid=np.zeros_like(X)
        line=np.zeros_like(X)
        pores=np.zeros_like(X)
        if len(food):
            for b0 in b:
                if b0[7]==3:continue
                potato=b0[7]==1
                rad=b0[10]*np.cbrt(b0[8]/b0[9])
                rad*= (.96 if np.cos(b0[13])<0 else .72) if potato else .83
                delta=np.hypot(X-b0[0],Y-b0[1])-rad
                if dense:
                    # Wick into the contiguous valleys around each actual cut,
                    # fading with both lateral and vertical separation.
                    bridge=np.exp(-np.square(np.maximum(0,delta)/.008)
                                  -max(0,b0[2]-.007)/.017)
                    pores=np.maximum(pores,bridge)
                if b0[2]>.009:continue
                solid=np.maximum(solid,np.clip(-delta/.002,0,1)*(.97 if potato else .41))
                line=np.maximum(line,np.exp(-np.square(delta/.0017)))
        H=np.zeros_like(X);E=np.zeros_like(X)
        strongest=np.zeros_like(X);owner=np.full(X.shape,ids[0],'i')
        soup=j in (3,4,5,6,21,22)
        for idx,w,V in zip(ids,q,available):
            vx,vy=w[3:5]
            # Impact drives lateral spreading and shear stretches the pool.
            sx=(.009+.022*w[28]) if soup else r*.93
            if dense and j in (5,6):
                sx=.007+.012*w[28]
            if key=='oil_pool' and j in (21,22):
                # Limit residual film spread on metal by the volume left.
                sx=min(sx,np.sqrt(available.sum()/(2*np.pi*.00065)))
            dx=X-w[0]-.012*vx;dy=Y-w[1]-.012*vy
            D=(dx*dx+dy*dy-(vx*dx+vy*dy)**2/(.07+vx*vx+vy*vy))/sx**2
            kernel=np.exp(-.5*D)
            influence=kernel*V
            owner[influence>strongest]=idx
            strongest=np.maximum(strongest,influence)
            H+=influence;E+=influence*w[16]
        # Curved menisci and free edge. Smooth the head in the unobstructed
        # bed, redistribute displaced liquid, and taper at the contact line.
        T=E/np.maximum(H,1e-30)
        raw=H/max(H.max(),1.e-20)
        cap=np.clip(wall/.002,0,1)
        z=cap*np.maximum(0,raw**(.44 if soup else .24)-.127)
        if dense and len(food):
            # Curved contact line. Pull the spreading lamella into the leek
            # bed only within the hydraulic footprint of the actual parcels.
            saturation=np.sum(volumes*q[:,28])/volumes.sum()
            network=pores*raw**(.26 if j in (5,6) else .14)
            coupling=saturation*np.clip(network.sum()/max(1,z.sum()*.21),0,1)
            # Leave the fluid centre of the stirred pan connected. Unlike
            # the potato bed, the pan has no deep interstitial channels.
            if j==3:coupling*=.36
            z=z*(1-.98*coupling)+cap*network*coupling
            z=np.maximum(0,z-.024*coupling)
        z*=1+.24*line+.055*np.sin(260*X+3*np.sin(108*Y))*np.cos(191*Y+X*48)
        if dense and j in (5,6):
            # Capillary ridges climb the wet perimeter. Microrelief from
            # curds in the emulsion is normalized with the rest of the pool.
            folds=np.sin(521*X+3*np.sin(294*Y))*np.cos(487*Y+2*np.cos(201*X))
            z*=1+.32*line+.095*folds+.028*np.sin(1531*X-1287*Y)
            z=np.maximum(0,z-.035)
        z*=np.exp(np.clip(np.sin(a[3])*X/.021,-3,3))
        z*=1-.67*solid
        if j in (5,6):z*=np.clip(1-base/.004,0,1)
        if j in (4,21,22):
            # Conservative inset at the rounded corners of the metal.
            z*=np.clip((1-(X/r)**18-(Y/d)**18)*2,0,1)
        if dense and j in (5,6):
            z,T=level_plate(X,Y,base,solid,line,z,H,E,area,available,q)
        else:
            z*=available.sum()/max(1.e-20,(z*(1-solid)).sum()*area)
        sim.partition.append(dict(support=int(j),mesh=key,parcels=ids,liquid_ml=volumes.sum()*1e6,
            adhering_ml=(volumes-available).sum()*1e6,coat_ml_by_kind=uptake,
            free_ml=(z*(1-solid)).sum()*area*1e6,
            max_thickness_mm=float(z.max()*1000.),max_head_mm=float(np.where(z>1e-6,base+z,0).max()*1000.),
            wet_cm2=float(np.sum(z>1.e-6)*area*1.e4),
            sensible_ml_C=float((z*(1-solid)*T).sum()*area*1.e6),
            incoming_ml_C=float((available@q[:,16])*1.e6)))
        wet=z.ravel()>1.e-6
        f=F[wet[F].any(axis=1)]
        if not len(f):continue
        take,index=np.unique(f.ravel(),return_inverse=True)
        x,y=X.ravel()[take],Y.ravel()[take]
        depth=z.ravel()[take];height=(base+z).ravel()[take]
        sn,cs=np.sin(a[3]),np.cos(a[3])
        v=xyz(cs*x+sn*height,y,cs*height-sn*x)+a[:3]
        if dense:
            curds=.081*np.sin(503*x+294*y+np.sin(823*y))+.045*np.cos(947*y-662*x)
            c=blend(rgb('e0b963'),rgb('fff2cd'),.53+depth*117+.088*np.sin(131*x+204*y)+curds)
        else:
            c=np.broadcast_to(rgb('aca171' if key=='oil_pool' else 'b2cdcf'),v.shape)
        mesh[key].patch(v,index.reshape(-1,3),c,T.ravel()[take],owner.ravel()[take])
    return coat
