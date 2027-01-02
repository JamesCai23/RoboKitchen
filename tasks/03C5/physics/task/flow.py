"""Free discharge from a moving circular rim. SI units except for lot grams."""
import numpy as np
from math import atan2, pi, sin, cos
from scipy.spatial import cKDTree
from model import V, G, B, M, D, plates, pose, xyz, rot, point, route, sat, cups, motion

dt=1/240

def compact(p,limit,width,iterations=5):
    # Overdamped contacts in the plane of the receiving bed. Only pairs
    # in compression can move apart. A rigid wall supplies the outer normal.
    if len(p)<2:return p
    for _ in range(iterations):
        i,j=cKDTree(p).query_pairs(width,output_type='ndarray').T
        if not len(i):break
        delta=p[i]-p[j]
        d=motion(delta)
        step=delta*((width-d)/np.maximum(1e-8,d))[:,None]
        count=np.bincount(np.r_[i,j],minlength=len(p))
        f=np.zeros_like(p)
        np.add.at(f,i,step);np.add.at(f,j,-step)
        p+=.83*f/np.maximum(count[:,None],2)
        p*=np.minimum(1,limit/np.maximum(motion(p),1.e-9))[:,None]
    return p

class Film:
    """Volume per drop on a 2 mm grid. Resolve yield-limited shallow flow
    conservatively. Advect each tracer with the same mass flux as the film."""
    def __init__(self,bed):
        from copy import deepcopy
        from scipy.ndimage import zoom
        self.bed=deepcopy(bed)
        self.bed.cell=.002
        axis=np.arange(-48,49)*self.bed.cell
        self.bed.x,self.bed.y=np.meshgrid(axis,axis)
        self.bed.base=zoom(bed.base,97/49,order=1)
        self.bed.z=self.bed.base.copy()
        self.bed.gx,self.bed.gy=self.bed.gradient()
        self.vol=np.zeros((28,*self.bed.x.shape))
        self.h=np.zeros_like(self.bed.x)
        self.ids=[]
        self.sampled=False;self.active=False
        self.speed=0.
        self.peak=0.
        self.dissipation=0.
        self.transfer=0.
        self.change=0.
    def sample_contacts(self,b,i):
        # Once the solids stop, sample their exposed skin for the liquid
        # contact grid. Narrow pore throats are bridged by surface tension.
        from surface import Surface
        from scipy.ndimage import gaussian_filter, maximum_filter
        from kernels import film_bed
        shape=Surface(bulk=True)
        shape.contact_only=True
        shape.apples(b);shape.topping(b)
        z=self.bed.base.copy()
        for key in ('flesh','cut','serum','fibres','grist','fines','oats',*b.crumbs):
            for v,*_ in shape.data.get(key,()):film_bed(z,v,plates[i])
        # Capillary bridging is restricted to pores about one cell wide.
        self.skin=z
        self.bed.z=gaussian_filter(.78*z+.22*maximum_filter(z,3),.69)
        self.bed.gx,self.bed.gy=self.bed.gradient()
        self.sampled=True

    def add(self,idx,p,kg):
        # Impact footprint of viscous cream, normalized to actual volume.
        r2=(self.bed.x-p[0])**2+(self.bed.y-p[1])**2
        w=np.maximum(0,1-r2/.012**2)**1.5
        self.vol[len(self.ids)]=w*(kg/990/w.sum())
        self.ids.append(idx)
        self.h=self.vol.sum(0)/.002**2
        self.active=True
    def advance(self,l,origin):
        self.transfer=self.change=self.dissipation=0.
        ids=np.asarray(self.ids,dtype=int)
        # Keep the last nonzero displacement even if flux ceases within
        # this step. Re-evaluate the heads and all centroids on the next one.
        if not self.active and not self.speed:return
        v=self.vol[:len(ids)]
        before=l.p[ids].copy()
        # Hydrostatic head relative to a yield gradient. The face flux
        # is bounded by available donor volume, and carries all tracers.
        # Keep a thin adhering skin and resolve neighbouring heads in
        # disjoint pairs. Limit exchange by *both* donor volume and the
        # equal-head volume, so the downhill flux cannot reverse the slope.
        h=self.h.copy()
        from kernels import flux
        mobile,self.transfer,self.dissipation=flux(h,self.bed.z,v)
        self.change=abs(h-self.h).max()
        self.h=v.sum(0)/.002**2
        self.active=mobile
        for j,field in enumerate((self.bed.x,self.bed.y,self.bed.z+.5*self.h)):
            l.p[ids,j]=origin[j]+(v*field).sum((1,2))/v.sum((1,2))
        l.v[ids]=(l.p[ids]-before)/.05
        self.speed=motion(l.v[ids]).max()
        self.peak=max(self.peak,self.speed)


def cream_free(b,j):
    lot=b.L['cream']
    ids=np.flatnonzero(lot.free)
    if not len(ids):return
    lot.p[ids]+=dt*lot.v[ids];lot.p[ids,2]-=.5*G*dt*dt;lot.v[ids,2]-=G*dt
    dist=motion(lot.p[ids,None,:2]-plates[None,:,:2])
    nearest=dist.argmin(1)
    for i in np.unique(nearest):
        m=ids[nearest==i]
        p=lot.p[m]-plates[i]
        on=motion(p[:,:2])<.094
        film=b.films[i]
        height=film.bed.value(p,film.h)[0]
        hit=p[:,2]<=np.where(on,height,0)+.003
        for k,pos,z,inside in zip(m[hit],p[hit],height[hit],on[hit]):
            kg=lot.m[k]*.001
            impulse=kg*max(0,-lot.v[k,2]);work=.5*kg*(lot.v[k]@lot.v[k])
            b.impacts.append([dt*j,impulse,work,lot.p[k,0],'cream'])
            b.touch('cream impact',impulse/dt,work)
            lot.owner[k]='plate'+str(i) if inside else 'spill'
            lot.free[k]=False;lot.v[k]=0.
            lot.p[k,2]=z if inside else .002
            if inside:film.add(k,pos,kg)

def spread_cream(b):
    if b.films is None:return
    lot=b.L['cream']
    for i,f in enumerate(b.films):
        f.advance(lot,plates[i])
        if f.ids:
            on=b.flesh.owner=='plate'+str(i)
            if on.any():
                heat=.05*.34*(b.h.ta[on].mean()-b.creamT[i])
                b.creamT[i]+=heat/(lot.m[f.ids].sum()*3.1)
                b.h.ta[on]-=heat/(b.mass('apple')[on].sum()*3.6)

def dry_fall(b,k,name,dest,j):
    l=b.L[name];ids=np.flatnonzero(l.free)
    if not len(ids):return
    p=l.p[ids]+dt*l.v[ids];p[:,2]-=.5*G*dt*dt;l.v[ids,2]-=G*dt
    center=b.b[dest].x[:3]
    radial=motion(p[:,:2]-center[:2])
    bound=.11 if dest=='dish' else .104
    if k=='fruit':
        z=.014+(ids//16)*.0155
    elif k=='mix':
        z=.050+.032*np.maximum(0,1-radial/.084)+b.cpos[b.offsets[name]+ids,2]
    elif k=='oats':
        nearest=cKDTree(b.cake[:,:2]).query(p[:,:2]-center[:2])[1]
        z=b.cake[nearest,2]+.008*b.crag[nearest]**.55
    elif k=='sweet':
        parent,offset=b.syrup.contact(b,p)
        z=b.flesh.p[parent,2]+offset[:,2]-center[2]
    else:z=b.pile[b.offsets[name]+ids,2]
    z=np.where(radial<=bound,z+center[2],0.)
    l.p[ids]=p
    hit=p[:,2]<=z
    m=ids[hit]
    if not len(m):return
    l.p[m,2]=z[hit]
    kg=.001*(l.m[m]+(b.h.sucrose[m] if k=='fruit' else 0.))
    impulse=kg@abs(l.v[m,2]);work=.5*kg@(motion(l.v[m])**2)
    b.touch(name+' landing',impulse/dt,work)
    b.impacts.append([j*dt,impulse,work,l.p[m,0].mean(),name])
    l.v[m]=0.;l.free[m]=False
    l.owner[m]=np.where(radial[hit]<=bound,dest,'spill')
    if k=='oats':b.oid[m]=nearest[hit]
    if k=='sweet':
        landed=hit&(radial<=bound)
        if (b.flesh.owner=='fruit').any():
            b.syrup.deposit(ids[landed],parent[landed],offset[landed])

def pack(b,k):
    if k=='fruit':
        l=b.flesh
        for layer in range(3):
            ids=(l.owner=='dish')&(b.index==layer)
            if not ids.any():continue
            p=l.p[ids]-b.b['dish'].x[:3]
            # Projected contact width of a rolled Bramley wedge, including
            # its taper. Use the long axis for sidewall clearance.
            p[:,:2]=compact(p[:,:2],.088,.042,10)
            axis=np.column_stack([np.cos(b.spin[ids]),np.sin(b.spin[ids])])
            for side in (-1,1):
                end=p[:,:2]+side*.032*axis
                p[:,:2]-=end*sat(1-.107/np.maximum(motion(end),1e-7))[:,None]
            l.p[ids]=p+b.b['dish'].x[:3]
            b.bed[ids]=p
        b.edge=motion(b.bed[:,:2])/.11
        b.q=(((np.arctan2(b.bed[:,1],b.bed[:,0])%(2*pi))/(pi/2)).astype(int))%4
    elif k=='mix':
        keys=b.crumbs
        m=np.concatenate([b.L[key].owner=='dish' for key in keys])
        if not m.any():return
        base=b.b['dish'].x[:3]
        p=np.vstack([b.L[key].p for key in keys])[m]-base
        p[:,:2]=compact(p[:,:2],.105,.0082,9)
        p[:,2]=.050+.032*sat(1-motion(p[:,:2])/.084)+b.cpos[m,2]
        b.cake[m]=p
        for key in keys:
            l=b.L[key];sel=l.owner=='dish'
            l.p[sel]=base+b.cake[b.offsets[key]+np.flatnonzero(sel)]
    elif k=='oats':
        l=b.L[k];m=l.owner=='dish'
        b.oa[m]=l.p[m]-b.b['dish'].x[:3]
    elif k in b.offsets:
        l=b.L[k];m=l.owner=='mix'
        if m.any():b.pile[b.offsets[k]+np.flatnonzero(m)]=l.p[m]-b.b['mix'].x[:3]

def discharge_mix(b,u,N,body,over,transit,tip,rad,lip):
    # Four lots share the moving lip and dish. Evaluate free flight and
    # rim slip together but reduce forces in the original lot/substep order.
    lots=[b.L[k] for k in b.crumbs]
    def stacked(attr):return np.concatenate([getattr(l,attr) for l in lots])
    p,v,m,free,owner=map(stacked,('p','v','m','free','owner'))
    bounds=[slice(b.offsets[k],b.offsets[k]+len(b.L[k].m)) for k in b.crumbs]
    slot=np.concatenate([np.full(len(l.m),a) for a,l in enumerate(lots)])
    fraction=np.concatenate([(np.arange(len(l.m))+.5)/len(l.m) for l in lots])
    local=b.pile
    side=local[:,1]*.78
    delta=np.column_stack([np.sqrt(np.maximum(0,rad*rad-side*side)),side,np.full(len(p),lip)])-local
    center=b.b['dish'].x[:3]
    for j in range(12):
        t=u-(11-j)/(12*N)
        cmd=route(min(t,1-t)/.36,body.home,transit,over,tip)
        carried=owner=='mix'
        body.m=.44+sum(m[s][carried[s]].sum() for s in bounds)*.001
        body.step(cmd)
        x=body.x
        slip=sat((t-.30-.236*fraction)/.10)*sat((x[4]-.65)/.86)
        ids=np.flatnonzero(carried)
        out=ids[slip[ids]>=1]
        if len(ids):
            rel=local+slip[:,None]*delta
            # Keep each BLAS call's original dimensions, including the
            # last single-grain matvec at the lip.
            R=rot(*x[3:])
            for s in bounds:
                use=carried[s]
                if use.any():
                    old=p[s][use]
                    p[s][use]=x[:3]+rel[s][use]@R.T
                    v[s][use]=(p[s][use]-old)/dt
        if len(out):
            omega=xyz(z=body.v[3])+rot(x[3])[:,1]*body.v[4]
            speed=.25*np.sqrt(max(0,sin(x[4])))
            v[out]=body.v[:3]+np.cross(omega,p[out]-x[:3])+speed*(R[:,0]+.19*R[:,2])
            free[out]=True;owner[out]='flight'
        ids=np.flatnonzero(free)
        if not len(ids):continue
        q=p[ids]+dt*v[ids];q[:,2]-=.5*G*dt*dt;v[ids,2]-=G*dt
        radial=motion(q[:,:2]-center[:2])
        z=.050+.032*np.maximum(0,1-radial/.084)+b.cpos[ids,2]
        z=np.where(radial<=.11,z+center[2],0.)
        p[ids]=q
        hit=q[:,2]<=z
        landed=ids[hit]
        p[landed,2]=z[hit]
        for a,name in enumerate(b.crumbs):
            released=out[slot[out]==a]
            if len(released):
                amount=m[released].sum()
                b.touch('mix lip',amount*.00981,.0005*amount*speed**2)
            cells=landed[slot[landed]==a]
            if len(cells):
                kg=.001*m[cells]
                impulse=kg@abs(v[cells,2]);work=.5*kg@(motion(v[cells])**2)
                b.touch(name+' landing',impulse/dt,work)
                b.impacts.append([j*dt,impulse,work,p[cells,0].mean(),name])
        v[landed]=0.;free[landed]=False
        owner[landed]=np.where(radial[hit]<=.11,'dish','spill')
    for l,s in zip(lots,bounds):
        l.p[:]=p[s];l.v[:]=v[s];l.free[:]=free[s];l.owner[:]=owner[s]
    if .4<u<.87:pack(b,'mix')

def discharge(b,a,u,i,N):
    k={'pour':'cream','cover':'mix'}.get(a,a)
    dest='fruit' if a=='sweet' else 'mix' if a in b.offsets else 'dish'
    body=b.b[k];b.driven.add(k)
    rad,lip=(.115,.085) if k in ('mix','fruit') else cups[k][1:]
    origin=body.home[:3]
    center=plates[i] if k=='cream' else b.b[dest].x[:3]
    az=atan2(*(center-origin)[1::-1])
    transit=pose(origin+xyz(z=.255),az)
    over=pose(center-rot(az)@xyz(lip,0,-.128-rad),az)
    tip=over.copy();tip[4]=1.57
    if k=='mix':return discharge_mix(b,u,N,body,over,transit,tip,rad,lip)
    keys=['apple'] if k=='fruit' else [k]
    if k=='cream' and b.films is None:b.films=[Film(bed) for bed in b.service.bed]
    if k=='cream' and not b.films[i].sampled:b.films[i].sample_contacts(b,i)
    for j in range(12):
        t=u-(11-j)/(12*N)
        cmd=route(min(t,1-t)/.36,body.home,transit,over,tip)
        if k=='oats':
            angle=2*pi*(t-.35)/.32
            cmd[:2]+=.059*sat((min(t,1-t)-.22)/.13)*V([cos(angle),sin(angle)])
        if k=='sweet':
            # Sweep the moving lip across the actual apple bed.
            theta=2*pi*(t-.40)/.24
            cmd[:2]+=.041*sat((min(t,1-t)-.21)/.15)*V([cos(theta),.9*sin(theta)])
        payload=sum(l.m[l.owner==k].sum() for l in (b.L[key] for key in keys))*.001
        if k=='fruit':payload+=.001*b.h.sucrose[b.flesh.owner=='fruit'].sum()
        body.m=(.43 if k=='fruit' else .13)+payload
        body.step(cmd)
        x=body.x;R=rot(*x[3:])
        for name in keys:
            l=b.L[name]
            ids=np.flatnonzero(l.owner==k)
            if len(ids):
                # Meter one quarter of the cream at a time. Only the portion
                # crossing the lip enters free flight. No receiver enters v.
                if k=='fruit':
                    local=b.transfer[name][ids]
                else:local=l.origin[ids]
                frac=(ids%28+.5)/28 if k=='cream' else (ids+.5)/(b.syrup.n if k=='sweet' else len(l.m))
                enabled=ids//28==i if k=='cream' else np.ones(len(ids),bool)
                slip=sat((t-.30-.236*frac)/.10)*enabled*sat((x[4]-.65)/.86)
                side=local[:,1]*(.12 if k=='cream' else .78)
                rim=np.column_stack([np.sqrt(np.maximum(0,rad*rad-side*side)),side,np.full(len(ids),lip)])
                rel=local+slip[:,None]*(rim-local)
                old=l.p[ids].copy()
                l.p[ids]=point(x,rel)
                l.v[ids]=(l.p[ids]-old)/dt
                m=ids[slip>=1]
                if len(m):
                    # Lip velocity plus the gravity-driven discharge along
                    # the flared wall, with viscous loss at the cream lip.
                    omega=xyz(z=body.v[3])+rot(x[3])[:,1]*body.v[4]
                    speed=(.19 if k=='cream' else .25)*np.sqrt(max(0,sin(x[4])))
                    v=body.v[:3]+np.cross(omega,l.p[m]-x[:3])
                    l.v[m]=v+speed*(R[:,0]+(.085 if k=='cream' else .19)*R[:,2])
                    l.free[m]=True;l.owner[m]='flight'
                    amount=l.m[m].sum()+(b.h.sucrose[m].sum() if k=='fruit' else 0.)
                    b.touch(k+' lip',amount*.00981,.0005*amount*speed**2)
                    if k=='cream':
                        b.flow_events.append(dict(ids=m,substep=j,rad_m=rad,pitch=x[4],lip_m=l.p[m],v=l.v[m]))
            if k=='cream':cream_free(b,j)
            else:dry_fall(b,k,name,dest,j)
    if k!='cream' and .4<u<.87:pack(b,k)
