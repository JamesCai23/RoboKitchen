"""Metric tessellation of the live material domains. One common mesh for RGB and surface sampling."""
from .mechanics import *
from . import prep,crumb
from functools import lru_cache
from math import tau
ivory=(.79,.80,.74)
stone=(.18,.32,.34)
steel=(.44,.49,.52)
wood=(.54,.277,.107)
handle=(.103,.043,.016)
flour=(.92,.832,.64)
dough=(.815,.618,.335)
jam=(.249,.006,.014)
cream=(.985,.804,.46)
colors={F:flour,H:ivory,P:ivory,B:(.97,.735,.26),E:(.92,.397,.038),J:jam,C:cream,M:(.974,.899,.749),S:(.98,.95,.905),D:flour,L:(.916,.674,.162),A:(.145,.044,.014),'jug':(.962,.847,.664)}
@lru_cache(128)
def faces(m,n):
    k=np.arange((m-1)*n,dtype=np.int32)
    e=k+1-(k%n==n-1)*n
    return np.concatenate([np.stack((k,e,k+n),1),np.stack((k+n,e,e+n),1)]).astype(np.int32)
def gridmesh(a,r,z):
    return np.stack(np.broadcast_arrays(r*np.cos(a),r*np.sin(a),z),axis=-1)
def angles(n):return (np.arange(n)*tau/n)[None,:]
def tilt(q):
    return np.array([[cos(q.a),0,-sin(q.a)],[0,1,0],[sin(q.a),0,cos(q.a)]])
def tint(c,k):
    return np.array(c)*np.asarray(k)[...,None]
def mix(c,u,k):
    t=np.clip(np.asarray(k),0,1)[...,None]
    return np.asarray(c)*(1-t)+np.asarray(u)*t
class Mesh:
    def __init__(self):
        self.data={}
    def add(self,name,p,c,t=21,mat='dry',f=None):
        auto=f is None
        if auto:f=faces(*p.shape[:2])
        if name in names or name=='jug' or name=='paste' or name.endswith(('glaze','crumb','jam','cream')):
            f=np.ascontiguousarray(f[:,::-1])
        Pts=np.ascontiguousarray(p.reshape(-1,3),np.float32)
        col=np.ascontiguousarray(np.broadcast_to(c,p.shape).reshape(-1,3).clip(.001,1),np.float32)
        temp=np.ascontiguousarray(np.broadcast_to(t,p.shape[:-1]).reshape(-1),np.float32)
        self.data[name]=Pts,f,col,temp,mat
    def lathe(self,name,center,rz,c,t=21,mat='ceramic',n=56,rot=None,sy=1):
        r,z=np.array(rz).T
        p=gridmesh(angles(n),r[:,None],z[:,None])
        p[:,:,1]*=sy
        self.add(name,center+(p if rot is None else p@rot),c,t,mat)
    def box(self,name,base,w,d,h,c,mat='wood',t=21,bevel=2,lip=0):
        # Rounded rectangle rings with rolled outer lip, returned underside, and flat bed.
        b=min(bevel,h*.35)
        r=min(max(bevel*3,4),.3*w,.3*d)
        profile=[(min(w,d)*.47,0),(b,0),(0,b),(0,h-b),(b,h)]
        if lip:profile.extend([(b,h+lip),(2*b,h+lip+1),(3*b,h+lip),(4*b,h)])
        profile.append((min(w,d)*.47,h))
        rings=[]
        for inset,z in profile:
            radius=max(.02,r-inset)
            a=np.concatenate([np.linspace(k*pi/2,(k+1)*pi/2,10) for k in range(4)])
            x=np.repeat([1,-1,-1,1],10)*(w*.5-inset-radius)+radius*np.cos(a)
            y=np.repeat([1,1,-1,-1],10)*(d*.5-inset-radius)+radius*np.sin(a)
            rings.append(np.stack((x,y,x*0+z),1))
        p=np.array(rings)
        p=np.concatenate([p[:1]*[0,0,1],p,p[-1:]*[0,0,1]])
        self.add(name,p+base,c,t,mat)
    def vessel(self,q,b):
        k,r,h=q.key,q.r,q.h
        rot=tilt(q)
        c=(.245,.42,.424) if k=='bowl' else ivory if k not in (J,M,'jug') else (.41,.553,.564)
        R=r+3
        if k==L:
            sz=1-.21*b.squeeze
            ar=angles(68)
            h1=np.linspace(-pi/2,0,18)[:,None]
            outer=gridmesh(ar,r*np.cos(h1),h+h*np.sin(h1))
            outer[:,:,1]*=sz
            self.add('lemon_rind',q.p+outer@rot,tint((.974,.551,.036),.96+.04*np.sin(39*ar+h1*37)),q.t,'fat')
            inside=gridmesh(ar,np.linspace(.01,r,25)[:,None],h)
            inside[:,:,1]*=sz
            self.add('lemon_pulp',q.p+inside@rot,mix((.96,.726,.23),ivory,abs(np.cos(5*ar))**33),q.t,'wet')
            return
        shell=[(.01,0),(.88*r,0),(.97*r,.6),(R-2,3),(R-1,h*.24),(R,h-4),(R+.6,h-2),(R,h),(r+1,h+.5),(r,h),(r-1,5),(r-3,3),(.01,3)]
        self.lathe('pot_'+k,q.p,shell,c,21,'ceramic',rot=rot)
        if k in ['jug','bowl',C,J,E,D]:
            self.lathe('band_'+k,q.p,[(R,h-8),(R+.24,h-7),(R+.24,h-5),(R,h-5)],(.07,.167,.18),21,'ceramic',rot=rot)
        if k=='jug':
            a=np.linspace(-pi/2,pi/2,32)[:,None]
            u=angles(18)
            handlepts=np.stack([-46-(27+4*np.cos(u))*np.cos(a),np.broadcast_to(4*np.sin(u),(32,18)),49+(30+4*np.cos(u))*np.sin(a)],2)
            self.add('jughandle',q.p+handlepts@rot,c,21,'ceramic')
        if mass(q.lot)<.001:return
        if k=='bowl':
            col=mix(flour,dough,.35*b.crumb+.55*b.wet)
            rough=2.1+b.crumb*1.2+b.wet*2.8
        else:
            col=colors[k]
            rough=1.1 if k in (D,S,P,F,H,C,J) else .09
        a=angles(104)
        ra=np.linspace(.005,r-1.1,48)[:,None]
        x,y=ra*np.cos(a),ra*np.sin(a)
        seed=sum(map(ord,k))
        noise=prep.field(seed,x,y,1.29)*.59
        shape=noise+.34*np.sin(.41*x+.23*y)+.58*np.sin(.29*y+.08*x+seed)+.47*np.cos(.13*x-.24*y)
        lev=q.level()
        z=lev+rough*shape*np.minimum(1,(lev-3)/6)
        if k=='bowl':
            z+=3*(1-ra/r)-b.well*16*np.exp(-(ra/32)**2)
            if b.actor and dist(b.actor.p[:2],q.p[:2])<r and b.actor.p[2]<q.p[2]+lev+10:
                z-=7*np.exp(-((x+q.p[0]-b.actor.p[0])**2+(y+q.p[1]-b.actor.p[1])**2)/400)
            if b.slip:z+=b.slip*26*x/r
        elif k==E:col=mix((.99,.89,.60),col,np.maximum(b.beat,np.exp(-(ra/19)**6)))
        elif k==B:z=3+(z-3)*.16
        if q.a>.001:
            slope=np.tan(min(1.48,q.a*(1 if k in (M,'jug',A,L) else .73)))
            z=z+slope*x
            err=0
            for _ in range(10):
                err+=lev-np.average(np.clip(z+err,3,h),weights=ra+x*0)
            z+=err
        z=np.clip(z,3.1,h)
        p=gridmesh(a,ra,z)
        self.add(k,q.p+p@rot,tint(col,1+.07*shape),q.t,'wet' if k in (M,'jug',J,C,E,L,A) else 'dry')
        prep.butter(self,b,q,lev,rot)
    def tool(self,b,k):
        if k in b.b:
            q=b.b[k]
            o=q.p
            if k=='cutter':
                self.lathe(k,o,[(25,0),(25.7,0),(26,42),(27.8,43),(28,45),(27,47),(25.1,47),(25,44),(25,0)],steel,21,'steel',96)
                if mass(q.lot)>.005:self.lathe('floured',o,[(25.74,.2),(25.88,2.1)],flour)
            elif k in ('palm','fingers'):
                prep.pads(self,b,k,q,tilt(q))
            elif k=='spreader':
                prep.spatula(self,b,q)
            else:
                if k=='brush':
                    for j in range(12):
                        self.lathe('fibre'+str(j),o+V(0,2*j-11,0),[(.9,0),(1.1,30)],(.78,.465,.18) if mass(q.lot) else (.68,.57,.35),q.t,'fat',12,sy=.9)
                    self.box('ferrule',o+Z*28,9,26,19,steel,'steel')
                else:
                    self.lathe(k,o,[(.5,0),(7,1),(8,5),(7.6,9),(6,46),(3.5,65)],steel,21,'steel',28,sy=1.38 if k=='spreader' else .19)
                self.lathe('handle_'+k,o,[(3,41 if k=='brush' else 63),(6,66),(7,93),(8,132),(6,143),(1,145)],wood if k=='brush' else handle,21,'wood',26,sy=.78)
            if k=='brush' and mass(q.lot)>.001:
                kind=names[int(np.argmax(q.lot))]
                r=(mass(q.lot)*1000*.36)**(1/3)
                self.lathe('pickup'+k,o,[(.1,0),(.82*r,.1*r),(r,.44*r),(.8*r,.9*r),(.2,1.4*r)],colors[kind],q.t,'wet',36)

    def fittings(self,b):
        self.box('board',b.block.p,369,306,25,wood,'wood',bevel=5)
        self.box('dish',b.dish.p,617,265,8,(.72,.777,.708),'ceramic',bevel=7,lip=9)
        rack=b.rack.p
        self.box('rail1',rack+V(0,-91,0),350,5,19,steel,'steel')
        self.box('rail2',rack+V(0,91,0),350,5,19,steel,'steel')
        for i in range(24):self.box('wire'+str(i),rack+V((i-11.5)*14.6,0,19),4,188,4,steel,'steel',bevel=.8)
    def scene(self,b):
        # Each cached entry is keyed by all inputs of its surface routine.
        # Quantitative temperatures are part of the key, even for fixed poses.
        cache=b.mesh_cache
        def group(k,state,fn,*args):
            prev=cache.get(k)
            if prev is None or prev[0]!=state:
                data=self.data
                self.data={}
                fn(*args)
                cache[k]=(state,self.data)
                self.data=data
            self.data.update(cache[k][1])
        group('fixture',(*b.block.p,*b.dish.p,*b.rack.p),self.fittings,b)
        group('tray',tuple(b.tray.p),self.box,'tray',b.tray.p,358,206,5,(.158,.18,.186),'steel',b.tray.t,5,7)
        def uniform(name,value):
            if name in self.data:
                p,f,c,t,mat=self.data[name]
                self.data[name]=p,f,c,np.full(len(t),value,'f'),mat
        uniform('tray',b.tray.t)
        for k in names+['bowl','jug']:
            q=b.b[k]
            extra=()
            if k=='bowl':extra=(b.crumb,b.wet,b.well,b.slip,b.chips.tobytes(),b.actor.p.tobytes() if b.actor else None)
            if k==E:extra=(b.beat,)
            if k==L:extra=(b.squeeze,)
            # Geometry and albedo are independent of the uniform material
            # temperature. Ceramic shells and handles remain at 21 C.
            group(k,(*q.p,q.a,*q.lot,*extra),self.vessel,q,b)
            uniform(k,q.t)
            if k==L:
                uniform('lemon_pulp',q.t)
                uniform('lemon_rind',q.t)
            if k in (B,'bowl'):
                for key in cache[k][1]:
                    if key.startswith('butter') and key!=B:uniform(key,q.t)
        for k in ('palm','cutter','knife','fingers','brush','spreader'):
            q=b.b[k]
            group(k,(*q.p,q.a,q.t,*q.lot,getattr(q,'flex',0.),b.state=='flour hands'),self.tool,b,k)
        for i,d in enumerate(b.drops):
            r=(mass(d.lot)*1000*.2387)**(1/3)
            if d.k==B:
                prep.butter_chip(self,'chip'+str(i),d.p,(mass(d.lot)*1000/(.92*6.6))**(1/3),d.t,d.index)
                continue
            if d.k==D:
                self.lathe('dust'+str(i),d.p,[(.02,-.4*r),(r,0),(.06,.31*r)],flour,d.t,'dry',11,sy=.58)
                continue
            self.lathe('drop'+str(i),d.p,[(.01,-1.22*r),(.82*r,-.55*r),(r,0),(.92*r,.5*r),(.01,1.1*r)],colors[d.k],d.t,'wet' if d.k in (M,A,L,'jug') else 'dry',12)
        group('grains',len(b.grains),prep.dusting,self,b,faces)
        if b.ball:
            q=b.ball
            group('paste',(*q.p,q.t,b.radius,b.height,b.fold,b.pat,b.gather,b.dough_flour,
                   tuple(tuple(pt) for pt in b.holes),tuple(vars(b.bend_state).values()) if b.bend_state else ()),prep.paste,self,b,faces)
        pending=getattr(b,'issued_meshes',None)
        if pending is not None:
            del b.issued_meshes
            if len(pending)!=len(b.pieces):raise RuntimeError('incomplete paired face exchange')
            for item in b.pieces:self.data.update(pending[item.index].result())
        elif getattr(b,'builders',None):
            # All material writers are stopped at this tick's barrier.
            # Each job owns separate output buffers. Preserve part order.
            for parts in b.builders.map(piece_mesh,b.pieces):
                self.data.update(parts)
        else:
            for piece in b.pieces:crumb.scone(self,piece)
        return self.data
def piece_mesh(piece):
    mesh=Mesh()
    crumb.scone(mesh,piece)
    return mesh.data

def surfaces(batch):
    if not hasattr(batch,"mesh_cache"):batch.mesh_cache={}
    return Mesh().scene(batch)

def publish_films(data):
    """Join disjoint triangle ranges for USD per surface shader. Keep the
    original part arrays and order for temperature, depth tests and IDs."""
    from .kernels import bounds
    groups={'wet':[],'clotted':[]}
    stage={}
    boxes={}
    spans={}
    for key,item in data.items():
        if key.startswith(('round','crown','melt_')) and key.endswith(('jam','cream')):
            groups[item[4]].append((key,item))
        else:
            stage[key]=item
    for mat,parts in groups.items():
        if not parts:continue
        name='service_'+mat
        vertices=[];triangles=[];colors=[]
        v=i=0
        for key,(p,f,c,t,_) in parts:
            boxes[key]=bounds(p)
            spans[key]=(name,v,len(p),i,len(f))
            vertices.append(p)
            triangles.append(f+v)
            colors.append(c)
            v+=len(p)
            i+=len(f)
        stage[name]=np.concatenate(vertices),np.concatenate(triangles),np.concatenate(colors),None,mat
    return stage,boxes,spans

def prepare_material(entries,rows,nv,nf):
    """Each worker owns its arrays and keeps the source vertices alive."""
    from .kernels import pack_parts,normals
    p,f,c,b=pack_parts(rows,nv,nf)
    parts={entry[0]:box for entry,box in zip(entries,b)}
    bounds=np.stack((b[:,0].min(0),b[:,1].max(0)))
    return (p,f,c,None,entries[0][1][4]),parts,bounds,normals(p,f),p*.001

def packed_films(data,pool):
    """Overlap the two material jobs with USD updates for crust and tools."""
    groups={'wet':[],'clotted':[]}
    stage={}
    spans={}
    ready={}
    for key,item in data.items():
        if key.startswith(('round','crown','melt_')) and key.endswith(('jam','cream')):
            groups[item[4]].append((key,item))
        else:
            stage[key]=item
    for mat,parts in groups.items():
        if not parts:continue
        name='service_'+mat
        rows=[]
        v=i=0
        for key,(p,f,c,t,_) in parts:
            assert (p.flags.c_contiguous and f.flags.c_contiguous and c.flags.c_contiguous
                    and p.dtype==c.dtype==np.float32 and f.dtype==np.int32
                    and p.shape==c.shape==(len(p),3) and f.shape==(len(f),3) and len(p))
            spans[key]=(name,v,len(p),i,len(f))
            rows.append((len(p),len(f),p.ctypes.data,f.ctypes.data,c.ctypes.data))
            v+=len(p)
            i+=len(f)
        stage[name]=None
        ready[name]=pool.submit(prepare_material,parts,rows,v,i)
    return stage,spans,ready
