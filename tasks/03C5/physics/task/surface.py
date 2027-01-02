"""Live boundary tessellation. All geometry and thermometry share these arrays."""
from model import *
from serving import RX, RY, shell
from functools import lru_cache
import collections
from finish import fracture, soften, contact_skin, wet_surface

@lru_cache(None)
def grid(n,m,closed=True):
    a=np.arange(n*m).reshape(n,m)
    b=np.roll(a,-1,axis=1)
    if not closed:a=a[:,:-1];b=b[:,:-1]
    return np.vstack([np.stack([a[:-1],b[:-1],b[1:]],-1).reshape(-1,3),np.stack([a[:-1],b[1:],a[1:]],-1).reshape(-1,3)]).astype('i')
@lru_cache(None)
def perimeter(n,m):
    q=np.arange(n*m).reshape(n,m)
    return np.r_[q[0,:-1],q[:-1,-1],q[-1,:0:-1],q[:0:-1,0]]

def ring(r,z,n=64):
    a=np.arange(n)*2*pi/n
    return np.stack(np.broadcast_arrays(np.cos(a)*np.asarray(r)[:,None],np.sin(a)*np.asarray(r)[:,None],np.asarray(z)[:,None]),-1)
@lru_cache(None)
def unit(n,m):
    u=np.linspace(-pi/2+.005,pi/2-.005,m)
    return ring(np.cos(u),np.sin(u),n).reshape(-1,3),grid(m,n)
def length(x):return np.sqrt((x*x).sum(-1))

from kernels import film_faces
cream=[.93,.84,.61];white=[.76,.765,.715];steel=[.57,.59,.59];walnut=[.156,.055,.018]
class Surface:
    def __init__(self,bulk=False):
        # Bulk samples preserve the R57 2 mm hydraulic support. The sensor
        # skin resolves pores, pectin folds and the wet contact within it.
        self.bulk=bulk
        self.contact_only=False
        self._crumb_key=None
        self._crumb_mesh={}
        self._apple_key=None
        self._hardware_key=None
        self._building_tools=False
        self._skin=None
        self._plates={}
        self._underlay={}
        self._plated=False
        self.skin_delta=(0.,0.)
        self._owner_index=False
        self._basis={}
        self._pattern={}
        self._chips={}
        self._relief={}
        self._trim=None
        self._rind={}
        self._speckle={}
        self._tissue_work={}
        self._slices=None
        self._slice_packed={}
        self.data=collections.defaultdict(list)
        self.g=np.random.default_rng(731)
    def mesh(self,tag,v,f,c,t=21):
        v=np.asarray(v).reshape(-1,3)
        if self._building_tools:self._tool_refs[tag].append(self._solid)
        self.data[tag].append((v,np.asarray(f).reshape(-1,3),np.broadcast_to(c,v.shape),np.broadcast_to(t,(len(v),))))
    def patch(self,tag,p,col,t=21,closed=True):
        self.mesh(tag,p,grid(*p.shape[:2],closed),col,t)
    def lathe(self,tag,b,profile,col,t=21,n=72):
        p=ring(*V(profile).T,n)
        self.patch(tag,point(b,p),col,t)
    def grains(self,tag,p,r,c,t=21,n=8,m=6,fuzz=.06,yaw=None,square=1.):
        if not len(p):return
        p=np.asarray(p);k=len(p)
        verts,f=unit(n,m)
        if not self.bulk and yaw is not None and tag in ('grist','fines','flour','salt','butter','sugar'):
            from optics import queue
            return queue(self,tag,p,r,c,t,verts,f,yaw)
        if not self.bulk and tag in ('freckles','caster','bubbles'):
            # Keep the exact relief and PCG64 progression. Centres, masses,
            # radii and temperatures always come from the current solve.
            start=self.g.bit_generator.state
            key=(tag,k)
            cached=self._speckle.get(key)
            if cached is None or cached[0]!=start:
                draw=1+fuzz*self.g.uniform(-1,1,(k,len(verts),1))
                faces=f[None]+np.arange(k,dtype='i')[:,None,None]*len(verts)
                cached=start,draw,faces,self.g.bit_generator.state
                if len(self._speckle)>24:self._speckle.clear()
                self._speckle[key]=cached
            _,draw,faces,self.g.bit_generator.state=cached
            v=verts[None]*np.broadcast_to(r,p.shape)[:,None]
            v*=draw
            v+=p[:,None,:]
            self.mesh(tag,v,faces,c,np.repeat(np.broadcast_to(t,(k,)),len(verts)))
            return
        v=np.sign(verts)*np.abs(verts)**square
        v=v[None]*np.broadcast_to(r,p.shape)[:,None]
        if fuzz:
            relief=self.g.uniform(-1,1,(*v.shape[:2],1))
            if tag in ('grist','fines','butter','salt','flour','sugar') and yaw is not None:
                # Correlated chips and split planes, exposed yellow interiors
                # and darker toasted ridges. No per-frame texture noise.
                coord=verts[None]
                phase=yaw[:,None,None]+np.arange(k)[:,None,None]*2.399
                ridge=np.sin(4.2*coord[...,0:1]+phase)*np.cos(5.9*coord[...,2:]+phase)
                cleft=np.maximum(0.,np.cos(6.4*coord[...,1:2]+phase+2.1*coord[...,2:]))**5
                relief=.34*relief+.72*ridge-.69*cleft
                v[...,2]+=.12*v[...,1]*np.cos(phase[:,:,0])
                v[...,0]+=.22*v[...,2]*np.sin(phase[:,:,0])
                v[...,1]+=.16*v[...,0]*np.cos(phase[:,:,0])
            v*=1+fuzz*relief
        if tag=='oats' and not self.bulk:
            # Rolled flakes thin at the ends and curl across the crease.
            ax,across=verts[:,0],verts[:,1]
            v[:,:,2]+=.00027*across**2+.00018*ax**2*np.sin(7*yaw[:,None])
            v[:,:,1]*=1-.145*ax[None,:]+.052*np.sin(9*ax[None,:]+yaw[:,None])
        if yaw is not None:
            co=np.cos(yaw)[:,None];si=np.sin(yaw)[:,None]
            v[:,:,0],v[:,:,1]=v[:,:,0]*co-v[:,:,1]*si,v[:,:,0]*si+v[:,:,1]*co
        v+=p[:,None,:]
        if self.contact_only:
            self.data[tag].append((v.reshape(-1,3),))
            return
        faces=f[None]+np.arange(k,dtype='i')[:,None,None]*len(verts)
        color=np.broadcast_to(c,p.shape)[:,None,:]*np.ones((1,len(verts),1))
        if tag=='oats' and not self.bulk:
            hue=1+.063*np.sin(5*yaw[:,None]+13*across+.46*ax)+.035*np.cos(9*ax)
            color*=hue[...,None]
        if fuzz and tag in ('grist','fines','butter','salt','flour','sugar') and yaw is not None:
            color*=1.-relief*V([.115,.195,.26])
        self.mesh(tag,v,faces,color.reshape(-1,3),np.repeat(np.broadcast_to(t,(k,)),len(verts)))
    def oval(self,tag,b,off,r,c,t=21,shape=1.):
        v,f=unit(24,15)
        self.mesh(tag,point(b,off+np.sign(v)*abs(v)**shape*r),f,c,t)
    def bar(self,tag,b,p,q,r,col,t=21,n=14):
        p,q=V(p),V(q);d=(q-p)/length(q-p)
        e=np.cross(d,xyz(0,0,1) if abs(d[2])<.8 else xyz(0,1))
        e/=length(e);h=np.cross(d,e)
        a=np.arange(n)*2*pi/n
        off=np.cos(a)[:,None]*e+np.sin(a)[:,None]*h
        ra,rb=np.broadcast_to(r,(2,))
        v=np.stack([p+off*.00005,p+ra*off,q+rb*off,q+.00005*off])
        self.patch(tag,point(b,v),col,t)
    def rect(self,tag,b,L,H,R,z0,z1,col,t=21):
        a=np.linspace(0,pi/2,10)
        def pts(r,z):
            p=np.vstack([np.column_stack([i*(L/2-R)+r*np.cos(a+j*pi/2),k*(H/2-R)+r*np.sin(a+j*pi/2),np.full(10,z)]) for j,(i,k) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)])])
            return p
        s=min((z1-z0)/4,R*.3,.003)
        p=V([pts(R-s,z0),pts(R,z0+s),pts(R,z1-s),pts(R-s,z1)])
        self.patch(tag,point(b,p),col,t)
        f=V([[40,j,(j+1)%40] for j in range(40)])
        for j in (0,-1):self.mesh(tag,point(b,np.vstack([p[j],xyz(z=p[j,0,2])])),f if j else f[:,::-1],col,t)
    @staticmethod
    def pack(items):
        ps,fs,cs,ts=zip(*items)
        idx=np.cumsum([0]+[len(p) for p in ps[:-1]])
        v=np.empty((sum(map(len,ps)),3),'f')
        start=0
        for piece in ps:
            np.add(piece,O,out=v[start:start+len(piece)],casting='unsafe')
            start+=len(piece)
        if len(fs)==1:f=np.ascontiguousarray(fs[0],dtype='i')
        else:
            f=np.empty((sum(map(len,fs)),3),'i')
            start=0
            for faces,i in zip(fs,idx):
                np.add(faces,i,out=f[start:start+len(faces)],casting='unsafe')
                start+=len(faces)
        c=np.empty_like(v)
        start=0
        for color in cs:
            np.clip(color,.002,1.,out=c[start:start+len(color)],casting='unsafe')
            start+=len(color)
        return v,f,c,np.concatenate(ts)

    def pack_slices(self,k,g):
        cached=self._slice_packed.get(k)
        if cached is not None and cached[0] is g:return cached[1]
        if self.bulk:return self.pack(g)
        if k not in ('flesh','cut','fibres','serum'):
            packed=self.pack(g)
            self._slice_packed[k]=(g,packed)
            return packed
        from optics import pack_tissue
        out=pack_tissue(g,O,cached)
        self._slice_packed[k]=(g,out)
        return out

    def solid_surfaces(self,b):
        # Only the optical tessellation has a spatial resolution. Never
        # approximate a position, support, solver field, or a contact input.
        # Wet, saturated fruit has no further unsaturated colour terms.
        # Rebuild on any mechanical change, loss of saturation, boiling,
        # or cumulative change of one float32 strain unit or 0.24 um glaze
        # depth (about one world-space USD point ULP at the serving bench).
        h=b.h
        coat=h.juice+.61*b.syrup.wet
        plated=(b.service is not None and b.served.any() and not b.syrup.dry.any()
                and (h.juice>=1.68).all() and (coat>=1.9).all() and h.ta.max()<=88
                and (h.soft>.025).all())
        self.skin_delta=(0.,0.)
        key=None
        if plated:
            key=tuple(x.tobytes() for x in (b.cores,b.peel,b.flesh.p,b.flesh.owner,b.served,b.turn,
                       b.spin,b.pitch,b.service.axis[:48],b.service.damage[:48],b.ring,b.index))
            depth=np.minimum(.00088,.00029*coat)
            if self._plated and self._apple_key==key:
                strain=abs(h.soft-self._strain).max()
                film=abs(depth-self._depth).max()
                if strain<=np.finfo('f').eps and film<=.24e-6:
                    self.skin_delta=(float(strain),float(film))
                    self.g.bit_generator.state=self._apple_rng
                    return
            self._strain=h.soft.copy()
            self._depth=depth
        elif b.service is None and not h.juice.any():
            key=tuple(x.tobytes() for x in (b.cores,b.peel,b.flesh.p,b.turn,b.spin,b.syrup.dry,
                        b.syrup.parent,b.syrup.wet,b.L['sweet'].p,h.soft,h.ta))
            if key==self._apple_key:
                self.g.bit_generator.state=self._apple_rng
                return
        self._skin=None
        self._apple_key=key
        self._plated=plated
        if key is None:
            self.apples(b)
            return
        prev=self.data
        self.data=collections.defaultdict(list)
        self.apples(b)
        self._apple_mesh={k:self.pack_slices(k,g) for k,g in self.data.items()}
        self._apple_rng=self.g.bit_generator.state
        if plated:
            # The fine support uses the original double-precision vertices.
            self._contact={k:self.data[k] for k in ('flesh','cut','serum','fibres')}
        self.data=prev

    def hardware(self,b):
        # One geometric description in each body's own frame. Reuse only
        # its tessellation, always apply the latest solved pose to it.
        keys={k:obj.x.tobytes() for k,obj in b.b.items()}
        if self._hardware_key is None:
            self._tool_refs=collections.defaultdict(list)
            self._solid=None
            self._building_tools=True
            self.equipment(b)
            self.tools(b)
            self._building_tools=False
            self._hardware={k:self.pack(g) for k,g in self.data.items()}
            self._local={}
            for tag,groups in self.data.items():
                parts=collections.defaultdict(list);start=0
                for key,(p,*_) in zip(self._tool_refs[tag],groups):
                    stop=start+len(p)
                    if key:
                        x=held(b,key)
                        parts[key].append((slice(start,stop),(p-x[:3])@rot(*x[3:])))
                    start=stop
                self._local[tag]=parts
            self.data.clear()
        elif keys!=self._hardware_key:
            for tag,parts in self._local.items():
                changed=[k for k in parts if self._hardware_key[k]!=keys[k]]
                if not changed:continue
                v,f,c,t=self._hardware[tag]
                v=v.copy()
                for k in changed:
                    for indices,local in parts[k]:v[indices]=point(held(b,k),local)+O
                self._hardware[tag]=(v,f,c,t)
        self._hardware_key=keys
        for tag,(v,f,c,t) in self._hardware.items():
            if tag=='tray':t=np.full(len(v),b.h.pan)
            if tag in ('stoneware','rim'):t=np.full(len(v),b.h.wall)
            yield tag,v,f,c,t.astype('f',copy=False)

    def solve_clusters(self,b):
        # Runs on one independent CPU worker while the cut faces are
        # evaluated. No USD or mutable simulation writes on this worker.
        from optics import assemble,deposit_coating
        self.data.clear()
        self._owner_index=True
        self._particles=collections.defaultdict(list)
        self.topping(b)
        wet=b.films is not None
        meshes=dict(assemble(self,O,wet))
        z=None
        if wet:
            z=contact_skin(self.data)
            deposit_coating(z,self.coating)
        return meshes,self.coating,z

    def build(self,b,indexed=False,project=None):
        self.data.clear()
        self.g=np.random.default_rng(731)
        h=b.h
        if self.bulk:
            self.equipment(b)
            self.tools(b)
            self.apples(b)
            self.topping(b)
            self.cream(b)
        else:
            yield from self.hardware(b)
            # Main clusters have their own independent seeded geometry.
            # Oats retain the original post-apple random stream below.
            ck=tuple(x.tobytes() for x in (b.rub,b.crag,b.pressure,b.oid,
                h.gold,h.melt,h.dry,*(b.L[k].p for k in b.crumbs)))
            if b.films is not None:ck+=(b.L['oats'].p.tobytes(),)
            # Until rubbing, the connected butter billet is a separate
            # surface. Knife penetration must not regenerate dry grains.
            billet=not b.rub[b.offsets['butter']:].any()
            ck+=(billet,)
            ck+=(b.films is not None,)
            if b.service is not None:
                ck+=(b.service.damage[48:].tobytes(),b.service.threshold[48:].tobytes())
            if not hasattr(self,'_clusters'):
                from concurrent.futures import ThreadPoolExecutor
                self._clusters=Surface()
                self._pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='crumb')
            pending=self._pool.submit(self._clusters.solve_clusters,b) if self._crumb_key!=ck else None
            if project is not None:
                # FIFO behind the aggregate solver. No access to the
                # apple cache, lens object or USD from this CPU worker.
                self.projected=project(self._pool,pending,None if pending else self.coating)
            self.solid_surfaces(b)
            if pending is not None:
                self._crumb_mesh,self.coating,self._crumb_support=pending.result()
                self._skin=None
                self._crumb_key=ck
            self._owner_index=True
            if billet:
                billet_key=(b.deep.tobytes(),b.split.tobytes(),b.L['butter'].p.tobytes())
                if getattr(self,'_billet_key',None)!=billet_key or 'butter' not in self._crumb_mesh:
                    self.billet(b,[.92,.698,.264])
                    v,f,c,j=self.pack(self.data.pop('butter'))
                    self._crumb_mesh['butter']=(v,f,c,j.astype('i',copy=False))
                    self._billet_key=billet_key
            oat_key=(b.oid.tobytes(),b.L['oats'].p.tobytes(),h.gold[b.oid].tobytes(),self.g.bit_generator.state)
            if getattr(self,'_oat_key',None)!=oat_key:
                self.oat_topping(b)
                self._oat_key=oat_key
                self._oat_data={k:self.data.pop(k) for k in ('oats','oatFold')}
                self._oat_rng=self.g.bit_generator.state
            else:self.g.bit_generator.state=self._oat_rng
            self.data.update(self._oat_data)
            if pending is not None and b.films is not None:
                # Same max reduction as the other solids, before projection.
                from kernels import support
                for parts in self._oat_data.values():
                    for v,*_ in parts:support(self._crumb_support,v,plates)
            self._owner_index=False
            for key in ('oats','oatFold'):
                if key in self.data:
                    v,f,c,j=self.pack_slices(key,self.data.pop(key))
                    self._crumb_mesh[key]=(v,f,c,j.astype('i',copy=False))
            # A stationary full cream cup is independent of peeling and
            # slicing. Invalidate on actual cup, payload or ownership change.
            cream=b.L['cream']
            if b.films is None and not cream.free.any() and (cream.owner=='cream').all():
                fixed=tuple(x.tobytes() for x in (held(b,'cream'),cream.p,cream.origin,cream.m))
                old=getattr(self,'_pool_surface',None)
                if old is None or old[0]!=fixed:
                    self.cream(b)
                    if 'creamDrops' in self.data or 'creamPool' not in self.data:
                        self._pool_surface=None
                    else:self._pool_surface=fixed,self.data['creamPool'],self.pool_ml
                else:
                    _,self.data['creamPool'],self.pool_ml=old
            else:self.cream(b)
        for tag,items in self.data.items():
            if tag in ('creamDrops','creamFilm'):continue
            v,f,c,t=self.pack_slices(tag,items)
            if not self.bulk and tag in ('flesh','cut','serum','fibres'):
                t=t.astype('i',copy=False)
                yield tag,v,f,c,t if indexed else h.ta.astype('f').take(t)
            else:yield tag,v,f,c,t.astype('f',copy=False)
        if self._apple_key is not None:
            for tag,(v,f,c,t) in self._apple_mesh.items():
                if tag in ('flesh','cut','serum','fibres'):
                    t=t.astype('i',copy=False) if indexed else h.ta.astype('f').take(t)
                else:t=t.astype('f',copy=False)
                yield tag,v,f,c,t
        # Refresh every vertex from the current solver field, including
        # stationary aggregates. Slot 480 is the unbroken butter billet.
        active=np.r_[h.tc,b.butterT].astype('f')
        for tag,(v,f,c,j) in self._crumb_mesh.items():
            yield tag,v,f,c,j if indexed else active.take(j)
        for tag in ('creamDrops','creamFilm'):
            if tag in self.data:
                groups=self.data[tag]
                if tag=='creamFilm' and not self.bulk:
                    # Stationary liquid still exchanges heat. Only reuse
                    # geometry when the actual film objects are unchanged.
                    identity=tuple(self._plates[j] for j,f in enumerate(b.films) if f.ids and j in self._plates)
                    old=getattr(self,'_film_mesh',None)
                    if old and len(identity)==len(groups)==len(old[0]) and all(
                            x is y for x,y in zip(identity,old[0])):
                        v,f,c=old[1]
                        t=np.concatenate([part[3] for part in groups])
                    else:
                        v,f,c,t=self.pack(groups)
                        self._film_mesh=identity,(v,f,c)
                else:v,f,c,t=self.pack(groups)
                yield tag,v,f,c,t.astype('f',copy=False)

    def equipment(self,b):
        neutral=pose(D)
        self.rect('stone',neutral,1.37,1.036,.046,-.046,0,[.44,.44,.413])
        for x in (-.618,.618):
            for y in (-.452,.452):self.bar('steel',neutral,[x,y,-.91],[x,y,-.046],.025,steel)
        board=pose(xyz(-.38,-.105,0))
        self.rect('wood',board,.504,.37,.036,0,.018,[.44,.25,.112])
        for k in ('fruit','mix'):
            self._solid=k
            x=held(b,k)
            self.lathe('china',x,[(0,0),(.069,0),(.082,.003),(.092,.009),(.101,.019),(.109,.039),(.118,.081),(.118,.085),(.116,.087),(.113,.085),(.104,.04),(.098,.022),(.086,.011),(.075,.006),(0,.006)],[.65,.735,.703])
            self.lathe('trim',x,[(.116,.084),(.1186,.085),(.118,.087),(.115,.0875),(.112,.086)],[.065,.20,.225])
        for k,(_,r,z) in cups.items():
            self._solid=k
            self.lathe('china',held(b,k),[(0,0),(.78*r,0),(.88*r,.004),(r,z-.002),(r,z),(.98*r,z+.001),(.94*r,z),(.81*r,.006),(0,.004)],white)
        self._solid=None
        for i,p in enumerate(plates):
            self.lathe('porcelain',pose(p),[(0,0),(.059,0),(.066,.002),(.079,.008),(.094,.026),(.095,.029),(.093,.031),(.09,.03),(.078,.015),(.066,.007),(0,.005)],[.845,.828,.746])
            self.lathe('trim',pose(p),[(.093,.031),(.091,.0315),(.09,.0303)],[.095,.222,.241])
        self._solid='tray'
        pan=held(b,'tray')
        self.rect('tray',pan,.331,.279,.016,0,.003,[.156,.174,.18],b.h.pan)
        for x in (-1,1):
            self.bar('tray',pan,[x*.163,-.131,.005],[x*.163,.131,.005],.004,steel,b.h.pan)
            self.bar('tray',pan,[-.153,x*.136,.005],[.153,x*.136,.005],.004,steel,b.h.pan)
        self._solid='dish'
        dish=held(b,'dish')
        self.lathe('stoneware',dish,[(0,0),(.096,0),(.104,.001),(.112,.006),(.116,.018),(.122,.053),(.123,.057),(.122,.059),(.119,.060),(.116,.059),(.115,.055),(.109,.016),(.105,.01),(.101,.007),(0,.006)],[.69,.525,.307],b.h.wall,120)
        self.lathe('rim',dish,[(.1225,.054),(.124,.056),(.123,.059),(.12,.0606),(.117,.0605),(.115,.058)],[.232,.103,.047],b.h.wall,120)
        for i in (-1,1):self.oval('stoneware',dish,xyz(i*.125,0,.051),[.019,.038,.0055],[.63,.47,.27],b.h.wall,.73)
    def tools(self,b):
        for k in ('peeler','blade','corer','probe','fork','spoon','glove'):
            self._solid=k
            x=held(b,k);metal='cutlery'
            if k=='glove':
                # food-safe blue silicone fingertip fixture
                tint=[.055,.235,.264]
                self.oval('silicone',x,[.007,0,.084],[.046,.042,.033],tint,29,.79)
                for j in range(4):
                    z=.005+abs(j-1.6)*.004
                    p=xyz(-.022+j*.015,.006*sin(3*j),z)
                    self.bar('silicone',x,p,p+xyz(.001,.015,.068),[.007,.010],tint,29)
                    self.oval('silicone',x,p,[.007,.007,.009],tint,29)
                self.bar('silicone',x,[.02,-.023,.014],[.043,-.012,.077],[.009,.017],tint,29)
                continue
            if k=='peeler':
                for j in (-1,1):
                    self.bar(metal,x,[0,0,.022*j],[.025,0,.009*j],.003,steel)
                self.bar(metal,x,[0,0,-.022],[0,0,.022],.0016,steel)
                self.bar(metal,x,[.004,0,-.022],[.004,0,.022],.0016,steel)
                self.oval('silicone',x,[.081,0,0],[.063,.011,.01],[.045,.103,.087],shape=.65)
            if k=='blade':
                outline=V([[-.061,.008],[-.047,.004],[.006,0],[.063,.001],[.063,.034],[-.037,.030],[-.054,.019],[-.061,.008]])
                v=V([[[u,y,z] for u,z in outline] for y in (-.001,.001)])
                self.patch(metal,point(x,v),steel,closed=False)
                for p in v:self.mesh(metal,point(x,p),[[0,i,i+1] for i in range(1,6)],steel)
                self.oval('woodtool',x,[.112,0,.035],[.055,.01,.012],walnut,shape=.56)
                for s in (.083,.112,.141):self.bar(metal,x,[s,-.0102,.035],[s,.0102,.035],.002,steel)
            if k=='corer':
                self.lathe(metal,x,[(.0105,0),(.0112,.002),(.0112,.096),(.010,.098),(.010,0)],steel)
                self.oval('woodtool',x,[0,0,.129],[.014,.014,.039],walnut,shape=.6)
            if k=='probe':
                self.lathe(metal,x,[(.0001,0),(.004,.03),(.005,.101),(.001,.108)],steel)
                self.oval('woodtool',x,[0,0,.13],[.01,.012,.044],walnut,shape=.52)
            if k=='fork':
                for i in range(4):
                    p=xyz(-.021,.007*(i-1.5),.001)
                    self.bar(metal,x,p,p+xyz(.037,0,.006),[.00078,.0022],steel)
                self.oval(metal,x,[.018,0,.009],[.012,.014,.0027],steel,shape=.7)
                self.bar(metal,x,[.023,0,.01],[.096,0,.045],[.004,.005],steel)
                self.oval(metal,x,[.113,0,.052],[.049,.008,.005],steel,shape=.71)
            if k=='spoon':
                a=np.arange(84)*2*pi/84
                r=np.linspace(.0007,1,26)[:,None]
                sx=r*RX*np.cos(a);sy=r*RY*np.sin(a)
                v=np.stack([sx,sy,shell(sx,sy)],2)
                interior=v+xyz(z=.001)
                self.patch(metal,point(x,interior),steel)
                self.patch(metal,point(x,v[::-1]),steel)
                self.patch(metal,point(x,np.stack([v[-1],interior[-1]])),steel)
                self.bar(metal,x,[-.050,0,.003],[-.094,0,.096],[.006,.004],steel)
                self.bar(metal,x,[-.094,0,.096],[-.188,0,.138],[.004,.009],steel)
                self.oval(metal,x,[-.191,0,.14],[.013,.010,.005],steel)
    def apples(self,b):
        h=b.h;g=np.random.default_rng(736)
        # Store parent indices instead of cached temperatures on served fruit.
        tissue=np.arange(48,dtype='i') if not self.bulk else h.ta
        # Offcuts, seeds and peel have no dependence on the turning flesh.
        # Preserve both independent streams for the later grains and fibres.
        key=(b.cores.tobytes(),b.peel.tobytes())
        if not self.bulk and self._trim is not None and key==self._trim[0]:
            _,parts,g.bit_generator.state,self.g.bit_generator.state=self._trim
            self.data.update(parts)
        else:
            for i,p in enumerate(P):
                c=b.cores[i];r=R[i]
                def fruit(angle,phi,rho,skin=0):
                    # Five carpels deform both the peel and the flesh beneath it.
                    spread=(1+.026*np.sin(5*angle+i+.4*phi)+.013*np.cos(3*angle-phi+i)+.052*np.sin(phi))
                    outer=(r-.0013)*np.cos(phi)*spread
                    radius=.0102+rho*(outer-.0102)+skin*np.cos(phi)
                    z=.038+(.0391+skin)*np.sin(phi)-.005*(1-rho)*np.sin(phi)**5+.00065*np.sin(angle*3+i)*rho
                    return np.stack(np.broadcast_arrays(radius*np.cos(angle),radius*np.sin(angle),z),-1)
                # Skin profile and dimple cells depend on the apple, not the
                # blade. A missing skin changes the later random stream.
                start=g.bit_generator.state
                old=self._rind.get(i)
                if old is None or old[0]!=start:
                    a,t=np.meshgrid(np.arange(120)*pi/60,np.linspace(-1.30,1.30,60))
                    pts=(fruit(a,t,1,.00128)+p).reshape(-1,3)
                    frac=((1.3-t)/2.6*8)
                    seg=np.clip((np.floor(frac)*24+a*12/pi).astype(int),0,191).ravel()
                    cv=.98+.105*np.sin(a*6+t*3+i)+.065*np.cos(a*22+t*6)+g.normal(0,.052,a.shape)
                    col=cv[...,None]*V([.245+i*.029,.472,.038])
                    col+=np.maximum(0,np.sin(t*3+a*2))[...,None]*V([.073,.043,.008])
                    blank=g.bit_generator.state
                    spots=np.flatnonzero(g.random(len(pts))<.08)
                    old=start,pts,seg,col.reshape(-1,3),blank,spots,g.bit_generator.state
                    self._rind[i]=old
                _,pts,seg,col,blank,spots,painted=old
                peeled=sat(b.peel[i][seg]/.009)
                f=grid(60,120)
                # Same ordered sum and threshold as the three-corner mean.
                f=f[(peeled[f[:,0]]+peeled[f[:,1]]+peeled[f[:,2]])/3<.53]
                g.bit_generator.state=painted if len(f) else blank
                if len(f):
                    self.mesh('skin',pts,f,col,19.)
                    ix=spots[peeled[spots]<.5]
                    self.grains('freckles',pts[ix],[.00035,.00035,.00032],[.62,.67,.20],19,5,4)
                # Peel ribbon is parameterized by the same 192 work cells as the cutting shoe.
                loose=np.where(b.peel[i]>.009)[0]
                if len(loose)>1:
                    ll=loose[:,None];a=ll*(pi/12)+i
                    y=np.linspace(-.0065,.0065,5)
                    rr=.043+.009*np.sin(2.7*a)+y
                    v=np.stack(np.broadcast_arrays(rr*np.cos(a),rr*np.sin(a),.0007+ll*.000061+.003*(1+np.sin(3*a+y*250))),-1)
                    self.patch('peel',v+p+xyz(y=-.082),[.264,.51,.037],19,False)
                cp=pose(c)
                self.lathe('pith',cp,[(0,.004),(.009,.004),(.010,.016),(.0095,.023),(.008,.037),(.010,.057),(.010,.070),(0,.071)],[.648,.505,.249],19,36)
                self.bar('stem',cp,[0,0,.069],[.003,.003,.083],[.0024,.0016],walnut,19)
                for j in range(5):
                    off=rot(2*pi*j/5+i)@xyz(.0081,0,.035+.004*sin(j*4))
                    self.oval('seeds',cp,off,[.0025,.0023,.0046],[.094,.035,.007],19)
            if not self.bulk:
                self._trim=key,dict(self.data),g.bit_generator.state,self.g.bit_generator.state
        # vectorized bounded surfaces of individually tracked sectors, with common cut planes
        n=48;owner=b.flesh.owner;ang=b.ring
        A=b.index
        l=b.turn;az=b.spin
        aa=np.cos(az);ss=np.sin(az)
        ph=np.clip(l,0,1)*pi/2
        beta=ang*(1-l)
        # Use proper rotations from upright sector through roll onto cut face
        if not self.bulk:
            from optics import optical_sector,state,sector_faces,selected_faces,parent_cells
            self._state=state(b)
            self._part=0
        def meshpart(phi,rho,theta,tag,shade):
            shape=phi.shape
            upper=tag=='cut' and np.ndim(theta)==0 and theta>0
            if not self.bulk:
                v,col,glass,glaze=optical_sector(self,b,phi,rho,theta,shade,g,upper)
                film_g=self._state[:,3,None,None]
            else:
                a=ang[:,None,None]+theta
                i=A[:,None,None]
                r=(R[A]-.0013)[:,None,None]
                spread=1+.026*np.sin(5*a+i+.4*phi)+.013*np.cos(3*a-phi+i)+.052*np.sin(phi)
                radius=.0102+rho*(r*np.cos(phi)*spread-.0102)
                x=radius*np.cos(a);y=radius*np.sin(a);z=.038+.0391*np.sin(phi)-.005*(1-rho)*np.sin(phi)**5+.00065*np.sin(a*3+i)*rho
                raw=np.stack([x,y,z],-1)
                loc=np.stack([radius*np.cos(theta)-.023,radius*np.sin(theta),z-.038],-1)
                raw=np.einsum('nij,nklj->nkli',V([rot(u) for u in beta]),loc)
                # Cyclic rotation takes the longitudinal direction into the plane of the dish
                co=np.cos(ph)[:,None,None];si=np.sin(ph)[:,None,None]
                x=raw[...,0]*co+raw[...,2]*si
                z=-raw[...,0]*si+raw[...,2]*co
                y=raw[...,1]*co-z*si
                z=raw[...,1]*si+z*co
                s=h.soft[:,None,None]
                x,y,z=b.flesh_shape(x,y,z)
                v=np.stack([x*aa[:,None,None]-y*ss[:,None,None],x*ss[:,None,None]+y*aa[:,None,None],z],-1)
                v+=(1-l[:,None,None,None])*np.column_stack([.023*np.cos(ang),.023*np.sin(ang),np.full(n,.038)])[:,None,None,:]
                if b.service is not None and b.pitch.any():
                    # Rotation of the support plane follows the tipping shell.
                    Q=V([rot(a,t)@rot(-a) for a,t in zip(b.service.axis[:48],b.pitch)])
                    v=np.einsum('nij,nklj->nkli',Q,v)
                v+=b.flesh.p[:,None,None,:]
                # Optical depth and coat thickness depend on the local water and
                # solute fields. Grain follows longitudinal material coordinates.
                phase=ang[:,None,None]+i*1.37
                if not self.bulk and b.service is not None:
                    soften(b,v,x,rho,theta,phase)
                film_g=(h.juice+.61*b.syrup.wet)[:,None,None]
                wet=sat(film_g/.98)
                if self.contact_only:
                    self.data[tag].append((v.reshape(-1,3),))
                    if not (upper and film_g.max()>.001):return
                    # The fibre coordinates below use an independent RNG.
                    col=np.zeros_like(v)
                    amber=np.zeros_like(x)
                else:
                    vein=np.sin(1360*y+1.9*np.sin(92*x+phase)+phase)
                    pulp=np.sin(421*x+phase+2*np.sin(438*y))*np.sin(579*y+phase)
                    amber=wet*(.42+.22*np.sin(136*x+phase)+.16*np.cos(y*350)+.1*vein+.10*pulp)
                    col=(1-s[...,None])*V([.801,.814,.476])+s[...,None]*V([.84,.622,.319])
                    col=col-amber[...,None]*V([.209,.27,.179])
                    col*=((shade+.047*vein+.047*pulp+g.normal(0,.043,v.shape[:3]))[...,None])
            N=shape[0]*shape[1]
            if self.bulk:
                f=grid(*shape,False)[None]+(np.arange(48)*N)[:,None,None]
                if upper or tag=='pith':f=f[...,::-1]
            else:f=sector_faces(*shape,upper or tag=='pith')
            if not self.bulk:
                # Both faces exist in the material coordinates. While the
                # sectors are bonded, the two coinciding inner walls cannot
                # be seen. At separation expose both matching cross sections.
                radial=tag=='cut' and np.ndim(theta)==0
                if tag=='pith':tag='cut'
                show=(b.turn!=0) if radial else np.ones(48,bool)
                # Only the free surface of the wet cut is exposed. The
                # double precision substrate remains in the contact map.
                if upper:show=show & (film_g[:,0,0]<=.001)
                skin=f if show.all() else selected_faces(*shape,upper,show.tobytes())
            else:skin=f
            if not self.contact_only:self.mesh(tag,v,skin,col.reshape(-1,3),np.repeat(tissue,N) if self.bulk else parent_cells(N))
            if upper and film_g.max()>.001:
                # An adhering glaze with drainage towards the low edges.
                # Redistribute a fraction of the actual film volume over
                # this face. The balance soaks into the other cut surfaces.
                if self.bulk:
                    axis=np.tile([0.,0.,1.],(48,1))
                    if b.service is not None and b.pitch.any():axis=Q[:,:,2]
                    flow=(.66+.23*np.sin(211*x+302*y)+.11*np.cos(367*x-94*y+i))
                    depth=np.minimum(.00088,film_g*.00029)*flow
                    glass=v+axis[:,None,None,:]*depth[...,None]
                    glaze=col*(1-amber[...,None]*V([.07,.15,.22]))
                else:
                    axis=self._state[:,11:18:3]
                wetmask=film_g[:,0,0]>.001
                wetfaces=f[wetmask] if self.bulk else selected_faces(*shape,True,wetmask.tobytes())
                if not self.bulk:
                    # Close the glaze around the wetted rim, down to the
                    # original cut boundary. No duplicate sheet underneath.
                    edge=perimeter(*shape)
                    wet=np.flatnonzero(film_g[:,0,0]>.001)
                    ids=(wet[:,None]*N+edge[None,:]).ravel()
                    vv=np.vstack((glass.reshape(-1,3)[ids],v.reshape(-1,3)[ids]))
                    edgecol=np.vstack((glaze.reshape(-1,3)[ids],col.reshape(-1,3)[ids]))
                    side=grid(2,len(edge))[None,:,:]
                    side=side%len(edge)+(side//len(edge))*len(ids)+np.arange(len(wet))[:,None,None]*len(edge)
                    self.mesh('serum',vv,side,edgecol,np.tile(np.repeat(wet,len(edge)),2))
                self.mesh('serum',glass,wetfaces,glaze.reshape(-1,3),np.repeat(tissue,N) if self.bulk else parent_cells(N))
                # Short raised fibre bundles embedded in the softened face.
                # Interpolate both edges between the same moving triangles.
                ids=np.flatnonzero(h.soft>.025)
                if len(ids):
                    rng=np.random.default_rng(30572)
                    q=np.repeat(ids,38)
                    start_row=rng.integers(4,NPHI-12,len(q))
                    r=rng.integers(1,NRHO-2,len(q))
                    dr=rng.uniform(.04,.73,len(q))
                    span=rng.integers(3,10,len(q))
                    if not self.bulk:
                        from optics import bundles
                        samples=(q,start_row,r,span,dr,rng.uniform(1.06,1.34,len(q)))
                        vf,tris,col,owners=bundles(glass,glaze,axis,h.soft,samples)
                        self.mesh('fibres',vf,tris,col,owners)
                    else:
                        verts=[]
                        for z in np.linspace(0.,1.,8):
                            row=start_row+np.rint(z*span).astype(int)
                            a=glass[q,row,r]
                            across=glass[q,row,r+1]-a
                            w=.13*sin(pi*z)*h.soft[q,None]
                            center=a+(dr[:,None]+.048*sin(5*z))*across
                            ridge=center+axis[q]*.00017*sin(pi*z)*h.soft[q,None]
                            verts.append(np.stack([center-w*across,ridge,center+w*across],1))
                        vf=np.stack(verts,1)
                        tris=grid(8,3,False)[None,:,::-1]+np.arange(len(q))[:,None,None]*24
                        tone=glaze[q,start_row,r]*rng.uniform(1.06,1.34,(len(q),1))
                        self.mesh('fibres',vf,tris,np.repeat(tone,24,0),np.repeat(tissue[q],24))
        if not self.bulk:
            version=(self._state.tobytes(),b.turn.tobytes(),tissue.tobytes(),self._plated,g.bit_generator.state)
        if not self.bulk and self._slices is not None and version==self._slices[0]:
            self.data.update(self._slices[1])
            g.bit_generator.state=self._slices[2]
        else:
            phi,theta=np.meshgrid(np.linspace(-1.296,1.296,NPHI),np.linspace(-pi/16,pi/16,13),indexing='ij')
            meshpart(phi,1,theta,'flesh',.96)
            phi,rho=np.meshgrid(np.linspace(-1.296,1.296,NPHI),np.linspace(0,1,NRHO),indexing='ij')
            for j in (-1,1):meshpart(phi,rho,pi/16*j,'cut',.99)
            if self.bulk:
                meshpart(phi,0,rho*pi/8-pi/16,'pith',.88)
                for sign in [-1,1]:meshpart(phi*0+1.296*sign,rho,(phi/1.296)*pi/16,'cut',.97)
            else:
                # Use the outer arc's 13 angular stations all the way in.
                # Both end-grain rims meet the exact 19 cut-face stations.
                a=np.linspace(-pi/16,pi/16,13)
                phi,theta=np.meshgrid(np.linspace(-1.296,1.296,NPHI),a,indexing='ij')
                meshpart(phi,0,theta,'pith',.88)
                theta,rho=np.meshgrid(a,np.linspace(0,1,NRHO),indexing='ij')
                for sign in [-1,1]:meshpart(np.full_like(theta,1.296*sign),rho,theta,'cut',.97)
            if not self.bulk:
                group={k:self.data[k] for k in ('flesh','cut','fibres','serum') if k in self.data}
                self._slices=(version,group,g.bit_generator.state)
        sweet=b.L['sweet']
        m=b.syrup.dry>.000005
        if m.any():
            caster_key=(b.syrup.dry.tobytes(),b.syrup.parent.tobytes(),sweet.p.tobytes(),
                        h.ta.tobytes(),self.g.bit_generator.state)
            if not self.bulk and getattr(self,'_caster_key',None)==caster_key:
                self.data['caster'],self.g.bit_generator.state=self._crystals
            else:
                self.crystals(b,sweet,m)
                if not self.bulk:
                    self._caster_key=caster_key
                    self._crystals=self.data['caster'],self.g.bit_generator.state
        if h.juice.sum()>.004:
            self.bubbles(b,h)

    def crystals(self,b,sweet,m):
        # Dry crystals shrink with mass transfer to the juice.
        rng=np.random.default_rng(962)
        parent=np.repeat(np.flatnonzero(m),32)
        pos=rng.normal(0.,1.,(len(parent),3))*[.0029,.0027,.0012]
        size=(b.syrup.dry[parent]/.35)**(1/3)
        carrier=b.syrup.parent[parent]
        temp=np.where(carrier<0,20.,b.h.ta[carrier])
        self.grains('caster',sweet.p[parent]+pos*size[:,None],
            size[:,None]*V([.0011,.001,.00085]),[.855,.718,.415],temp,6,4,.18)
    def bubbles(self,b,h):
        # Local serum films follow the crushed fruit and partition with each serving.
        ids=(b.flesh.owner=='dish')&(b.index==2)
        if ids.any() and h.ta.max()>88:
            a=np.linspace(0,2*pi,238,endpoint=False)
            left=np.isin(np.floor(a/(pi/2)).astype(int),b.q[ids])
            a=a[left];j=np.argmin(motion(b.bed[:,None,:2]-np.column_stack([np.cos(a),np.sin(a)])*.10),0)
            v=np.column_stack([.105*np.cos(a),.105*np.sin(a),.028+.003*np.sin(7*a)])
            v+=held(b,'dish')[:3]
            rad=(.0027+.0014*np.sin(27*a))*sat(h.juice[j]/.9)
            active=sat((h.ta[j]-94)/6)
            v[:,2]+=.006*active*(1+np.sin(b.t*.71+a*63))
            self.grains('bubbles',v,rad[:,None]*V([1.32,1.,1.2]),[.53,.224,.029],h.ta[j],9,7,.085)
    def billet(self,b,c):
        # One shell per connected component of the 110 g pat. The groove
        # sides share a bottom until the measured blade work severs the bond.
        lot=b.L['butter']
        T=480 if self._owner_index else b.butterT
        centres=lot.p.reshape(10,12,3).mean(1)
        ends=np.r_[0,np.flatnonzero(b.split)+1,10]
        theta=np.arange(44)*2*pi/44
        y=np.sign(np.cos(theta))*np.abs(np.cos(theta))**.127
        z=np.sign(np.sin(theta))*np.abs(np.sin(theta))**.127
        for l,r in zip(ends[:-1],ends[1:]):
            lo=centres[l,0]-.005+(.00066 if l else 0.)
            hi=centres[r-1,0]+.005-(.00066 if r!=10 else 0.)
            mid=centres[l:r].mean(0)
            rows=[(lo,.0,.935),(lo+.00062,0,1.)]
            for k in range(l,r-1):
                if b.deep[k]<=0:continue
                pos=.5*(centres[k,0]+centres[k+1,0])
                rows.extend([(pos-.0013,0,1.),(pos-.00078,b.deep[k],1.),
                             (pos+.00078,b.deep[k],1.),(pos+.0013,0,1.)])
            rows.extend([(hi-.00062,0,1.),(hi,0,.935)])
            xx,depth,radius=V(rows).T[:,:,None]
            yy=mid[1]+.020*radius*y
            zz=mid[2]+.015*radius*z-depth*(.5+.5*z)
            xx=np.broadcast_to(xx,zz.shape)
            verts=np.stack([xx,yy,zz],2)
            shade=1+.014*np.sin(xx*1460+zz*1517+yy*181)
            self.patch('butter',verts,(shade[...,None]*c).reshape(-1,3),T)
            for points,sign in ((verts[0],-1),(verts[-1],1)):
                q=points.mean(0)
                faces=V([[44,k,(k+1)%44] for k in range(44)])
                self.mesh('butter',np.vstack([points,q]),faces[:,::sign],V(c)*1.035,T)

    def topping(self,b):
        h=b.h
        for k,j in b.offsets.items():
            g=np.random.default_rng(1531+j)
            l=b.L[k];n=len(l.p);ids=np.arange(n)+j
            c={'flour':[.835,.788,.627],'sugar':[.71,.558,.295],'butter':[.92,.698,.264],'salt':[.9,.90,.87]}[k]
            raw=b.rub[ids]
            if k=='butter' and not raw.any():
                if self.bulk:self.billet(b,c)
                continue
            # For each aggregate, carry its own persistent fracture planes,
            # bright friable interior, toasted ridges and adherent fines.
            tune=ids if self._owner_index else h.tc[ids]
            rub=1-np.exp(-raw*174)
            gold=h.gold[ids]
            mix=h.melt[ids]
            p=l.p.copy()
            size=b.crag[ids]
            broken=sat(.17+.58*rub+.34*sat(raw/.062)-.22*b.pressure[ids])
            # Broad size spectrum. More rubbing leaves less of a large
            # nucleus, and more mass in the granular coat.
            grade=np.clip(g.lognormal(-.09,.46,n),.42,1.56)
            size=size**.59*(.41+.59*grade)
            packing_loss=1.-.24*broken*sat(1.33-grade)
            packing=(1-.08*mix-.085*b.pressure[ids])*(.69+.31*rub)
            rad=(packing*packing_loss)[:,None]*V([.0086,.0076,.0082])*size[:,None]**V([.83,.68,.53])
            rad*=g.uniform(.81,1.16,(n,3))
            yaw=g.uniform(-pi,pi,n)
            cut=np.zeros(n)
            if b.service is not None:
                cut=sat(b.service.damage[48+ids]/b.service.threshold[48+ids])
            rawcol=V(c)*(1-rub[:,None])+V([.825,.629,.317])*rub[:,None]
            # Flatter facets inside torn clusters have less toasted area.
            roast=sat(gold*(1.13+.36*(h.dry[ids]-1))*(1-.32*cut))
            tint=rawcol*(1-roast[:,None])+V([.278,.081,.011])*roast[:,None]
            seed=g.uniform(.78,1.06,(n,1))
            detail=not self.bulk
            # Fissures expose light interiors. Darker faces follow the
            # recorded browning of the parent, including heat gradients.
            if detail:
                tint*=1.-gold[:,None]*[.22,.35,.47]
            self.grains(k,p,rad,tint*seed,tune,23 if detail else 15,16 if detail else 11,.247,yaw,.91)
            if detail:
                from crag import CoatPattern
                if k not in self._chips:self._chips[k]=CoatPattern(g,n,tune)
                self._chips[k].update(self,p,rad,rawcol,tint,packing,size,broken,gold,cut)
                continue
            # The separate, coarser hydraulic samples retain their original
            # variable particle count and PCG stream.
            starter=g.integers(6,14,n)
            count=starter+(5*broken).astype(int)
            parent=np.repeat(np.arange(n),count)
            a=g.uniform(-pi,pi,len(parent))
            rho=g.uniform(.12,1.0,len(a))**.65
            dx,dy=rho*np.cos(a),rho*np.sin(a)
            dz=(1-.74*rho**2)+g.uniform(-.36,.14,len(a))
            shift=rad[parent]*np.stack([dx,dy,dz],1)
            mid=p[parent]+shift
            d=g.lognormal(np.log(.00235),.63,len(a)).clip(.00075,.00535)
            d*=packing[parent]*size[parent]**.29
            radius=d[:,None]*g.uniform(.62,1.31,(len(a),3))
            edge=sat(gold[parent]*(1.07+g.uniform(-.59,.57,len(a))+.35*dz)*(1-.35*cut[parent]))
            baked=V([.286,.078,.009])
            col=(rawcol[parent]*(1-edge[:,None])+baked*edge[:,None])*g.uniform(.68,1.22,(len(a),1))
            self.grains('grist',mid,radius,col,tune[parent],9,7,.32,a,.91)
            lump=np.repeat(np.arange(len(a)),g.integers(1,5,len(a)))
            angle=g.uniform(-pi,pi,len(lump));up=g.uniform(-.55,1.,len(lump))
            r=np.sqrt(1-up*up)
            direction=np.stack([r*np.cos(angle),r*np.sin(angle),up],1)
            fines=mid[lump]+radius[lump]*direction*.91
            fine_rad=radius[lump]*g.uniform(.15,.41,(len(lump),3))
            fine_col=col[lump]*g.uniform(.59,1.43,(len(lump),1))
            self.grains('fines',fines,fine_rad,fine_col,tune[parent[lump]],6,5,.29,angle,.93)
        if self.bulk:self.oat_topping(b)

    def oat_topping(self,b):
        h=b.h
        g=np.random.default_rng(39041)
        oats=b.L['oats'];p=oats.p;T=b.oid if self._owner_index else h.tc[b.oid]
        yaw=g.uniform(0,pi,len(p))
        col=V([.75,.583,.313])-h.gold[b.oid,None]*V([.22,.266,.189])
        self.grains('oats',p,g.uniform(.78,1.09,(len(p),3))*V([.0049,.0022,.00065]),col,T,11,6,.108,yaw,.75)
        self.grains('oatFold',p+xyz(z=.00047),[.0036,.00037,.00031],col*.78,T,7,4,.12,yaw)
    def retained_cream(self,b):
        # Reconstruct one liquid-air interface inside the flared cup.
        # Withdraw each portion continuously with its solved wall slip.
        lot=b.L['cream'];ids=np.flatnonzero(lot.owner=='cream')
        drops=lot.free.astype(float)
        self.pool_ml=0.
        if not len(ids):return drops
        x=held(b,'cream')
        local=(lot.p[ids]-x[:3])@rot(*x[3:])
        origin=lot.origin[ids]
        _,r,lip=cups['cream']
        y=.12*origin[:,1]
        edge=np.column_stack([np.sqrt(r*r-y*y),y,np.full(len(ids),lip)])
        slip=sat(length(local-origin)/length(edge-origin))
        fraction=sat((slip-.02)/.66)
        drops[ids]=fraction*fraction*(3-2*fraction)
        weight=(1-drops[ids])*lot.m[ids]/.99
        self.pool_ml=weight.sum()
        if self.pool_ml<1.e-8:return drops
        # Bottom profile is the same as the inside of the actual cup.
        # Compute head from retained volume and carry its lateral motion
        # into the slope. The wetting lip has zero mean height correction.
        r0=.81*r
        slope=.13*r/(lip-.006)
        volume=self.pool_ml*1.e-6
        z=volume/(pi*r0*r0)
        for _ in range(3):
            z=volume/(pi*(r0*r0+r0*z*slope+(slope*z)**2/3))
        u=np.linspace(1.,.0001,16)
        a=np.arange(56)*(2*pi/56)
        ca,sa=np.cos(a),np.sin(a)
        shift=np.average(local[:,:2]-origin[:,:2],axis=0,weights=weight)
        head=z+min(.0009,.41*z)*(u[:,None]**12-1/7)
        height=head+u[:,None]*min(.43*z,.006)*np.tanh(180*(shift[0]*ca+shift[1]*sa))
        radius=(r0-.00003+height*slope)*u[:,None]
        top=np.stack([ca*radius,sa*radius,height+.006],axis=2)
        bottom=ring([.00001,r0-.00003],[.004,.006],56)
        self.patch('creamPool',point(x,np.concatenate((bottom,top))),[.909,.859,.703],7.)
        return drops

    def cream(self,b):
        l=b.L['cream']
        falling=l.free
        share=((l.owner=='cream')|falling).astype(float) if self.bulk else self.retained_cream(b)
        m=share>0
        if m.any():
            # Only the portion that has left the pool becomes a tongue or
            # drop. Airborne parcels always carry their full solved volume.
            r=np.repeat(np.cbrt(share[m,None]*l.m[m,None]/990000*3/(4*pi)),3,axis=1)
            elong=1+1.53*sat(-l.v[m,2]/1.1)*falling[m]
            r[:,:2]/=np.sqrt(elong[:,None]);r[:,2]*=elong
            self.grains('creamDrops',l.p[m],r,[.909,.859,.703],7.,15,12,.014)
        if b.films is None:return
        crumb=contact_skin(self.data) if self.bulk else self._crumb_support
        if self._skin is None or not self._plated:
            self._skin=contact_skin(self._contact if self._plated else self.data,crumb,self._underlay)
            # A changed solid need not affect every plate. Compare the
            # actual unprojected double-precision support under each film.
        if not self.bulk:
            from meniscus import interfaces
            return interfaces(self,b)
        for i,film in enumerate(b.films):
            if not film.ids:continue
            # The three stationary films need no repeated filtering or
            # triangulation. Include all wet_surface inputs, even volume.
            key=(film.h.tobytes(),film.bed.z.tobytes(),film.vol.sum(),self._skin[i].tobytes())
            if i in self._plates and self._plates[i][0]==key:
                self.mesh('creamFilm',*self._plates[i][1:],b.creamT[i])
                continue
            bottom,top,thick=wet_surface(film,self._skin[i])
            axis=np.linspace(-.096,.096,len(top))
            x,y=np.meshgrid(axis,axis)
            bottom-=.00004
            us=np.stack((x,y,top),-1).reshape(-1,3)
            ls=np.stack((x,y,bottom),-1).reshape(-1,3)
            use,inverse,edge=film_faces(thick)
            if use is None:continue
            n=len(us)
            # Cream becomes slightly translucent at its thin, wetted edge.
            depth=1-np.exp(-thick.ravel()[use%n]/.00092)
            color=V([.49,.31,.128])+depth[:,None]*V([.445,.55,.548])
            vertices=np.vstack([us,ls])[use]+plates[i]
            if not self.bulk:
                # Fair the one-cell stair steps along the contact line.
                # Displace both ends together without thinning the film.
                a,c=edge;half=len(use)//2
                offset=.22*(vertices[c,:2]-vertices[a,:2])
                shift=np.zeros((half,2))
                np.add.at(shift,a,offset);np.add.at(shift,c,-offset)
                shift=np.clip(shift,-.00032,.00032)
                vertices[:half,:2]+=shift;vertices[half:,:2]+=shift
            self._plates[i]=(key,vertices,inverse.reshape(-1,3),color)
            self.mesh('creamFilm',*self._plates[i][1:],b.creamT[i])
