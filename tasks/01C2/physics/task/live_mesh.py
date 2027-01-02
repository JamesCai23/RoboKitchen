"""Incremental vessel buffers. The projection and USD consume the same arrays."""
from .muscle import Muscle
from .plants import Plants
from .surfaces import *
from .finish import Scene as WetScene

class Buffers:
    def __init__(self,library=BASE/'muscle.so'):
        self.store={}
        self.idmap={}
        self.meat=Muscle(library)
        self.vegetables={}
        self.plants=Plants()
        self.rice_shapes={}
        self.trim_shapes={}
        self.trim_owners={}
        self.trim_map={}
        self.mill_leaf={}
        self.mill_batches={}
    def build(self,b):
        scene=Frame(b,self)
        scene.compose()
        return scene

class Frame(WetScene):
    def __init__(self,b,buffers):
        super().__init__(b)
        self.cache=buffers
        self.idmap=buffers.idmap
        self.surfaces=[]
    def emit(self,label,key=None,temp=None):
        if key is None:
            meshes=[(m,tuple(np.ascontiguousarray(a) for a in data)) for m,data in self.meshes()]
        elif self.groups or not self.cached(label,key):
            meshes=[(m,tuple(np.ascontiguousarray(a) for a in data)) for m,data in self.meshes()]
            self.cache.store[label]=(key,meshes)
        else:
            meshes=self.cache.store[label][1]
        self.groups.clear()
        for mat,data in meshes:
            p,idx,c,t,ids=data
            if temp is not None:data=(p,idx,c,np.broadcast_to(np.float32(temp),len(t)),ids)
            self.surfaces.append((label+'_'+mat,mat,data))
    def cached(self,label,key):
        return label in self.cache.store and self.cache.store[label][0]==key
    def chicken(self,j,p,a):
        self.cache.meat.pose(self,j,p,a)
    def veg(self,k,j,p,a):
        # Vertex colour and the aubergine cross-section are affine in
        # softening and glaze, apart from the supporting minimum height.
        b=self.b
        if j not in self.cache.vegetables:
            bases=[]
            for soft,glaze in ((0.,0.),(1.,0.),(0.,1.)):
                v=copy.copy(b);v.soft=soft;v.glaze=b.glaze.copy();v.glaze[j]=glaze
                g=Scene(v);g.veg(k,j,np.zeros(3),0.)
                bases.append([(mat,pt,tri,c,next(name[1:] for name,n in g.idmap.items() if n==idx))
                    for mat,parts in g.groups.items() for pt,tri,c,t,idx in parts])
            self.cache.vegetables[j]=[(mat,pt,q-pt,tri,c,d-c,e-c,name)
                    for (mat,pt,tri,c,name),(_,q,_,d,_),(_,_,_,e,_) in zip(*bases)]
        if self.key in ("pan","tool","flight") or self.key in bowls:
            return self.cache.plants.collect(self,j,p,a)
        R=rz(a)
        chunks=self.cache.vegetables[j]
        base,dp=chunks[-1][1:3]
        h=np.min(base[:,2]+dp[:,2]*b.soft) if k=='aubergine' else 0.
        for mat,pt,dx,tri,c,dc,gloss,name in chunks:
            verts=pt+b.soft*dx
            if name=='ovules':
                centre=verts.mean(0)
                # Preserve the original world orientation of the tiny seeds.
                centre=centre.copy()
                x=verts+(centre@R.T-centre)
            else:x=verts@R.T
            if h:x[:,2]-=h
            x=(x+p)@self.R.T+self.P
            col=c+dc*b.soft+gloss*b.glaze[j]
            id=self.idmap.setdefault(self.key+'/'+name,len(self.idmap)+1)
            self.groups[mat].append((x,tri,col,np.full(len(x),b.skin[j]),id))
    def liquid(self,k,r,h,c,t,kind='liquid',off=0.,grain=0.):
        if k!='mill' or np.ndim(off)!=0 or off!=0:
            return super().liquid(k,r,h,c,t,kind,off,grain)
        if h<=.00001:return
        # The processor has no convection terms. Keep its fixed radial
        # relief and pigments, but solve heights and T on this exact input.
        key=('mill_liquid',r,tuple(c),grain)
        if key not in self.cache.mill_batches:
            u,v=grid(50 if r>.06 else 18,116 if r>.06 else 46);u=(u+1)/2
            x=r*u*cos(v);y=r*u*sin(v)
            spat=noise(x*17,y*17,3)+.5*noise(x*60,y*60,11)
            gloss=tint(c,1+spat*(.024+grain*51))
            self.cache.mill_batches[key]=(x,y,.0007*u**15,spat*grain,gloss)
        x,y,edge,relief,gloss=self.cache.mill_batches[key]
        self.lathe([(r,0),(r,h)],c,'moist',kind+'_side',60,off)
        self.add(vec(x,y,(h+edge)+relief)[::-1],gloss[::-1],
                 'film' if grain<.0008 else 'moist',t,kind)
    def grains(self,k,r,h,offset,seed):
        # Moving rice and a filling bed have fixed individual grain
        # orientations and a height affine in the current amount. Preserve
        # each seed, every vertex and the temperature of this actual load.
        if k=='rice':return self.stationary_grains(k,r,h,offset,seed)
        fixed=k in bowls and self.key!='flight'
        if fixed:
            label=k+'_rice'+str(seed)
            key=(r,h,tuple(offset))
            tmp=self.groups;self.groups=defaultdict(list)
            if self.cached(label,key):
                self.emit(label,key,self.T)
                self.groups=tmp
                return
        cache=self.cache.rice_shapes
        if (seed,r) not in cache:
            bases=[]
            for height in (0.,1.):
                g=Scene(self.b)
                g.grains(k,r,height,np.zeros(3),seed)
                names={i:k[1:] for k,i in g.idmap.items()}
                bases.append([(mat,x,tri,c,names[idx]) for mat,items in g.groups.items()
                              for x,tri,c,t,idx in items])
            cache[seed,r]=[(mat,x,y[:,2]-x[:,2],tri,c,name)
                          for (mat,x,tri,c,name),(_,y,*_) in zip(*bases)]
        for mat,x,dh,tri,c,name in cache[seed,r]:
            pts=x.copy()
            pts[:,2]+=dh*h
            pts+=offset
            code=self.idmap.setdefault(self.key+'/'+name,len(self.idmap)+1)
            self.groups[mat].append((pts@self.R.T+self.P,tri,c,np.broadcast_to(self.T,len(pts)),code))
        if fixed:
            self.emit(label,key,self.T)
            self.groups=tmp
    def stationary_grains(self,k,r,h,offset,seed):
        tmp=self.groups;self.groups=defaultdict(list)
        label=k+'_rice'+str(seed)
        key=(r,h,tuple(offset))
        if not self.cached(label,key):super().grains(k,r,h,offset,seed)
        self.emit(label,key,self.T)
        self.groups=tmp
    def dress(self,owner,items):
        # Local components retain their individual colour, anatomy and masks.
        # Pose changes only transform them. A change of curl reshapes a ribbon.
        b=self.b
        label='trim_'+owner
        origin=b.p if owner=='pads' else np.zeros(3) if owner=='air' else site(owner)
        if owner=='onion':
            # Evaluate all wet ribbons from the current curl in one batch.
            u,v=grid(29,8)
            j=np.asarray([o['i'] for _,o in items])[:,None,None]
            a=np.asarray([o['a'] for _,o in items])[:,None,None]
            h=b.curl*(2.2+.89*sin(j))
            x=.027*sin(u*h)/np.maximum(h,.001)
            y=.0014*cos(v)+.007*cos(u*h)
            z=.001*sin(v)+.006*sin(u*h+j)+.005
            pts=vec(x*cos(a)-y*sin(a),x*sin(a)+y*cos(a),z)
            col=blend([.894,.931,.628],[.158,.491,.081],np.clip(.5+.38*u+.19*sin(j*13),0,1))
            for (name,o),p,c in zip(items,pts,col):
                code=self.idmap.setdefault('onion/'+name+'/spring_onion',len(self.idmap)+1)
                self.groups['moist'].append(((p+o['q']+origin).reshape(-1,3),patch(29,8,True),
                    np.broadcast_to(c,p.shape).reshape(-1,3),np.full(29*8,b.T[owner]),code))
            self.emit(label)
            return
        key=(tuple((n,*o['q'],o['a']) for n,o in items),
             b.curl if any(o['lot']=='spring_onion' for _,o in items) else None,tuple(origin))
        if not self.cached(label,key):
            for name,o in items:
                lot=o['lot']
                curl=b.curl if lot=='spring_onion' else None
                cached=self.cache.trim_shapes.get(name)
                if cached is None or cached[0]!=curl:
                    obj=Scene(b)
                    # Template coordinates are in the free object's local frame.
                    obj.garnishes([(name,dict(o,owner='air',q=np.zeros(3),a=0.))])
                    components=[(mat,x,tri,c,part.split('/',2)[2])
                        for part,code in obj.idmap.items() for mat,group in obj.groups.items()
                        for x,tri,c,t,j in group if code==j]
                    self.cache.trim_shapes[name]=(curl,components)
                R=rz(o['a'])
                for mat,x,tri,c,part in self.cache.trim_shapes[name][1]:
                    code=self.idmap.setdefault(owner+'/'+name+'/'+part,len(self.idmap)+1)
                    self.cache.trim_owners[code]=name
                    if part.endswith('_dew'):
                        centre=x.mean(0)
                        verts=x+(centre@R.T-centre)
                    else:verts=x@R.T
                    self.groups[mat].append((verts+o['q']+origin,tri,c,np.zeros(len(x)),code))
        begin=len(self.surfaces)
        self.emit(label,key)
        # Read each part's own temperature even if no positions changed.
        for i in range(begin,len(self.surfaces)):
            tag,mat,(p,idx,c,t,ids)=self.surfaces[i]
            if owner in ('onion','garnish'):
                t=np.broadcast_to(np.float32(b.T[owner]),len(ids))
            else:
                cache=self.cache.trim_map.get(tag)
                if cache is None or cache[0] is not ids:
                    starts=np.r_[0,1+np.flatnonzero(ids[1:]!=ids[:-1])]
                    names=[self.cache.trim_owners[ids[j]] for j in starts]
                    cache=ids,names,np.diff(np.r_[starts,len(ids)])
                    self.cache.trim_map[tag]=cache
                t=np.repeat(np.array([b.trims[n]['T'] for n in cache[1]],'f'),cache[2])
            self.surfaces[i]=tag,mat,(p,idx,c,t,ids)

    def leaf(self,k,j,p,a,L=.02):
        if self.key!='mill' or not k.startswith('coriander'):
            return super().leaf(k,j,p,a,L)
        # Length scales the midrib and lamina. Vertical relief and dew
        # radii stay fixed. Keep the exact angular motion of the blade load.
        if (k,j) not in self.cache.mill_leaf:
            sets=[]
            for length in (0.,1.):
                g=Scene(self.b)
                g.leaf(k,j,np.zeros(3),0.,length)
                sets.append([(m,x,i,c,next(n[1:] for n,t in g.idmap.items() if t==code))
                             for m,l in g.groups.items() for x,i,c,_,code in l])
            self.cache.mill_leaf[k,j]=[(m,x,y-x,i,c,part)
                  for (m,x,i,c,part),(_,y,*_) in zip(*sets)]
        R=rz(a)
        for mat,x,d,tri,c,part in self.cache.mill_leaf[k,j]:
            pts=x+L*d
            if part.endswith('_dew'):
                centre=pts.mean(0)
                pts=pts+(centre@R.T-centre)
            else:pts=pts@R.T
            code=self.idmap.setdefault(self.key+'/'+part,len(self.idmap)+1)
            self.groups[mat].append(((pts+p)@self.R.T+self.P,tri,c,np.full(len(x),self.T),code))
    def compose(self):
        b=self.b
        if not self.cached('cart',1):self.cart()
        self.emit('cart',1,21.)
        for k,(_,_,_,r,h) in sites.items():
            self.key=k;self.P=site(k);self.R=I;self.T=21.
            moved=b.attached==k and b.tool=='clamp'
            if moved:self.P=b.p;self.R=rx(b.angle)
            key=(b.lids.get(k),b.phase if k=='mill' else None,tuple(self.P),b.angle if moved else None)
            label='vessel_'+k
            if not self.cached(label,key):self.vessel(k)
            self.emit(label,key,b.panHeat if k=='pan' else b.toastHeat if k=='toast' else 21.)
            if b.g(k)<1.e-5:continue
            label='food_'+k
            if k in ['pan','toast','chicken','rice']+bowls or moved:
                self.contents(k,r,h)
                self.emit(label)
                if moved:self.cache.store.pop(label,None)
            else:
                stamp=(tuple(b.box[k].items()),b.grind if k in ('mill','jar') else None,
                       (b.phase,b.wall) if k=='mill' else None,b.fragrant if k=='saucer' else None,
                       b.soft if b.ids[k] else None)
                if not self.cached(label,stamp):self.contents(k,r,h)
                self.emit(label,stamp,b.T[k])
        self.tools()
        self.emit('grip')
        groups=defaultdict(list)
        for n,o in b.trims.items():
            if o['owner']=='onion':groups['onion'].append((n,o))
            elif o['owner']=='garnish':groups['garnish'].append((n,o))
            else:groups[o['owner']].append((n,o))
        for owner,items in groups.items():self.dress(owner,items)
        self.stroke()
        self.emit('stroke')
        self.cache.plants.assemble(self)
        for mat,data in self.cache.meat.meshes(self):
            self.surfaces.append(('tissue_'+mat,mat,data))
