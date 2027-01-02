"""Reuse local geometry only. Rendered coordinates and temperature follow the
current carriers and solver fields. No caching of images or projected samples."""
from functools import lru_cache
from collections import defaultdict
from copy import copy
import numpy as np
from .shapes import Surface,rot,many,stack,ss,cs,pi,stations
from .anatomy import wedge_matrix,white,pitch,flake
from .thermometry import library,extent
from .bed import rice_samples

@lru_cache(None)
def unit():
    a=np.linspace(0,2*pi,6)
    b=np.linspace(-1.553,1.553,5)[:,None]
    return stack(cs(b)*cs(a),cs(b)*ss(a),ss(b))

A0=np.array([.71,.465,.24])
A1=np.array([.985,.9,.742])
U=np.linspace(0,1,14)[:,None]
FIBRE=np.array([.00032,0,.00001])

class LiveSurface(Surface):
    def __init__(self,s,cache):
        self.cache=cache
        self.s=s
        self.buff=defaultdict(list)
        self.ids,self.names=cache.setdefault('names',({},['unknown']))
        self.tipping=None
        self.build()

    def beads(self,k,n,p,r,yaw,c,T,N=7,M=5):
        if k!='grain':return Surface.beads(self,k,n,p,r,yaw,c,T,N,M)
        assert (N,M)==(6,5)
        if n not in self.ids:
            self.ids[n]=len(self.names)
            self.names.append(n)
        v=np.empty((len(p)*30,3),'f')
        rgb=np.empty_like(v)
        temp=np.empty(len(v),'f')
        pivot=self.s.hand if self.tipping else np.zeros(3)
        angle=self.s.angle if self.tipping else 0.
        inputs=[np.ascontiguousarray(a,'d') for a in (p,r,yaw,unit(),c,T,pivot,pitch(angle))]
        library().grains(len(p),*(a.ctypes.data for a in (*inputs,v,rgb,temp)))
        self.buff[k].append((v,many(M,N,len(p)),rgb,temp,np.full(len(v),self.ids[n],'H')))

    def model(self,kind=Surface,**kw):
        v=kind.__new__(kind)
        v.s=copy(self.s)
        v.s.heat=copy(self.s.heat)
        v.s.heat.__dict__.update(kw)
        v.buff=defaultdict(list)
        v.names=self.names
        v.ids=self.ids
        v.tipping=None
        return v

    def vessel(self,k,o,r,H):
        if self.tipping or k=='jug':return super().vessel(k,o,r,H)
        key=('vessel',k)
        if key not in self.cache:
            v=self.model()
            v.vessel(k,np.zeros(3),r,H)
            self.cache[key]=list(v.meshes())
        h=self.s.heat
        temp={'rice':h.pan,'boil':h.water,'bath':h.bath,'poach':h.milk}.get(k,21.)
        # Only a changed carrier origin moves these samples.
        placed=('vessel_pose',k)
        origin=tuple(o.astype('f'))
        if self.cache.get(placed,(None,))[0]!=origin:
            rows=[]
            for mat,(p,f,c,t,i) in self.cache[key]:
                scale=self.ids.get(k+'scale')
                mask=i==scale if scale is not None and np.any(i==scale) else None
                rows.append((mat,p+o.astype('f'),f,c,i,mask))
            self.cache[placed]=(origin,rows)
        for mat,p,f,c,i,mask in self.cache[placed][1]:
            t=np.full(len(i),temp,'f')
            if mask is not None:t[mask]=21
            self.buff[mat].append((p,f,c,t,i))

    def fixed(self,n,o,k):
        # Shell, bent skin and bones retain their exact poses until the
        # corresponding support or deformation changes. Temperatures do not.
        s=self.s
        i=int(n[1])
        sig=(k,tuple(s.bend[i]) if n[0]=='S' else s.peel[i] if n[0]=='E' else None)
        key=('outer',n)
        if self.cache.get(key,(None,))[0]!=sig:
            v=self.model()
            (v.egg if n[0]=='E' else v.fish)(n,np.zeros(3),k)
            self.cache[key]=(sig,[(m,p,f,c,ids) for m,rows in v.buff.items() for p,f,c,_,ids in rows])
        placed=('outer_world',n)
        pose=sig,tuple(o)
        if self.cache.get(placed,(None,))[0]!=pose:
            self.cache[placed]=(pose,[(m,p+o,f,c,ids) for m,p,f,c,ids in self.cache[key][1]])
        for m,p,f,c,ids in self.cache[placed][1]:
            T=s.heat.shell if m=='shell' else s.heat.fish if m=='skin' and self.names[ids[0]]==n else s.heat.mid
            self.buff[m].append((p,f,c,np.full(len(p),T,'f'),ids))

    def lidmesh(self,pos):
        h=self.s.heat
        key='cover'
        sig=(tuple(pos),h.condensate>.3)
        if self.cache.get(key,(None,))[0]!=sig:
            v=self.model(bed=0.)
            v.lidmesh(pos)
            self.cache[key]=(sig,list(v.meshes()))
        for mat,(p,f,c,basis,ids) in self.cache[key][1]:
            t=np.full(len(p),h.bed-(2 if mat=='film' else 0),'f')
            if mat=='steel':t[basis==21]=21
            self.buff[mat].append((p,f,c,t,ids))

    def toolmesh(self):
        # Only these tools have constant temperature and a translating
        # local profile. Jaw travel changes their geometry immediately.
        k=self.s.tool
        if k not in ('lifter','server','skimmer','splitter','flake_spade','stripper','peeler','pincers','lidclamp'):
            return super().toolmesh()
        sig=k,self.s.jaw
        if self.cache.get('tool',(None,))[0]!=sig:
            v=self.model()
            v.s.hand=np.zeros(3)
            v.toolmesh()
            self.cache['tool']=(sig,[(m,*row) for m,rows in v.buff.items() for row in rows])
        for mat,p,f,c,t,i in self.cache['tool'][1]:
            self.buff[mat].append((p+self.s.hand,f,c,t,i))

    def egg(self,n,o,k):
        if n[0]=='E':return self.fixed(n,o,k)
        h=self.s.heat
        i,j=int(n[1]),int(n[2])
        key=('wedge',n)
        intact=not self.s.cut[i].any()
        sig=(None if intact else h.set_yolk,tuple(self.s.cut[i]))
        if self.cache.get(key,(None,))[0]!=sig:
            # Temperature bases for outer white, cut white and core.
            v=self.model(shell=1.,white=0.,yolk=1.)
            v.s.turn=v.s.lean=v.s.yaw={n:0.}
            if intact:v.uncut=[]
            v.egg(n,np.zeros(3),k)
            if intact:
                basis=np.ascontiguousarray(np.stack(v.uncut,axis=1).reshape(4,-1))
                self.cache['pigment',n]=[h.set_yolk,basis,
                    tuple(row[2] for row in v.buff['yolk'])]
            z0=-white(i,j)[0][:,:,2].min()
            inv=rot(-pi/4-j*pi/2)
            parts=[]
            for mat,rows in v.buff.items():
                for p,f,c,t,ids in rows:
                    parts.append((mat,(p-[0,0,z0])@inv,f,c,t,ids))
            self.cache[key]=(sig,parts)
        # Cut relief, setness, translation and all three angles determine
        # the world vertices. The thermal basis is evaluated on every call.
        pose=(sig,tuple(o),self.s.turn[n],self.s.lean[n],self.s.yaw[n])
        placed=('placed',n)
        if self.cache.get(placed,(None,))[0]!=pose:
            tilt=wedge_matrix(self.s,n)
            centre=o+[0,0,-np.min(white(i,j)[0]@tilt[:,2])]
            self.cache[placed]=(pose,[(mat,centre+p@tilt,f,c,t,ids)
                                      for mat,p,f,c,t,ids in self.cache[key][1]])
        if intact:
            record=self.cache['pigment',n]
            if record[0]!=h.set_yolk:
                a,field,green,detail=record[1]
                q=np.clip(.74*h.set_yolk+a,0.,1.)
                shade=1.+(.063+.115*q)*field+detail
                colors=np.empty((len(q),3),'f')
                colors[:,0]=shade*(.93+.07*q)
                colors[:,1]=shade*(.047+.204*q+green)
                colors[:,2]=shade*(.004+.016*q*q)
                record[0]=h.set_yolk
                record[2]=np.split(colors,2)
            core=iter(record[2])
        for mat,p,f,c,t,ids in self.cache[placed][1]:
            if intact and mat=='yolk':c=next(core)
            T=h.shell if self.names[ids[0]]==n else h.yolk
            self.buff[mat].append((p,f,c,h.white+t*(T-h.white),ids))

    def bonded(self,n,o,k,i,j,adj):
        # The two adjoining seams follow the live peel deflection. Cache the
        # random fleck field and side connectivity, never their world points.
        s=self.s
        h=s.heat
        key=('bond',n)
        ends=tuple(side for side,z in enumerate(adj) if z is None)+(2,3)
        if self.cache.get(key,(None,))[0]!=ends:
            v=self.model(flake=0.,fish=1.,mid=0.)
            v.fibres=[]
            v.s.yaw={n:0.}
            v.s.mix_s=0.
            v.fish(n,np.zeros(3),k)
            a=np.linspace(0,1,19)
            b=np.linspace(-1,1,25)[:,None]
            curl=.035*cs(a*21+b*9+i+j)+.05*cs(a*8+b*2+i)+np.random.default_rng(1111+i*7+j).normal(0,.036,(25,19))
            rows=v.buff['muscle']
            shades=[r[2]/[.71,.465,.24] for r in rows[1:-1]]
            self.cache[key]=(ends,rows,v.buff['film'],v.fibres,a,b,curl*.24*ss(pi*a),shades)
        _,rows,films,cols,a,b,texture,shades=self.cache[key]
        key=('bond_pose',n)
        pose=(ends,adj,h.flake,s.yaw[n],tuple(o))
        if self.cache.get(key,(None,))[0]!=pose:
            v=flake(i,j,h.flake,False)
            for side,z in enumerate(adj):
                if z is not None:v[:,:,2]+=.5*z*(a if side else 1-a)**3
            X=v[:,:,0]+(j-3)*.019
            pattern=.045*cs(493*X+8*b+i)+.028*ss(1201*X-5*b)+.025*ss(130*X+3*b+i)+texture
            C=(1-h.flake)*A0+h.flake*A1
            R=rot(s.yaw[n])
            tops=v@R+o
            pieces=[('muscle',tops,(1+pattern[:,:,None])*C,rows[0])]
            for side,row,shade in zip(ends,rows[1:-1],shades):
                edge=(tops[:,0],tops[:,-1],tops[0],tops[-1])[side]
                points=np.broadcast_to(edge,(14,*edge.shape)).copy()
                points[:,:,2]=o[2]+U*(edge[:,2]-o[2])
                pieces.append(('muscle',points,shade*C,row))
            bottom=tops.copy()
            bottom[:,:,2]=o[2]
            pieces.append(('muscle',bottom,np.broadcast_to(.91*C,bottom.shape),rows[-1]))
            for col,row in zip(cols,films):
                line=tops[:,col].copy()
                line[:,2]+=.00011
                film=np.stack([line,line+FIBRE@R],1)
                pieces.append(('film',film,row[2],row))
            self.cache[key]=(pose,[(mat,p.reshape(-1,3),row[1],c.reshape(-1,3),row[3],row[4])
                                     for mat,p,c,row in pieces])
        for mat,p,f,c,t,ids in self.cache[key][1]:
            self.buff[mat].append((p,f,c,h.mid+(h.fish-h.mid)*t,ids))

    def fish(self,n,o,k):
        if n[0]!='F':return self.fixed(n,o,k)
        s=self.s
        h=s.heat
        i,j=int(n[1]),int(n[2])
        free=n in s.separated
        neigh=[f'F{i}{q}' for q in (j-1,j+1)]
        adj=tuple(s.pos[b][2]-s.pos[n][2] if not free and b in s.on[k] and b not in s.separated else None for b in neigh)
        if not free:return self.bonded(n,o,k,i,j,adj)
        key=('fish',n)
        uptake=min(1.,s.mix_s/1.6) if k in ('rice','dish','hand','flight') else 0.
        sig=(free,adj)
        if self.cache.get(key,(None,))[0]!=sig:
            # With fixed seam conditions, contraction and pigment are affine in
            # the continuous denaturation fraction. Preserve variation and IDs.
            pair=[]
            for a in (0.,1.):
                v=self.model(flake=a,fish=1.,mid=0.)
                v.s.yaw={n:0.}
                v.s.mix_s=0.
                v.fish(n,np.zeros(3),k)
                pair.append(v)
            parts=[]
            for mat,rows in pair[0].buff.items():
                for (p,f,c,t,ids),(q,_,d,_,_) in zip(rows,pair[1].buff[mat]):
                    # Only the upper muscle surface takes up curry. Its
                    # spatial preference is independent of mixing duration.
                    pigment=None
                    if self.names[ids[0]]==n:
                        a=np.linspace(0,1,19)
                        b=np.linspace(-1,1,25)[:,None]
                        pigment=np.clip(.21+.25*ss(a*6+3*b+j)+.21*cs(12*b+3*a+i),0,.6).reshape(-1,1)*[.02,.59,.81]
                    parts.append((mat,p,q-p,f,c,d-c,t,ids,pigment))
            # Preserve original seam/underside/fibre face order and
            # region IDs. All rows of the same tissue share one pose.
            packed=[]
            for mat in pair[0].buff:
                tables=[]; faces=[]; labels=[]; off=0
                for kind,p,dp,f,c,dc,t,ids,pigment in parts:
                    if mat!=kind:continue
                    table=np.empty((len(p),16),'d')
                    table[:,:3]=p
                    table[:,3:6]=dp
                    table[:,6:9]=c
                    table[:,9:12]=dc
                    table[:,12:15]=0. if pigment is None else pigment
                    table[:,15]=t
                    tables.append(table)
                    faces.append(f+off)
                    labels.append(ids)
                    off+=len(p)
                packed.append((mat,np.concatenate(tables),np.concatenate(faces),np.concatenate(labels)))
            self.cache[key]=(sig,packed)
        origin=np.ascontiguousarray(o,'d')
        R=rot(s.yaw[n])
        for mat,table,f,ids in self.cache[key][1]:
            p=np.empty((len(ids),3),'f')
            color=np.empty_like(p)
            temp=np.empty(len(ids),'f')
            library().tissue(len(ids),table.ctypes.data,origin.ctypes.data,R.ctypes.data,
                             h.flake,uptake,h.mid,h.fish,p.ctypes.data,color.ctypes.data,temp.ctypes.data)
            self.buff[mat].append((p,f,color,temp,ids))

    def solids(self,k,o,r,m):
        s=self.s
        if self.tipping or k in ('hand','flight'):
            return super().solids(k,o,r,m)
        h=s.heat
        if k not in ('rice','dish','grain','mince','spice','finish','herbs'):return
        columns=bool(s.bin) and k in ('rice','dish')
        if columns:
            # The deposited columns define their support field. Changes to
            # topping positions and fish contraction affect fresh herbs only.
            cells=tuple((n,*s.pos[n]) for n in s.on[k] if n.startswith('R'))
            rev=s.columns.landed if k=='dish' else s.columns.removed
            sig=(cells,rev)
        else:
            lots=tuple((l,g) for l,g in m.items() if l not in ('rice_water','egg','smoked_haddock','exudate','milk','steel','vegetable_oil') and g>0)
            if not lots:return
            sig=(tuple(o),lots)
            if k=='grain':sig+=(h.rinsed,)
            if k in ('rice','dish'):sig+=(h.hyd,h.mixed,h.coating)
        key=('bed',k,columns)
        if self.cache.get(key,(None,))[0]!=sig:
            v=self.model(BedModel,core=0.,bed=1.,service=1.)
            if columns:s.columns.render(v,k,np.zeros(3))
            else:
                if k=='rice':
                    v.static=self.cache
                v.solids(k,o,r,m)
            # Keep independent pieces until final assembly. Face offsets
            # then depend only on topology, not on changing temperatures.
            parts=[]
            for mat,rows in v.buff.items():
                for p,f,c,t,i in rows:
                    if c.dtype!=np.float32:c=np.clip(np.asarray(c,'f'),0,1)
                    parts.append((mat,np.ascontiguousarray(p,'d' if columns else 'f'),
                                  f,c,np.asarray(t,'f'),i))
            self.cache[key]=(sig,parts)
        parts=self.cache[key][1]
        if columns:
            # Column support is local. A load-cell displacement alone
            # requires a translation, not another deposit reconstruction.
            placed=('bed_world',k)
            previous=self.cache.get(placed)
            if previous is None or previous[0] is not parts or previous[1]!=tuple(o):
                origin=np.ascontiguousarray(o,'d')
                moved=[]
                for mat,p,f,c,t,i in parts:
                    dest=np.empty(p.shape,'f')
                    library().place(len(p),p.ctypes.data,origin.ctypes.data,dest.ctypes.data)
                    moved.append((mat,dest,f,c,t,i))
                self.cache[placed]=(parts,tuple(o),moved)
            parts=self.cache[placed][2]
        for mat,p,f,c,t,i in parts:
            if k=='dish':t=np.full(len(p),h.service,'f')
            elif k=='rice':t=h.core+(h.bed-h.core)*t
            self.buff[mat].append((p,f,c,t,i))
        if columns and k=='dish':
            for lot in ('parsley','fresh_coriander'):
                extra=round((m[lot]-10.)*11.5)
                if extra>0:self.leaves(lot,o,.84*r,115+extra,h.service,k=k,garnish=True)

    def batches(self):
        # A move between board, spoon and plate used to permute every piece
        # of one material inside a single deforming RTX mesh. Keep one stable
        # triangle range per piece and per grain carrier, with shared shaders.
        groups=defaultdict(list)
        for mat,rows in self.buff.items():
            if mat not in ('white','yolk','muscle','grain','film','wet','wood','steel','glaze','clear','leaf'):
                groups[mat]=rows
                continue
            for row in rows:
                name=self.names[row[4][0]]
                # Keep droplets and moving utensils separate from the lid,
                # vessels and board even when they share a shader.
                if mat in ('white','yolk','muscle'):suffix=name[:3]
                elif mat=='film' and name.endswith('myoseptum'):suffix='fibres'
                elif mat=='steel' and name in stations and name!='jug':suffix='supports'
                elif mat=='glaze' and name in ('dish','edge','flecks'):suffix='dish'
                else:suffix=name
                groups[mat+'__'+suffix].append(row)
        return groups

    def meshes(self,split=False):
        groups=self.batches() if split else self.buff
        for k,rows in groups.items():
            key=('topology',k)
            last=self.cache.get(key)
            bases=tuple((len(p),f) for p,f,c,t,i in rows)
            if last and len(last[0])==len(rows) and all(a==b and (f is g or np.array_equal(f,g)) for (a,f),(b,g) in zip(bases,last[0])):
                faces=last[1]
            elif len(rows)==1:
                faces=np.ascontiguousarray(rows[0][1],dtype='i')
                self.cache[key]=(bases,faces)
            else:
                offsets=np.cumsum([0]+[n for n,_ in bases[:-1]])
                faces=np.concatenate([f+int(off) for off,(_,f) in zip(offsets,bases)],dtype='i')
                self.cache[key]=(bases,faces)
            def joined(ix,dtype):
                if len(rows)==1:return np.ascontiguousarray(rows[0][ix],dtype=dtype)
                return np.ascontiguousarray(np.concatenate([r[ix] for r in rows],dtype=dtype,casting='unsafe'))
            # Only these immutable geometry rows are retained. Compare object
            # identity with live references, never a potentially recycled id.
            group=('assembled',k)
            last=self.cache.get(group)
            sources=tuple(a for p,_,c,_,i in rows for a in (p,c,i))
            if last and len(last[0])==len(sources) and all(a is b for a,b in zip(last[0],sources)):
                _,p,c,ids,ext=last
            else:
                p=joined(0,'f')
                c=joined(2,'f')
                if len(rows)>1 or rows[0][2] is not c:np.clip(c,0.,1.,out=c)
                ids=joined(4,'H')
                ext=extent(p)
                self.cache[group]=(sources,p,c,ids,ext)
            yield k,(p,faces,c,joined(3,'f'),ids,ext)


class BedModel(Surface):
    # Use descriptors, never bind methods into an instance's own dict.
    # Otherwise every reconstruction retains its solver snapshot and buffers
    # until cyclic GC happens to run during some later control step.
    beads=LiveSurface.beads
    rice_samples=rice_samples
