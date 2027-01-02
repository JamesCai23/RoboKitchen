"""Cohesive surfaces in parent coordinates.  All distances in m, work in J."""
from anatomy import *

class Interfaces:
    def __init__(self,b):
        self.links=[]
        self.depth=np.full(len(b.cuts),np.inf)
        self.work=np.zeros(len(b.cuts))
        self.faces={}
        self.bycut=[[] for _ in b.cuts]
        self.b=b
        # A row in 'sides' associates the two coincident patches with one
        # load-bearing joint. Solid patch order is bottom, top, -y,+y,-x,+x.
        def side(i,j,side1,side2,cuts,lamella=False):
            vs=[]
            for idx,s in ((i,side1),(j,side2)):
                p=b.parts[idx];v,f,_=p.mesh
                if p.lot==SA:
                    lo,hi=[(0,11*38),(17*38,28*38)][s]
                    rows=np.r_[lo:hi,lo:hi]+np.repeat([0,28*38],hi-lo)
                else:
                    m,n={ON:(5,5),CH:(BREAST_N,BREAST_N),PE:(26,7)}[p.lot]
                    h=2*(BREAST_H-1) if p.lot==CH else 18
                    ends=np.cumsum([0]+[2*(m-1)*(n-1)]*2+[h*(n-1)]*2+[h*(m-1)]*2)
                    rows=np.arange(ends[s],ends[s+1])
                self.faces.setdefault(idx,[]).append((len(self.links),rows))
                vs.append(v[np.unique(f[rows])]+p.home)
            # Pair in metric space, including the two sides' reversed winding.
            from scipy.spatial import cKDTree
            gap=float(np.max(cKDTree(vs[1]).query(vs[0])[0]))
            if gap>2e-6:raise ValueError(('unpaired interface',i,j,gap))
            k=len(self.links)
            self.links.append(dict(parts=(i,j),cuts=cuts,layer=lamella,gap=gap,
                                   top=float(vs[0][:,2].max()),base=float(vs[0][:,2].min())))
            for c in cuts:self.bycut[c].append(k)
        O=b.index[ON];cells={}
        for i in O[::5]:
            a,d=b.parts[i].cell
            cells[a,d]=int(i)
        for (x,y),a in cells.items():
            cuts=[]
            for dx,dy in ((1,0),(0,1),(-1,0),(0,-1)):
                j=cells.get((x+dx,y+dy))
                if j is None:continue
                c=2*(min(x,x+dx) if dx else min(y,y+dy))+int(bool(dy))
                cuts.append(c)
                if min(dx,dy)<0:continue
                for k in range(5):side(a+k,j+k,5 if dx else 3,4 if dx else 2,[c])
            # Nested sheets peel under shear when the column perimeter is severed.
            for k in range(4):side(a+k,a+k+1,1,0,cuts,True)
        for k,i in enumerate(b.index[PE][:-1]):
            side(int(b.index[PE][(k-1)%24]),int(i),5,4,[12+k])
        for k,i in enumerate(b.index[SA][1:]):side(int(i-1),int(i),1,0,[36+k])
        for j,i in enumerate(b.index[CH].reshape(2,5,2)):
            c=53+5*j
            for k,(a,d) in enumerate(i):
                side(int(a),int(d),3,2,[c])
                if k:
                    for u in [a,d]:side(int(u-2),int(u),5,4,[c+k])
        self.open=np.zeros(len(self.links),bool)
        self.span=np.zeros(len(self.links))
        self.energy=np.zeros(len(self.links))
        self.kerf=np.zeros(len(b.cuts))
        self.edge_falloff={}
        for i,links in self.faces.items():
            part=b.parts[i]
            xyz=part.mesh[0]+part.home
            for j,_ in links:
                if self.links[j]['layer']:continue
                k=self.links[j]['cuts'][0]
                _,p,_,a,_,_=b.cuts[k]
                normal=A([cos(a),sin(a),0])
                d=(xyz-p)@normal
                side=np.sign((part.home-p)@normal)
                self.edge_falloff[i,j]=side,normal,np.exp(-(d/.0028)**2)

    def stroke(self,c,prev,load):
        b=self.b
        _,p,h,a,L,_=b.cuts[c]
        edge=b.knife
        lateral,along=(rot(-b.ka)@(edge-p))[:2]
        if abs(lateral)>.0012 or abs(along)>.002 or abs(b.ka-a)>.012:return
        if edge[2]>=self.depth[c] or prev<=edge[2]:return
        old=min(prev,self.depth[c],p[2]+h)
        self.depth[c]=edge[2]
        self.work[c]+=max(0,old-edge[2])*load
        rows=self.bycut[c]
        for j in rows:
            t=self.links[j]
            if t['layer']:continue
            top=t['top'];base=t['base']
            dz=max(0,min(top,old)-max(base,edge[2]))
            self.energy[j]+=load*dz/len(rows)
            self.span[j]=np.clip((top-edge[2])/max(1e-9,top-base),0,1)
        self.kerf[c]=min(.0014,self.work[c]*.019)
    def sever(self,c):
        # Last 0.1 mm is compressed against the board. Require positive work
        # on the individual pair as well as the full stroke energy.
        b=self.b
        if self.depth[c]>BOARD+.00011:return False
        for j in self.bycut[c]:
            t=self.links[j]
            if t['layer']:continue
            if self.energy[j]<=0 or self.depth[c]>t['base']+.00011:return False
        for j in self.bycut[c]:
            t=self.links[j]
            if t['layer']:
                if not all(k==c or b.ready[k] for k in t['cuts']):continue
                self.energy[j]=min(self.work[k] for k in t['cuts'])*.0008
            self.open[j]=True;self.span[j]=1
        return True
    def expose(self,i,v,f):
        # Remove buried polygons. The cut advances down both paired faces
        # together. The elastic opening follows the maximum measured wedge.
        b=self.b
        if i not in self.faces:return v,f
        keep=np.ones(len(f),bool);shift=np.zeros_like(v)
        xyz=v+b.parts[i].home
        for j,r in self.faces[i]:
            t=self.links[j];k=t['cuts'][0]
            if not self.open[j]:
                if t['layer'] or not self.span[j]:keep[r]=False
                else:keep[r]=xyz[f[r],2].mean(1)>=self.depth[k]
            if t['layer'] or self.span[j]<=0:continue
            side,normal,falloff=self.edge_falloff[i,j]
            w=falloff*np.clip((xyz[:,2]-self.depth[k]+.0002)/.004,0,1)
            shift+=side*self.kerf[k]*w[:,None]*normal
        return v+shift,f[keep]
