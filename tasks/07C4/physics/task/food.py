"""Shared material coordinates. Define contact nodes, blade seams and paired cut planes before reset."""
import numpy as np
from scipy.spatial import ConvexHull,HalfspaceIntersection
from plan import NAMES,RIM,HOME
LOTS=["couscous","spring_onion","red_pepper","cucumber","feta","pine_nuts"]
class Batch:
    def __init__(self,cut_inventory=False):
        self.food=[]; self.cuts=[];self.joints=[];self.shots=[];self.rng=np.random.default_rng(704)
        self.grains(792)
        self.onions();self.pepper(cut_inventory);self.cuke();self.feta()
        self.pile('nutcup',5,51,.00365,.009)
        self.pile('nutcupB',5,52,.00365,.009)
    def add(self,lot,parent,board,p,kg,nodes,mesh=None):
        i=len(self.food)
        self.food.append(dict(lot=LOTS[lot],parent=parent,start=np.array([*HOME[board],0])+p,
            path="/World/F_%04d_%s"%(i,LOTS[lot]),kg=kg,nodes=nodes,board=NAMES.index(board),mesh=mesh,id=i))
        return i
    def link(self,a,b,p,axis,area):
        r=self.food[a];point=np.array([*HOME[NAMES[r["board"]]],.012])+p
        self.joints.append((a,b,point,axis,area))
    def cuts_for(self,board,lot,axis,xs,watch=False):
        if watch:self.shots.append(len(self.cuts)+len(xs)//2)
        for x in xs:self.cuts.append((board,axis,x,LOTS[lot]))
    def grains(self,n):
        # Conserve total dry packing volume. Vary the mass carried by
        # each independent contact, including fine parcels between dice.
        sizes=self.rng.uniform(.68,1.21,n)
        radius=.00362*sizes*np.cbrt(424/np.sum(sizes**3))
        mass=.1*radius**3/np.sum(radius**3)
        r0,r1,h=RIM['graincup']
        pitch=2*radius.max()+.00024
        grid=np.mgrid[-10:11,-10:11].reshape(2,-1).T.astype(float)
        grid[:,0]+=.5*(grid[:,1]%2)
        grid[:,1]*=np.sqrt(.75)
        i=0
        for z in np.arange(.0042+radius.max(),h-radius.max(),pitch):
            phi=self.rng.uniform(0,2*np.pi)
            c,s=np.cos(phi),np.sin(phi)
            xy=pitch*(grid+self.rng.uniform(-.45,.45,2))@np.array([[c,s],[-s,c]])
            xy+=self.rng.uniform(-.00006,.00006,xy.shape)
            inside=np.linalg.norm(xy,axis=1)<r0+(r1-r0)*(z-.004)/(h-.004)-1.16*radius.max()
            for x,y in self.rng.permutation(xy[inside]):
                self.add(0,'couscous','graincup',[x,y,z],mass[i],[[0,0,0,radius[i]]])
                i+=1
                if i==n:return
        raise ValueError("Insufficient dry cup capacity")
    def pile(self,name,lot,n,r,mass):
        r0,r1,h=RIM[name];spacing=r*2.07
        positions=[]
        for l in range(14):
            z=.0042+r+spacing*(.73 if lot==5 else .86)*l
            lim=min(r1,r0+(r1-r0)*(z-.004)/(h-.004))-r*(1.39 if lot==5 else 1.18)
            layer=[]
            for j in range(-9,10):
                for i in range(-9,10):
                    x=(i+.5*(j%2)+.5*(l%2))*spacing;y=(j*.866+.289*(l%2))*spacing
                    if lot==5:x*=1.40;y*=.81
                    if x*x+y*y<lim*lim:layer.append(np.array([x,y,z])+self.rng.uniform(-.000065,.000065,3))
            self.rng.shuffle(layer);positions+=layer
            if len(positions)>=n:break
        assert z+r<h and len(positions)>=n
        for p in positions[:n]:
            self.add(lot,LOTS[lot],name,p,mass/n,[[0,0,0,r]] if lot==0 else [[q,0,0,.00234] for q in (-.00265,0,.00265)])
    def onions(self):
        board='onionboard';e=np.linspace(-.086,.086,18)
        for stalk,(y,m,r) in enumerate([(-.015,.018,.0057),(.015,.021,.0063)]):
            def radius(x):return r*(1.24-.43*((x+.086)/.172)+.09*np.cos(61*x-1))
            rr=np.array([radius(x) for x in e]);vol=(rr[:-1]+rr[1:])**2
            for i,(a,b) in enumerate(zip(e,e[1:])):
                rad=(rr[i]+rr[i+1])*.5
                p=np.array([(a+b)/2,y,.012+.0077])
                idx=self.add(1,'onion%d'%stalk,board,p,m*vol[i]/vol.sum(),
                     [[0,0,0,rad*.98]],(b-a,rr[i],rr[i+1],i/16))
                if i:self.link(idx-1,idx,[a,y,.0077],0,2.4*rr[i]**2)
        self.cuts_for(board,1,0,e[1:-1])
    def pepper(self,cut_inventory):
        import bell
        bell.build(self,cut_inventory)
    def cuke(self):
        board='cukeboard';r=.0181;xs=np.linspace(-.069,.069,13);ys=[-r,-.006,.006,r];zs=ys
        circle=[[0,np.cos(a),np.sin(a),-r] for a in np.arange(48)*np.pi/24]
        ids={};vols=[]
        for i,x in enumerate(xs[:-1]):
            for j,y in enumerate(ys[:-1]):
                for l,z in enumerate(zs[:-1]):
                    key=(i,j,l);lo=np.array([x,y,z]);hi=np.array([xs[i+1],ys[j+1],zs[l+1]])
                    mid=(lo+hi)/2
                    planes=np.vstack([np.c_[np.eye(3),-hi],np.c_[-np.eye(3),lo],circle])
                    p=HalfspaceIntersection(planes,mid).intersections
                    p=np.unique(p.round(10),axis=0)
                    v=ConvexHull(p).volume;vols.append(v)
                    c=mid.copy()
                    if j!=1 and l!=1:c[1:]*=.84
                    rad=.00577 if j==1 or l==1 else .00495
                    idx=self.add(3,'half_cucumber',board,c+[0,0,.012+r],0,[[0,0,0,rad]],(p-c,c,r))
                    ids[key]=idx
                    for d in range(3):
                        if key[d]==0:continue
                        prev=list(key);prev[d]-=1
                        pts=p[np.abs(p[:,d]-lo[d])<1e-7]
                        self.link(ids[tuple(prev)],idx,pts.mean(0)+[0,0,r],d,ConvexHull(np.delete(pts,d,axis=1)).volume)
        for idx,v in zip(ids.values(),vols):self.food[idx]['kg']=.143*v/sum(vols)
        self.cuts_for(board,3,2,[r+z for z in zs[1:-1]])
        self.cuts_for(board,3,1,ys[1:-1]);self.cuts_for(board,3,0,xs[1:-1],True)
    def feta(self):
        half=np.array([.032,.023,.008]);sites=self.rng.uniform(-half,half,(52,3))
        def cell(i):
            s=sites[i]
            planes=np.vstack([np.c_[np.eye(3),-half],np.c_[-np.eye(3),-half],
                       [[*(2*(q-s)),s@s-q@q] for j,q in enumerate(sites) if j!=i]])
            return HalfspaceIntersection(planes,s).intersections
        sites=np.array([cell(i).mean(0) for i in range(len(sites))])
        cells=[];ids=[]
        for i in range(len(sites)):
            pts=cell(i);c=pts.mean(0);v=ConvexHull(pts).volume;rad=(v/5.)**(1/3)
            idx=self.add(4,'feta_block','fetaboard',c+[0,0,.012+half[2]],.05*v/np.prod(2*half),
                         [[0,0,0,rad]],pts-c)
            for j,q in enumerate(cells):
                joint=pts[np.min(np.linalg.norm(pts[:,None]-q[None,:],axis=2),axis=1)<1e-7]
                if len(joint)>=3:
                    u=joint-joint.mean(0);a=ConvexHull(u@np.linalg.svd(u,full_matrices=False)[2][:2].T).volume
                    self.link(idx,ids[j],joint.mean(0)+[0,0,half[2]],3,a)
            cells.append(pts);ids.append(idx)
