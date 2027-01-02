"""Orthographic common aperture. RGB and thermal use the same depth winner."""
import ctypes as ct
from time import perf_counter
from PIL import Image,ImageDraw,ImageFont
from .native import load
from .geometry import *
from .host import centre
views={
 'wide':([-47,38,53],(0,-.58,1),1280),
 'board':([0,12,19],(0,0,1),582),
 'rinse':([*WATER[:2],90],(.16,-.56,1),510),
 'macro':([0,0,26],(.34,-.54,1),301),
 'side':([289,93,74],(.6,-1,.76),868),
 'service':([367,6,54],(1,-.05,2.9),530),
 'skin':([0,78,24],(.13,-.63,1),284),
 'detail':([393,-111,46],(.05,-.28,1),262),
 'length':([393,111,46],(-.14,-.94,1),266)}
def projection(c,v,width,dim,pan=False):
    z=V(v)/np.linalg.norm(v);x=np.cross([0,1,0] if not pan else [-1,0,0],z);x/=np.linalg.norm(x)
    y=np.cross(x,z)
    r=V([x*dim[0]/width,y*dim[0]/width,z])
    return np.r_[r.flatten(),np.r_[V(dim)/2-.5,0]-r@c]
def atlas(g):
    it=Image.new('L',(256,192))
    d=ImageDraw.Draw(it)
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',37)
    for j,n in enumerate(['GRIDDLE','SALAD',*['%.1f g'%x for x in g]]):
        d.text((128,48*j+23),n,font=font,anchor='mm',fill=255)
    return np.asarray(it)
class Camera:
    def __init__(self,threads=14):
        self.threads=threads
        self.jet=tube('water',16,WATER,[(z,4) for z in np.linspace(-430,0,68)],n=10)
        self.patches=model()+[self.jet]
        self.names=['unknown','knife','tub_a','tub_b']
        verts=[];faces=[];groups=[];n=0;i=0
        for patch in self.patches:
            if patch.owner not in self.names:self.names.append(patch.owner)
            nv=len(patch.p)
            verts.append(np.c_[patch.p,patch.n])
            faces.append(patch.f+n)
            i+=len(patch.f)
            groups.append([n,n+nv,i,patch.mat,self.names.index(patch.owner),int(not patch.seam)])
            n+=nv
        self.groups=V(groups,'i4')
        self.obj=np.vstack(verts).astype('f')
        self.base=self.obj[:,:3].copy()
        self.distorted=[]
        self.bounds=[(g.p.min(0)+g.p.max(0))*.5 for g in self.patches]
        self.extents=[np.ptp(g.p,axis=0)*.5 for g in self.patches]
        self.f=np.vstack(faces).astype('i4')
        self.look=V([[*bytes.fromhex(c),r,m,t] for _,c,r,m,t in M],'f')
        self.seeds=np.vstack((seeds(0),seeds(1))).astype('f')
        self.info=np.zeros((len(self.names),17),'f')
        for n,o in enumerate(self.names):
            self.info[n,:9]=I.flatten()
            self.info[n,12:15]=next((M[i.mat][4] for i in self.patches if i.owner==o),0)
        self.rgb=np.empty((648,1152,3),'u1')
        self.fields=np.empty((3,162,288),'u2')
    def prepare(self,h,view):
        for n,o in (enumerate(self.names) if view is not None else ()):
            if o in h.ids:
                p,R=h.pose(o);self.info[n,:12]=[*R.flatten(),*p]
            if o in h.temp:
                self.info[n,12:15]=h.temp[o]
                self.info[n,15]=min(1,h.film[o]*22)
                self.info[n,16]=h.residue if o=='knife' else int(o.startswith('c2'))
        for n,g in enumerate(self.patches):
            if g.seam:self.groups[n,5]=int(g.seam in h.broken)
        for a,b in self.distorted:self.obj[a:b,:3]=self.base[a:b]
        self.distorted=[]
        if getattr(h,'fractures',[]) or getattr(h,'active',None) in h.broken:
            seam=h.active
            H,Q=h.pose('knife')
            for j,g in enumerate(self.patches):
                if not g.owner.startswith(seam[:2]):continue
                if g.seam and g.seam!=seam and g.seam not in h.broken:continue
                P,R=h.pose(g.owner)
                a,b=self.groups[j,:2]
                T=Q.T@R
                v=Q.T@(P-H)
                mid=T@self.bounds[j]+v
                extent=abs(T)@self.extents[j]
                if abs(mid[1])>1.24+extent[1] or abs(mid[0])>55+extent[0] or mid[2]+extent[2]<0:continue
                local=g.p@T.T+v
                # 0.08 mm edge to 2.44 mm spine. Local elastic compression
                # decays inward from either surface of the advancing wedge.
                side=np.sign((T@centre(g.owner)+v)[1])
                z=local[:,2]
                thickness=np.interp(z,[-.02,0.,4.,44.],[0.,.055,.48,1.23])
                offset=np.maximum(0.,thickness-side*local[:,1])
                valid=(z>=0)&(side*local[:,1]>-1.05)&(abs(local[:,0])<55)
                if g.seam==seam and np.any(valid):self.groups[j,5]=1
                if np.any(valid & (offset>1.e-8)):
                    self.obj[a:b,:3]=g.p+(side*valid*offset)[:,None]*T[1]
                    self.distorted.append((a,b))
        self.groups[-1,5]=int(bool(getattr(h,'jet',0)))
        if self.groups[-1,5]:
            rng=np.random.default_rng(799+h.tick)
            a=np.linspace(0,1,68)
            j=self.obj[-680:,:3].reshape(68,10,3)
            z=h.impact_z if getattr(h,'intercept',None) else -153
            j[:,:,2]=(z+a[:,None]*(h.outlet[2]-z))
            # Falling water narrows with speed, area = volume flux / velocity.
            flux=h.jet*1000.
            speed=np.sqrt((flux/(np.pi*4**2))**2+19620*(h.outlet[2]-z)*(1-a))
            radius=np.sqrt(flux/(np.pi*np.maximum(.01,speed)))
            ripples=rng.normal(0,.14,(68,1,2))*(1-a[:,None,None])
            j[:,:,:2]=h.outlet[:2]+(self.jet.p[:,:2].reshape(68,10,2)-WATER[:2])*(radius[:,None,None]/4)+ripples
        if view is None:return
        c,v,w=views[view]
        if view=='macro':c=[*h.pose('knife')[0][:2],27]
        self.cams=V([projection(c,v,w,(1152,648),view=='service'),projection(c,[-.48,.31,1],max(w*1.2,450),(1024,1024))],'f')
        self.labels=atlas([a-(b or 0) for a,b in zip(h.loads,h.tare)])
