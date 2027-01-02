"""Cut-face juice films. g, J, m. Use the existing sweet lot for both phases.
Slots 0..71 are the original dry dose. Slots 72..119 start empty, one
mobile solute reservoir per cut wedge. Solvent stays in the apple ledger.
"""
import numpy as np
from model import motion, point, sat, G

class Juice:
    def __init__(self,b):
        l=b.L['sweet']
        self.n=len(l.m)
        self.parent=np.r_[np.full(self.n,-1),np.arange(48)]
        self.dry=l.m.copy()
        self.wet=np.zeros(48)
        self.inlet=np.zeros(48)
        self.exchanged=0.
        self.contact_pairs=0
        self.released=0.
        self.lift=np.zeros(48)
        self.speed=np.zeros(48)
        self.last_v=np.zeros(3)
        self.loss=0.
        self.offset=np.zeros((self.n+48,3))
        self.offset[:,2]=.0055
        for field in ('p','v','dr','origin','free','owner'):
            setattr(l,field,np.concatenate([getattr(l,field),getattr(b.flesh,field)]))
        l.m=np.r_[self.dry,self.wet]
        b.h.sucrose=np.zeros(48)

    def contact(self,b,p):
        # Highest occupied cut face under the grain. The rounded end
        # projection approximates a rolled sector. Exclude missing wedges.
        d=p[:,None,:2]-b.flesh.p[None,:,:2]
        c=np.cos(b.spin);s=np.sin(b.spin)
        x=d[...,0]*c+d[...,1]*s
        y=d[...,1]*c-d[...,0]*s
        r2=(x/.038)**2+(y/.016)**2
        z=b.flesh.p[:,2]+.0059+.17*y-.0021*r2
        ok=(r2<1.2)&(b.flesh.owner=='fruit')
        height=np.where(ok,z,-np.inf)
        idx=height.argmax(1)
        hole=~ok.any(1)
        # An aggregate in a gap rolls to its closest neighbouring face.
        idx[hole]=np.argmin(np.where(b.flesh.owner=='fruit',r2[hole],np.inf),1)
        rows=np.arange(len(p))
        scale=np.maximum(1.,np.sqrt(r2[rows,idx]/.88))
        delta=d[rows,idx]/scale[:,None]
        top=.006+.16*y[rows,idx]/scale-.0019*r2[rows,idx]/scale**2
        return idx,np.column_stack([delta,top])

    def deposit(self,ids,parent,offset):
        self.parent[ids]=parent
        self.offset[ids]=offset
        np.add.at(self.inlet,parent,self.dry[ids])

    def toss(self,b,u):
        # The bowl imparts impulses on upward acceleration. A wedge
        # separates under negative normal load, then falls back onto its
        # local bed. Dissipation and slip drive exchange in the wet contacts.
        from model import B, pose, xyz, pi, sin
        w=u*pi*10
        body=b.b['fruit'];fruit=b.flesh
        body.m=.43+.001*(fruit.m[fruit.owner=='fruit'].sum()+self.inlet.sum())
        if u<=1/60+1e-8:
            b.transfer['apple']=(fruit.p-body.x[:3]).copy()
            self.last_v=body.v[:3].copy()
        bowl=b.drive('fruit',pose(B+xyz(.016*sin(w),0,.038*sin(w)**2)*sin(pi*u),.32*sin(w)))
        dv=body.v[:3]-self.last_v;self.last_v=body.v[:3].copy()
        mass=.001*(fruit.m+b.h.sucrose)
        use=fruit.owner=='fruit'
        # Progressive contact over the compliant stack of wedges.
        drive=G+dv[2]/.05
        self.speed-=.05*drive
        self.lift+=.05*self.speed
        hit=(self.lift<0)&use
        impulse=mass[hit]*np.maximum(0,-self.speed[hit])
        self.loss=(.5*impulse*np.maximum(0,-self.speed[hit]-G*.05)).sum()
        self.lift[hit]=0.;self.speed[hit]=0.
        if hit.any():
            b.touch('fruit bowl rebound',impulse.sum()/.05,self.loss)
        p=b.transfer['apple'].copy();p[:,2]+=self.lift
        pos=point(bowl,p[use])
        fruit.v[use]=(pos-fruit.p[use])/.05
        fruit.p[use]=pos
        b.touch('toss',mass[use].sum()*motion(dv)/.05,
                .5*mass[use].sum()*motion(dv[:2])**2)
        self.shear=min(1.,motion(dv)/.43+abs(body.v[3])*.16)

    def exchange(self,b,active,rate):
        # Exchange equal volumes of juice between overlapping wet envelopes.
        # Resolve the two tapered ends and the centre of each rolled slice.
        # Flux carries dissolved solids AND sensible heat. Bound total outgoing
        # fraction per cell so a dry or isolated cell never gives up solute.
        h=b.h;f=b.flesh
        ids=np.flatnonzero(active&(h.juice>1e-8))
        if len(ids)<2:return
        axis=np.column_stack((np.cos(b.spin),np.sin(b.spin)))
        xy=f.p[ids,None,:2]+axis[ids,None,:]*np.array([-.021,0,.021])[None,:,None]
        i,j=np.triu_indices(len(ids),1)
        r2=np.sum((xy[i,:,None]-xy[j,None,:])**2,axis=-1).min((1,2))
        i,j=ids[i],ids[j]
        dz=f.p[i,2]-f.p[j,2]
        w=sat(1-r2/.034**2-(dz/.029)**2)
        use=w>0
        i,j,w=i[use],j[use],w[use]
        self.contact_pairs=len(w)
        if not len(w):return
        motion_factor=sat(motion(f.v[i]-f.v[j])/.33)
        w=w*(1+.4*motion_factor)
        sums=np.bincount(np.r_[i,j],np.r_[w,w],minlength=48)
        liquid=rate*w*np.minimum(h.juice[i],h.juice[j])/np.maximum(1,np.maximum(sums[i],sums[j]))
        ci=self.wet[i]/h.juice[i];cj=self.wet[j]/h.juice[j]
        flux=liquid*(ci-cj)
        self.exchanged+=abs(flux).sum()
        heat=liquid*((4.18+1.3*ci)*h.ta[i]-(4.18+1.3*cj)*h.ta[j])
        def net(x):return np.bincount(np.r_[j,i],np.r_[x,-x],minlength=48)
        dm=net(flux)
        cap=1.68*(h.am-h.vapA-h.aw-h.juice)+4.18*(h.aw+h.juice)+1.3*h.sucrose
        h.ta[:]=(cap*h.ta+net(heat))/(cap+1.3*dm)
        self.wet+=dm
        h.sucrose+=dm

    def mix(self,b):
        h=b.h;f=b.flesh;l=b.L['sweet']
        parent=self.parent[:self.n]
        hit=parent>=0
        grains=np.bincount(parent[hit],self.dry[hit],minlength=48)
        h.sucrose[:]=self.wet+grains
        bowl=f.owner=='fruit';dish=f.owner=='dish'
        exposed=(b.slices.min(1)[b.index]>.065)&(bowl|dish)
        shear=self.shear if b.a=='toss' else 0.
        press=float('palm fruit' in b.cont)
        # Estimated expressed water, limited by available apple moisture
        # and flow out of damaged cells. Additional thermal leakage is
        # integrated in Bake. No water is issued with the sugar.
        target=h.am*(.008+.021*sat(h.sucrose/.44)+.022*shear+.011*press)
        released=np.minimum(h.aw,np.maximum(0,target-h.juice)*exposed*
                            (1-np.exp(-.05*(.085+1.6*shear+.55*press))))
        h.aw-=released;h.juice+=released;self.released+=released.sum()
        capacity=np.maximum(0,h.juice*(1.96+.014*(h.ta-19))-self.wet)
        rate=.55+2.1*shear+1.4*press+.035*np.maximum(0,h.ta-20)
        dm=np.minimum(capacity,grains*(1-np.exp(-.05*rate)))
        dm=np.where((grains<1e-10)&(capacity>=grains),grains,dm)
        frac=np.minimum(1.,dm/np.maximum(grains,1e-25))
        self.dry[hit]*=1-frac[parent[hit]]
        self.wet+=dm
        # Agitation and squeeze drive rapid mixing. Slow capillary transport
        # continues on the resting bed while syrup remains connected.
        if b.a in ('sweet','toss'):
            self.exchange(b,bowl,.016+.78*shear)
        if b.a=='flatten' or (b.a in ('bake','rest') and b.t%10==0):
            self.exchange(b,dish,.014+.54*press if b.a=='flatten' else
                          min(.16,.006+.012*h.bubble+.024*h.soft.mean()))
        l.m[:self.n]=self.dry;l.m[self.n:]=self.wet
        self.sync(b)

    def sync(self,b):
        l=b.L['sweet'];f=b.flesh;bound=self.parent>=0
        p=self.parent[bound]
        l.owner[bound]=f.owner[p];l.free[bound]=f.free[p]
        l.p[bound]=f.p[p]+self.offset[bound]*(1-.32*sat(b.h.soft[p,None]/.995))
        l.v[bound]=f.v[p]

    def record(self,b):
        l=b.L['sweet']
        return dict(dry_g=self.dry.sum(),dissolved_g=self.wet.sum(),solvent_g=b.h.juice.sum(),
                    cold_expressed_g=self.released,transport_g=self.exchanged,contacts=self.contact_pairs,
                    coated=int((self.wet>1e-5).sum()),drift_g=l.m.sum()-25.2,
                    support_g={k:l.m[l.owner==k].sum() for k in np.unique(l.owner)},
                    plated_g=[l.m[l.owner=='plate'+str(i)].sum() for i in range(4)])
