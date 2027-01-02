"""Shallow sauce pool, stirred inclusions, wet contact and leading-edge pickup."""
import numpy as np
from vessel import OUTER,EDGE,A,H,BOWL,lip
from pool_surface import Surface,size
from stations import RHO

class Pool:
    def __init__(self):
        self.tracers=[]
        self.last=None
        self.wet={}
        self.stroke=0.
        self.work=0.
        self.picked=0.
        self.immersed=False
        self.charge=0.
        self.mix={'lemon':0.,'parsley':0.}
        self.heat_J=0.

    size=staticmethod(size)

    def enter(self,key,mass,xy):
        self.tracers.append([key,mass,xy.copy(),0.,21.])

    def step(self,p,dt,pos,rots,vel):
        pan=pos['Saute'];pr=rots['Saute']
        rot=rots['Spoon']
        rel=pr.T@(pos['Spoon']-pan)-[*p.liquid_xy,.007]
        basis=pr.T@rot
        edge=EDGE@basis.T+rel
        # Material point on the straight leading edge. Do not difference
        # changing sets of vertices when measuring the speed of the tool.
        point=basis@[A,0,H]+rel
        lowest=float(rel[2]+(OUTER@basis[2]).min())
        total=sum(p.pan.values())
        surface=Surface(total,rel,basis,pr)
        r,d=surface.radius,surface.depth
        ends=np.roll(edge,-1,axis=0)
        mid=(edge+ends)*.5
        front=(EDGE[:,0]>=A-1e-8)&(np.roll(EDGE[:,0],-1)>=A-1e-8)
        wet=np.maximum(0.,surface.height(mid[:,:2])-mid[:,2])
        ds=np.linalg.norm(ends-edge,axis=1)
        area=float(wet@ds) if lowest>=-1.e-6 else 0.
        delta=point[:2]-(self.last[:2] if self.last is not None else point[:2])
        self.last=point.copy()
        speed=np.linalg.norm(delta)/dt
        shear=min(1.,area/.000105)
        travel=min(.025,speed*dt)*shear
        if not area:travel=0.
        self.stroke+=travel
        drag=min(.25,(.09+480.*area)*speed)*shear
        self.work+=drag*travel
        f=-pr[:,:2]@delta*drag/max(1.e-8,speed*dt)
        p.reaction['Spoon']=p.reaction.get('Spoon',np.zeros(3))+f
        p.reaction['Saute']=p.reaction.get('Saute',np.zeros(3))-f
        # Keep parcels separate after impact. Interfacial heat can conduct
        # at rest, but entrainment and advection need measured wet shear.
        totals=dict.fromkeys(self.mix,0.)
        mixed=totals.copy()
        heat=0.
        if self.tracers:
            xy=np.array([a[2] for a in self.tracers])
            sep=np.linalg.norm(xy-point[:2],axis=1)
            exchange=np.exp(-(sep/.046)**2)
            shift=delta*shear
            xy+=exchange[:,None]*shift*.78
            # Nearby neighbours advect differently across the lip.
            xy+=np.outer(exchange*np.sin(244*xy[:,0]+127*xy[:,1]),[-shift[1],shift[0]])*.61
            xy*=np.minimum(1.,.95*r/np.maximum(1e-9,np.linalg.norm(xy,axis=1)))[:,None]
            for a,v,w in zip(self.tracers,xy,exchange):
                key,mass,_,frac,T=a
                a[2]=v
                a[3]=1.-(1.-frac)*np.exp(-travel*w/.027)
                a[4]+=(p.butterT-T)*(1-np.exp(-dt*.72-travel*w/.013))
                heat+=mass*(3960 if key=='lemon' else 3400)*(a[4]-T)
                totals[key]+=mass
                mixed[key]+=mass*a[3]
            self.mix={key:mixed[key]/max(1e-12,totals[key]) for key in totals}
            p.butterT-=heat/max(1.,2400*(total-sum(totals.values())))
            self.heat_J+=heat
        # Swept section + gravity flow over the wetted edge. Advance
        # cannot capture a column beneath the edge. The retained volume is
        # bounded at every step by the gravity plane through the LOW rim.
        out=0.
        rho=RHO['sauce']
        tilt=np.degrees(np.arccos(np.clip(rot[2,2],-1.,1.)))
        capacity=BOWL.allowance(rot)*rho
        held=sum(p.ladle.values())
        leading=wet[front]
        advance=float(delta@basis[:2,0])/max(.1,np.linalg.norm(basis[:2,0]))
        immersion=float(surface.height(point[:2])-point[2])
        touching=immersion>0 and leading.max()>0 and lowest>=0.
        if touching and self.charge:self.immersed=True
        # Mixed sauce enters during a dip, including while levelling.
        # A steep stirrer also undergoes this test but has no retention.
        section=float(leading@ds[front])
        flux=float((leading**1.5)@ds[front])*.61*(2./3.)*np.sqrt(2*9.81)
        if touching and capacity>held and min(self.mix.values())>.85:
            inflow=(flux*dt+section*max(0.,advance)*.83)*rho
            out=max(0.,min(total,capacity-held,inflow))
            if out:
                # Keep the actual surface above the intake through the last
                # increment, including recession as inventory is withdrawn.
                trial=Surface(total-out,rel,basis,pr)
                if trial.height(point[:2])<point[2]:
                    lo,hi=0.,out
                    for _ in range(10):
                        test=.5*(lo+hi)
                        if Surface(total-test,rel,basis,pr).height(point[:2])>=point[2]:lo=test
                        else:hi=test
                    out=lo
                frac=out/max(1.e-12,total)
                for key in p.pan:
                    m=p.pan[key]*frac
                    p.pan[key]-=m;p.ladle[key]+=m
                temp=p.butterT+sum(a[1]*(a[4]-p.butterT) for a in self.tracers)/max(total,1.e-12)
                if held+out>0:p.ladleT=(p.ladleT*held+temp*out)/(held+out)
                for a in self.tracers:a[1]*=1-frac
                self.picked+=out
                p.reaction['Spoon']-=out*(vel['Spoon'][:3]-vel['Saute'][:3])/dt
        self.surface=Surface(total-out,rel,basis,pr) if out else surface
        z=self.surface.height(point[:2])
        local=point+[*p.liquid_xy,.007]
        retained=sum(p.ladle.values())
        level=(pos['Spoon'][2]+BOWL.level(rot,retained/rho)) if retained>1.e-10 else None
        if retained>capacity+1.e-9:raise RuntimeError('Overflow left in spoon')
        self.wet=dict(lip_pan_m=local,lip_world_m=pan+pr@local,
            lowest_lip_world_m=pos['Spoon']+rot@lip(rot,True),
            floor_gap_m=lowest,free_surface_m=.007+z,free_surface_before_m=.007+surface.height(point[:2]),
            surface_world_m=pan+pr@np.r_[local[:2],.007+z],radius_m=self.surface.radius,
            central_depth_m=self.surface.depth,displaced_m3=self.surface.displaced,
            immersion_m=max(0.,z-point[2]),intake_section_m2=section,
            tilt_deg=tilt,retained_capacity_kg=capacity,held_kg=retained,fill_world_z_m=level,
            wetted_m2=area,drag_N=drag,speed_m_s=speed,stroke_m=self.stroke,work_J=self.work,
            dispersion=self.mix.copy(),exchange_J=self.heat_J,pickup_kg=out,picked_kg=self.picked,
            charge_kg=self.charge,advance_m=advance,parcel_C={k:sum(a[1]*a[4] for a in self.tracers if a[0]==k)/
            max(1e-12,sum(a[1] for a in self.tracers if a[0]==k)) for k,v in totals.items() if v>1e-9})
