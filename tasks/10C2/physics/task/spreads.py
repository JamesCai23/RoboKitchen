"""Finite-volume spread layers. Mass in g, enthalpy in J, distances in mm."""
from .mechanics import *
from .pastry import cut_profile,limit,anatomy,field

step=1.25
Y,X=np.mgrid[-25:25.1:step,-25:25.1:step]
Acell=step**2
rho=(1.24,.96)
def enthalpy(j,T):
    return 3.35*T if not j else 2.95*T+24*np.clip((T-16)/19,0,1)

def temperature(j,H):
    if not j:return H/3.35
    return np.where(H<=47.2,H/2.95,np.where(H<127.25,16+(H-47.2)/(2.95+24/19),(H-24)/2.95))

def depth(g,j):
    return g*1000/(rho[j]*Acell)

def scoop_depth(g,j):
    # Smooth flattened underside of a loaded spatula, integrated over area.
    return g*1000*(1.34 if j else 1.57)/(pi*13*15*rho[j])

def footprint(x,y,j=0):
    return np.maximum(0,1-(x/13)**2-(y/15)**2)**(.34 if j else .57)

def create_face(p,body,upper):
    z,mask=cut_profile(p,upper,X,Y)
    index=p.index*2+int(upper)
    rng=np.random.default_rng(912+index)
    track=rng.uniform(-.68,.68)
    skew=rng.uniform(-3.4,3.4)
    stroke=rng.uniform(8,12)
    # Local curd structure, and slip variations across the width of this
    # particular stroke. A different orientation and bend on every face.
    along=X*cos(track)+Y*sin(track)
    across=Y*cos(track)-X*sin(track)-skew
    curd=np.tanh(field(692+index,X,Y,6.1)+.39*field(715+index,X,Y,2.6))
    rake=across+.014*along**2+.68*curd
    slip=np.tanh(field(304+index,along*.23,rake,2.2))
    body.dress=Obj(index=index,z=z,mask=mask,upper=upper,base=p,body=body,
       g=np.zeros((2,*X.shape)),energy=np.zeros((2,*X.shape)),melt=np.zeros_like(X),
       T=np.zeros((2,*X.shape)),work=np.zeros(2),transferred=np.zeros(2),
       texture=field(245+index,X,Y,3.4),track=track,
       skew=skew,stroke=stroke,curd=curd,slip=slip,
       draw=np.zeros((2,2)),peak=np.zeros(2),flux=np.zeros(2))
    f=body.dress
    assert f.g.shape==(2,41,41)
    f.slope_noise=np.tanh(f.texture)
    f.metrics=np.zeros((2,10))
    flow=(f.g,f.energy,f.z,f.mask,f.melt,f.curd,f.slip,f.slope_noise)
    thermal=(radial,f.T,f.flux,f.metrics)
    for a in (*flow,*thermal,p.temp):
        assert a.flags.c_contiguous and a.dtype==(np.bool_ if a is f.mask else np.float64)
    f.flow_ptr=[a.ctypes.data for a in flow]
    f.thermal_ptr=[a.ctypes.data for a in thermal]
    return f

def report(face):
    layers=[]
    for j,(g,lo,avg,hi,melt,area,x,y,peak,stored) in enumerate(face.metrics.tolist()):
        if not area:continue
        layers.append(dict(g=g,T_C=[lo,avg,hi],melt_g=melt,area_mm2=area,
            centroid_mm=[x,y],peak_mm=peak,advected_g_mm=face.draw[j].copy(),
            shear_J=face.work[j],contact_N=face.peak[j],delivered_J=face.transferred[j],
            absorbed_J=face.flux[j],stored_J=stored))
    return dict(face=face.body.key,layers=layers)

radial=np.hypot(X,Y)

def exchange(f,tick):
    from .kernels import lib
    p=f.base
    lib.exchange_face(tick%6==0,p.r,p.baked_g,p.temp.ctypes.data,*f.flow_ptr,*f.thermal_ptr)

class Service:
    def spread(self,p,body,k):
        f=body.dress
        q=self.b['spreader']
        pot=self.b[k]
        j=int(k==C)
        # Asymmetric portions from each original allocation, opposite share
        # on the other half. No new lot, no adjustment to issued amounts.
        ratio=.53+.048*sin(4.21*p.index+.73*j)
        capacity=(12.25 if j else 12.28)*(1-ratio if f.upper else ratio)
        self.on('apply '+k+' '+body.key)
        last=f.index==15 and j and self.link and self.review
        if last:self.link.approach('stroke',body.p+V(-30,0,34),166,(-.12,-1,.84))
        assert mass(q.lot)<1e-7
        yield from self.route(q,pot.p+Z*(pot.h+31),1081)
        def pick(x,prev,dt):
            penetration=pot.p[2]+pot.level()-x.p[2]
            if penetration<=0 or dist(x.p[:2],pot.p[:2])>=pot.r-16:return
            g=mass(x.lot)
            dq=take(pot.lot,min(max(0,capacity-g),dt*55*sqrt(penetration)))
            dm=mass(dq)
            if dm:
                x.t=(x.t*g+pot.t*dm)/(g+dm)
                x.lot+=dq
                self.sound(2,dm*.031,x.p)
                self.contact=max(self.contact,min(3.,.29*penetration))
        if p.index==0 and j and not f.upper:
            self.mark('cream_pick',10,pot.p+Z*27,178,(.15,-.48,1))
        yield from self.drive(q,pot.p+V(-10,0,3),10,stop=pot.p[2]+3,fn=pick)
        yield from self.drive(q,pot.p+V(10,0,3),9,stop=pot.p[2]+3,fn=pick)
        pickup=mass(q.lot); loaded_C=q.t
        assert abs(pickup-capacity)<.0001,(pickup,capacity,body.key,k)
        center=body.p.copy()
        axis=V(cos(f.track),sin(f.track),0)
        cross=V(-axis[1],axis[0],0)
        center+=cross*(f.skew+j*2.75)
        center[2]+=float(np.median(f.z[f.mask]))+(8.45 if j else 3.4)
        reach=f.stroke*(.64 if j else 1.26)
        if p.index and j:
            # Wider off-axis cream strokes, driven by the same blade and loaded mass.
            reach*=1.25+.35*sin(1.7*f.index)
            center+=cross*(1.9*cos(1.5*f.index))
        origin=center-reach*axis
        end=center+reach*axis+cross*(1.5+sin(f.index))
        if last:self.link.approach('stroke',body.p+V(-30,0,34),166,(-.12,-1,.84))
        yield from self.route(q,origin+Z*31,1081)
        initial=mass(body.lot)
        start=self.tick
        from .kernels import lib
        species=unit(k)
        assert pickup==q.lot[species]
        reaction=np.empty(5)
        reaction_ptr=reaction.ctypes.data
        def transfer(x,prev,dt):
            # Keep NumPy's vector power and the original distance reduction.
            # Everything depending on the changing height field is one call.
            foot=footprint(X+body.p[0]-x.p[0],Y+body.p[1]-x.p[1],j)*f.mask
            ds=dist(x.p[:2],prev[:2])
            g=x.lot[species]
            H=enthalpy(j,x.t) if g>1.e-9 else 0.
            lib.press(j,dt,ds,x.p[0]-prev[0],x.p[1]-prev[1],body.p[2],x.p[2],
                      g,H,*f.flow_ptr,foot.ctypes.data,reaction_ptr)
            force,dm,x.flex,draw_x,draw_y=reaction.tolist()
            if not force:return
            self.contact=max(self.contact,force)
            f.peak[j]=max(f.peak[j],force)
            f.work[j]+=force*ds*.001
            if g>1.e-9:
                x.lot[species]-=dm
                body.lot[species]+=dm
                f.transferred[j]+=dm*H
                self.dish.load+=dm
                p.film[j]+=dm
                self.sound(2,dm*.029,x.p)
            if ds>1.e-6:
                f.draw[j,0]+=draw_x
                f.draw[j,1]+=draw_y
                self.sound(1,force*ds*.00055,x.p)
            self.dish.applied=force
            # The guide takes 65% of the normal reaction.
            x.v[2]+=force*dt*.35e6/x.weight()
        if p.index==0 and (j or not f.upper):
            self.mark('cream_top' if f.upper else 'cream' if j else 'jam',18 if j else 10,
                      center+Z*6,122,(.19,-1,.81))
        if f.index==15 and j:
            # From the descending loaded blade through its withdrawal.
            self.mark('stroke',28,body.p+V(-30,0,34),166,(-.12,-1,.84))
        yield from self.drive(q,origin-Z*2,7,fn=transfer)
        yield from self.drive(q,end-Z*2,9,fn=transfer)
        yield from self.drive(q,end+Z*31,5,fn=transfer)
        residue=mass(q.lot)
        assert mass(body.lot)-initial>capacity*.91,(body.key,k,capacity,residue,f.peak[j])
        self.event('loaded contact',face=body.key,k=k,ticks=[start,self.tick],pickup_g=pickup,
            pickup_C=loaded_C,tool_C=q.t,transfer_g=pickup-residue,residue_g=residue,
            pot_g=mass(pot.lot),peak_N=f.peak[j],shear_J=f.work[j],field=report(f))
        if residue:self.remains+=take(q.lot,100)
        p.width[j]=max(p.width[j],(f.g[j]>1e-6).sum()*Acell/(pi*p.r**2))
        if p.index==7 and j and f.upper:
            dock=V(1577,-3070,915)
            yield from self.route(q,dock+Z*48,1081)
            if last:self.link.approach('released',plate+Z*20,764,(.05,-.74,1))
            yield from self.land(q,dock,'stand')
