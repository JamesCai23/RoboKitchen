"""Local two-layer conduction, pan contact, humid headspace and mushroom water."""
import numpy as np
from recipe import PAN, PAN_FLOOR

import batch

def exchange(k,dt,first=True):
    f,p=k.food,k.pan
    n=len(f.mass)
    if not hasattr(k,'thermal_inputs'):
        g=f.mass*1000
        cap=np.select([k.meat,k.fungus,k.clove,k.kind=='courgette'],[.56,.41,.45,.62],0.)*g
        k.thermal_inputs=np.vstack((g,k.thick,cap,k.meat,k.fungus,k.veg))
        k.heat_geo=np.empty((2,n))
        k.heat_pan=np.array([PAN[0],PAN[1],PAN_FLOOR])
        k.heat_out=np.empty((5,n))
        k.kinetics=np.empty((6,n))
        assert all(a.flags.c_contiguous and a.dtype==np.float64 and a.shape==(n,)
                   for a in (k.temp,k.core,k.dried,k.refill,k.crust_C))
    if first:
        assert f.xyz.shape==(n,3) and f.xyz.dtype==np.float32 and f.xyz.flags.c_contiguous
        k.inpan=np.empty(n,bool)
        batch.panside(n,*batch.ptr(f.xyz,k.heat_pan,k.heat_geo,k.inpan))
    shell=k.temp
    bath=np.array([p.level,p.water,p.bath,p.metal,k.lid,p.lots['olive_oil']],float)
    rate=k.kinetics
    batch.skillet(n,dt,*batch.ptr(bath,k.heat_geo,k.inpan,k.thermal_inputs,
        shell,k.core,k.dried,k.refill,k.crust_C,k.heat_out,rate))
    displaced,wall_j,wet_j,leak,cp=k.heat_out
    p.displaced_ml=float(displaced.sum())*min(1,p.free/45)
    np.expm1(rate[:5],out=rate[:5])
    for field,change in zip((k.brown,k.setmeat,k.soft,k.veg_soft,k.glaze),rate):
        field+=(1-field)*(-change)
    demand=np.maximum(k.dried*.91-k.refill,0)*(-np.expm1(rate[5]*k.soft/46))
    g=k.thermal_inputs[0]
    demand*=min(1.,p.water/max(demand.sum(),1e-10))
    shell+=(p.bath-shell)*demand*4.18/(.43*cp+demand*4.18)
    k.refill+=demand;p.mushroom_g+=float(demand.sum())
    k.water_deficit=(k.dried-k.refill)/g
    k.collapse=.105*k.soft+.62*k.water_deficit
    k.sizzle=float(np.sum(leak)/dt)
    p.heat(dt,k.power,k.lid,float(wall_j.sum()),float(wet_j.sum()))
    k.vapor+=p.last_vapor+float(leak.sum())

def splash_skin(k):
    """Waves from the actual stirrer plus vapor nucleation sites.
    Each bubble grows at the local boiling flux and collapses on venting.
    """
    p=k.pan
    depth=max(.00001,p.level-PAN_FLOOR)
    rim=np.interp(depth,[0,.003,.011,.029,.045],[.112,.119,.125,.132,.137])
    xy=k.water_xy*rim
    swirl=k.tools.xyz[k.ti['Sticks']]
    speed=np.linalg.norm(k.tools.vel[k.ti['Sticks']])
    s=xy+PAN[:2]-swirl[:2];dist=np.linalg.norm(s,axis=1)
    wake=min(.004,speed*.008)*np.clip((p.level+.01-swirl[2])/.013,0,1)
    waves=wake*np.exp(-dist/.051)*np.sin(dist*230-k.t*25)
    if abs(p.impact_h)>1.e-8:
        d2=((xy+PAN[:2]-p.impact_xy)**2).sum(axis=1)
        ripple=np.exp(-d2/.00051)-.25*np.exp(-d2/.00204)
        waves+=p.impact_h*(ripple-ripple.mean())
    boil=min(1.,p.boiling/.11)
    x,y=xy.T
    waves+=.00085*boil*(np.sin(180*x+19*k.t)*np.cos(230*y-11*k.t)+.6*np.sin(x*300+y*160-27*k.t))
    rr=np.linalg.norm(xy,axis=1)
    waves+=.0011*np.exp((rr-rim)/.0015)
    z=PAN_FLOOR+depth+np.maximum(-depth*.88,waves)
    col=np.array([.68,.44,.09])*(1-min(1,p.lots['ketchup']/8))+np.array([.425,.083,.012])*min(1,p.lots['ketchup']/8)
    points=np.c_[xy+PAN[:2],z]
    colors=col*(1+np.clip(waves[:,None]/.008,-.35,.35))
    seed=k.nucleation
    phase=(p.vapor_total*seed[:,2]+seed[:,3])%1
    r=boil*(.0012+.0042*seed[:,4])*np.sqrt(phase)
    centers=np.c_[PAN[:2]+seed[:,:2]*rim,PAN_FLOOR+depth-.14*r]
    bubbles=centers[:,None,:]+r[:,None,None]*k.dome[None,:,:]
    foam=np.broadcast_to(col+(k.dome[:,2]**5)[:,None]*[.25,.19,.08],bubbles.shape)
    return np.vstack([points,bubbles.reshape(-1,3)]),np.vstack([colors,foam.reshape(-1,3)])

def make_liquid(k):
    from shapes import lathe
    rng=np.random.default_rng(401)
    angle=np.arange(128)*np.pi/64
    k.water_xy=(np.linspace(.00001,1.,48)[:,None,None]*np.stack([np.cos(angle),np.sin(angle)],-1)).reshape(-1,2)
    index=np.arange(len(k.water_xy)).reshape(48,-1)
    a=index[:-1];b=np.roll(a,-1,axis=1)
    triangles=np.stack([a,a+128,b,b,a+128,b+128],axis=-1).reshape(-1,3)
    n=155
    s=rng.random((n,5))
    phi=2*np.pi*s[:,1]
    s[:,:2]=.94*np.sqrt(s[:,0:1])*np.c_[np.cos(phi),np.sin(phi)]
    s[:,2]=.35+1.4*s[:,2];k.nucleation=s
    k.dome,faces,_=lathe([(1.,-.35),(.98,.18),(.72,.64),(.36,.85),(.01,.91)],[[1]*3]*5,10)
    faces=faces[None,:,:]+len(k.water_xy)+np.arange(n)[:,None,None]*len(k.dome)
    faces=np.vstack([triangles,faces.reshape(-1,3)])
    return np.zeros((len(k.water_xy)+n*len(k.dome),3)),faces,np.ones((len(k.water_xy)+n*len(k.dome),3))

def freeze_liquid(k):
    """Only time-invariant geometry is shared with the live kitchen."""
    from types import SimpleNamespace as NS
    p=k.pan;i=k.ti['Sticks']
    return NS(t=k.t,ti={'Sticks':0},water_xy=k.water_xy,nucleation=k.nucleation,dome=k.dome,
              tools=NS(xyz=k.tools.xyz[i:i+1].copy(),vel=k.tools.vel[i:i+1].copy()),
              pan=NS(level=p.level,impact_h=p.impact_h,impact_xy=p.impact_xy.copy(),
                     boiling=p.boiling,vapor_total=p.vapor_total,lots={'ketchup':p.lots['ketchup']}))


def liquid_skin(k):
    p=k.pan
    # Preserve the normalized landing ripple and its array reduction.
    if abs(p.impact_h)>1.e-8:return splash_skin(k)
    depth=max(.00001,p.level-PAN_FLOOR)
    rim=np.interp(depth,[0,.003,.011,.029,.045],[.112,.119,.125,.132,.137])
    i=k.ti['Sticks']
    swirl=k.tools.xyz[i]
    speed=np.linalg.norm(k.tools.vel[i])
    wake=min(.004,speed*.008)*np.clip((p.level+.01-swirl[2])/.013,0,1)
    t=min(1,p.lots['ketchup']/8)
    color=np.array([.68,.44,.09])*(1-t)+np.array([.425,.083,.012])*t
    params=np.array([*PAN[:2],PAN_FLOOR,depth,rim,*swirl[:2],wake,*p.impact_xy,p.impact_h,
                     min(1.,p.boiling/.11),k.t,p.vapor_total],float)
    xy,seed,dome=k.water_xy,k.nucleation,k.dome
    if any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in (xy,seed,dome)):
        return splash_skin(k)
    assert params.size==14 and xy.shape[1]==2 and seed.shape[1]==5 and dome.shape[1]==3
    points,colors=np.empty((2,len(xy)+len(seed)*len(dome),3),np.float32)
    batch.liquid_vertices(len(xy),xy.ctypes.data,len(seed),seed.ctypes.data,
                          len(dome),*batch.ptr(dome,params,color,points,colors))
    return points,colors

# The control thread owns fixed-size buffers throughout the post-cradle
# solve. Rebind a changed array before entering the native interval.
_thermal=batch.kernel('thermal_interval',batch.c_int,batch.c_int,batch.c_double,batch.c_double,*([batch.P]*9))
_films=('olive_oil','ketchup','consomme','salt','pepper')
def interval(k,steps,dt):
    r,p=k.rods,k.pan
    if r.in_cradle or not hasattr(k,'thermal_inputs'):
        for j in range(steps):
            exchange(k,dt,j==0)
            k.lidtemp+=dt*((p.bath-k.lidtemp)*.085 if k.lid else (21-k.lidtemp)*.008)
            if j+1<steps and not r.in_cradle:r.exchange(p,dt)
        return
    n=len(k.temp)
    arrays=(k.heat_geo,k.thermal_inputs,k.temp,k.core,k.dried,k.refill,k.crust_C,k.heat_out,k.kinetics,
            k.brown,k.setmeat,k.soft,k.veg_soft,k.glaze,k.water_deficit,k.collapse,
            r.u,r.skin,r.core,r.wet_time,r.heat_work,r.sauce,*(r.film[v] for v in _films))
    if not hasattr(k,'thermal_binding') or any(x is not y for x,y in zip(arrays,k.thermal_binding)):
        sizes=[2*n,6*n]+[n]*5+[5*n,6*n]+[n]*7+[4680]*4+[6*4680]+[4680]*6
        assert len(arrays)==len(sizes)==27
        assert all(x.size==size and x.dtype==np.float64 and x.flags.c_contiguous for x,size in zip(arrays,sizes))
        k.thermal_binding=arrays
        k.addresses=np.array(list(batch.ptr(*arrays)),dtype=np.uintp)
    h=np.array([p.metal,p.bath,p.boiling,p.vapor_total,p.last_vapor,p.heat_clock,p.displaced_ml,p.pasta_ml,
                p.rod_bath_J,p.rod_wall_J,p.rod_heat_J,k.lidtemp,k.power,k.lid,k.sizzle,k.vapor,np.pi*.106**2],float)
    ledger=np.array([p.lots['water'],p.evaporated,p.absorbed,p.mushroom_g,
                     *(p.lots[v] for v in _films),*(p.bound[v] for v in _films),0.],float)
    args=k.food.xyz,k.inpan,k.heat_pan,h,ledger,k.addresses,r.heat_count,r.wet,r.x
    assert k.food.xyz.shape==(n,3) and k.food.xyz.dtype==np.float32 and k.inpan.shape==(n,) and k.inpan.dtype==bool
    assert r.x.dtype==np.float64 and r.x.size==4680*3 and r.wet.size==4680 and r.wet.dtype==bool
    assert all(a.flags.c_contiguous for a in args)
    _thermal(n,steps,dt,r.mass,*batch.ptr(*args))
    (p.metal,p.bath,p.boiling,p.vapor_total,p.last_vapor,p.heat_clock,p.displaced_ml,p.pasta_ml,p.rod_bath_J,
        p.rod_wall_J,p.rod_heat_J,k.lidtemp,_,_,k.sizzle,k.vapor,_)=h.tolist()
    p.covered=k.lid
    p.evaporated,p.absorbed,p.mushroom_g=ledger[1:4].tolist()
    if steps>1:p.bound.update(zip(_films,ledger[9:14].tolist()))
