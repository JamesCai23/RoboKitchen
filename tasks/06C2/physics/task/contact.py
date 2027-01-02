"""SI contact samples shared by the bristles, pastry, ring die and renderer."""
import numpy as np

N=96
ANGLE=np.arange(N)*(2*np.pi/N)
RADIUS=.032
RIM=np.stack((np.cos(ANGLE),np.sin(ANGLE)),axis=1)*RADIUS
AREA=2*np.pi*RADIUS*.004/N
STEP=.0014
LID=np.stack(np.meshgrid(np.arange(-25,26)*STEP,np.arange(-25,26)*STEP),-1)
INSIDE=np.linalg.norm(LID,axis=2)<=.035
DENSITY=1.03e6   # g/m3
TIP=np.array([.0064,.0103])
def sector(x,y):
    return (np.rint(np.arctan2(y,x)*(N/(2*np.pi))).astype(int)%N)
def at(field,x,y):
    a=np.arctan2(y,x)*(N/(2*np.pi))
    j=np.floor(a).astype(int)
    return field[j%N]*(1-(a-j))+field[(j+1)%N]*(a-j)

def grain(x,y,i):
    return (.32*np.sin(7*x+3*y+i)+.25*np.sin(3*x-8*y+7*i)+.18*np.sin(19*x+14*y-i)
           +.12*np.sin(53*x-45*y+7*i)+.13*np.cos(33*y+i+x*46))
def undulation(x,y,i):
    return (.000055*np.sin(273*x+170*y+i)+.00003*np.cos(344*y-211*x+2*i))
def crimp(x,y):
    return np.exp(-((np.hypot(x,y)-RADIUS)/.00275)**2)
def lip_height(p,x,y):
    return .022+undulation(x,y,p.i)-.32*at(p.compact,x,y)*crimp(x,y)
def crown(p,x,y,lift=0.,cooked=0.,z=1.):
    # Height above lid seat. Same material coordinates are queried for contact,
    # sugar placement and cut faces. Local compaction persists after unloading.
    r=np.minimum(1,np.hypot(x,y)/.035)
    g=grain(x/.035,y/.035,p.i+2)
    ridge=crimp(x,y)
    thickness=p.top+lift*.37
    raised=np.maximum(0,1-(r/.89)**2)*(lift+.00065*p.seal)
    out=raised+z*(thickness+(.00012+.00091*cooked)*g)
    if cooked:out+=z*cooked*(.00048*grain(x*86,y*93,p.i+6)+.00028*grain(x*178,y*140,p.i))
    if p.cap in ('seated','joined'):
        out+=undulation(x,y,p.i)*np.minimum(1,r*1.4)
        out-=at(p.compact,x,y)*ridge*(.32+.68*z)
    return out
def reset(p):
    p.rim=np.zeros(N)
    p.film=np.zeros(INSIDE.shape)
    p.compact=np.zeros(N)
    p.bonds=np.zeros(N)
    p.peak=np.zeros(N)
    p.impulse=np.zeros(N)
    p.film_contact=0.
    p.pressure=0.
def stats(p,fields=False):
    r=dict(edge_bins_wet=int(np.count_nonzero(p.rim>1.e-6)),edge_bins=N,
           glaze_area_mm2=float((p.film>1.e-6).sum()*STEP**2*1e6),
           lid_area_mm2=float(INSIDE.sum()*STEP**2*1e6),
           pressure_Pa=p.pressure,pressure_min_peak_Pa=p.peak.min(),pressure_peak_Pa=p.peak.max(),
           closure_um=1e6*p.compact.mean(),sectors_bonded=int((p.bonds>=.99).sum()),bond_work_J=p.bondwork)
    if fields:r.update(rim_g=p.rim,film_g=p.film,bonds=p.bonds,peak_Pa=p.peak,load_Ns=p.impulse)
    return r

def transfer(p,cap,xy,tip_z,normal,slip,dt,reservoir):
    if normal<=0 or reservoir<=0:return 0.
    points=LID if cap else RIM
    cell=STEP**2 if cap else AREA
    delta=(points-xy)/TIP
    d2=delta[...,0]**2+delta[...,1]**2
    touching=(d2<1)&(INSIDE if cap else True)
    if not touching.any():return 0.
    x,y=points[touching].T
    height=.022+crown(p,x,y) if cap else lip_height(p,x,y)
    load=np.clip((height-tip_z)/.00062,0.,1.)*np.sqrt(1-d2[touching])
    target=p.film if cap else p.rim
    area=cell*load.sum()
    if area<=0:return 0.
    # Swept contact and capillary transfer. Saturation limits each wetted cell.
    speed=(slip+.0035)*dt
    dose=(.000355 if cap else .00024)*DENSITY*cell
    weight=np.maximum(0.,1-target[touching]/dose)*load
    dm=weight*dose*(1-np.exp(-speed*min(1.,normal/.56)/(.0033 if cap else .0046)))
    dm*=min(1.,reservoir/max(dm.sum(),1.e-15))
    target[touching]+=dm
    p.film_contact=area
    return float(dm.sum())

def pad_overlap(xy):
    d=np.linalg.norm(RIM-xy,axis=1)
    return np.clip(1-abs(d-RADIUS)/.004,0,1)
def pad_height(p):
    return .022+crown(p,*RIM.T)
def press(p,xy,z,normal,dt):
    """Yield and weld only at loaded, moistened contacts on the 4 mm land."""
    p.pressure=0.
    if normal<=0 or p.cap!='seated':return
    weights=pad_overlap(xy)
    indent=np.clip((pad_height(p)-z+.00038)/.00038,0.,1.)
    weights*=indent
    if weights.sum()<1.e-9:return
    force=normal*weights/weights.sum()
    stress=force/AREA
    p.pressure=float(stress.max())
    p.peak=np.maximum(p.peak,stress)
    p.impulse+=dt*force
    # Estimated viscoplastic response. 2.8 kPa yield, 0.59 mm limiting set.
    increment=(.00059-p.compact)*(-np.expm1(-dt*np.maximum(0,stress-2800)/920))
    p.compact+=increment
    work=force*increment
    p.bondwork+=work.sum()
    wet=np.clip(p.rim/(DENSITY*AREA*.000072),0,1)
    p.bonds=np.minimum(1.,p.bonds+wet*work/(AREA*2.55))
    p.seal=float(p.bonds.min())
