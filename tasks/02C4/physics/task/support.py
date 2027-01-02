"""Fixed dish loads from the measured contents and actual ceramic profile."""
import numpy as np
from recipe import GLASS, PLATES, DISH_PROFILE, BOWL_H, BOWL_R
from flow import G

# Estimated fired stoneware density, kg/m³. Integrate signed frustum volume
# including the open well and the 96-sided horizontal sections of the glaze.
def tare():
    r,z=np.array(DISH_PROFILE).T
    area=48*np.sin(2*np.pi/96)
    return float(2300*area/3*np.sum(np.diff(z)*(r[1:]**2+r[1:]*r[:-1]+r[:-1]**2)))
TARE=tare()

from batch import clearance as skin_clearance

def scales(k):
    """Static support balance, valid after grip and fork withdrawal.
    The nodal force returned independently by the contact solver includes
    downward pressure from soft solids, and is not added to gravity twice.
    """
    f=k.food;r=k.rods
    rods=r.x.reshape(-1,3)
    film=sum(r.film.values()).ravel()
    water=r.mass*r.u.ravel()*1000
    nodal=r.mass*1000+water+film
    solids=f.mass*1000-k.dried+k.refill
    scales=[]
    for j,b in enumerate(PLATES):
        def inside(x):
            return (np.linalg.norm(x[:,:2]-b[:2],axis=1)<.103)&(x[:,2]>b[2])&(x[:,2]<b[2]+.15)
        m=inside(f.xyz)&(k.region=='edible')
        n=inside(rods)
        wet=solids[m].sum()+nodal[n].sum()
        gross=wet+1000*TARE
        cp=b[:2]+((f.xyz[m,:2]-b[:2]).T@solids[m]+(rods[n,:2]-b[:2]).T@nodal[n])/gross
        margin=.058-np.linalg.norm(cp-b[:2])
        if j==0:margin=min(margin,cp[0]-GLASS[0],cp[1]-GLASS[2])
        scales.append(dict(path=f'/World/Dish{j}',base_m=b.tolist(),well_m=b[2]+BOWL_H[0],
            support='glass' if j==0 else 'counter',tare_g=TARE*1000,solid_g=solids[m].sum(),
            dry_pasta_g=n.sum()*r.mass*1000,water_in_pasta_g=water[n].sum(),film_g=film[n].sum(),
            serving_g=wet,gross_g=gross,down_N=.001*G*gross,center_of_pressure_xy_m=cp.tolist(),
            support_margin_mm=margin*1000,rod_contact_N=r.ceramic_N[j].tolist()))
    return scales

def totals(k,dishes):
    from recipe import MASS
    served=sum(d['serving_g'] for d in dishes)
    waste=(k.food.mass*1000-k.dried+k.refill)[k.region!='edible'].sum()
    balance=dict(issued=sum(MASS.values()),served=served,root_and_germ=waste,
        pan_free=k.pan.free,evaporated=k.pan.evaporated+k.dried.sum(),
        in_air=sum(a[1] for a in k.air),in_cups=sum(k.stock.values()),lost=sum(k.loss.values()))
    balance['unaccounted']=2*balance['issued']-sum(balance.values())
    return balance
