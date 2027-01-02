"""Current native pose observations in metres, relative to the cookstation."""
import numpy as np
from plan import PLATES,dish_z

def bread_gaps(m):
    parts=[]
    for i,local in enumerate(m.scene.soles):
        p,r,_=m.body['Bread'+str(i)]
        points=local@r.T+p
        d=np.linalg.norm(points[:,:2]-PLATES[i//2],axis=1)
        over=d<=.123
        rim=over & (d>.104)
        gap=points[:,2]-dish_z(d)
        parts.append(dict(max_radius_m=d.max(),min_plate_gap_m=gap[over].min() if over.any() else None,
                          rim_vertices=rim.sum(),min_rim_gap_m=gap[rim].min() if rim.any() else None))
    return parts

def leaves(f,scene,capture):
    ii=np.flatnonzero(f.leaf)
    rows=[]
    for j in (1,2):
        ids=ii[f.support[ii]==j]
        y=f.p[f.yolk & (f.support==j)]
        x=f.p[ids]
        spacing=np.linalg.norm(x[:,None,:2]-x[None,:,:2],axis=2)
        np.fill_diagonal(spacing,np.inf)
        radial=np.linalg.norm(x[:,None,:2]-y[None,:,:2],axis=2)
        rows.append(dict(ids=ids,xyzm=x,mass_g=f.mass[ids]*1000,impulse_Ns=f.leaf_impulse[ids],
                         blade_hub_xyz_m=scene.leaf_hubs[f.support[ii]==j] if capture else None,
                         nearest_yolk_xy_m=radial.min(1) if len(y) else None,
                         nearest_leaf_xy_m=spacing.min(1) if len(ids)>1 else None))
    return rows


def well_levels(f):
    """Depth of the actual reconstructed sauce at all four spoon targets."""
    from plan import WELLS
    from food import smooth_mass,DX,N
    from scipy.ndimage import map_coordinates
    bed=f.base & (f.support==0)
    a=smooth_mass(f.p[bed],f.mass[bed],2.8)
    distance=np.linalg.norm(f.p[bed,None,:2]-WELLS,axis=2)
    return dict(depth_m=map_coordinates(a,WELLS.T/DX+N//2,order=3,mode='nearest'),
                within_20mm_g=1000*(f.mass[bed,None]*(distance<.020)).sum(axis=0))


class WellTrace:
    """Observe the same sauce parcels before pressing and after the lift."""
    def __init__(self,f,k,i):
        self.i=i
        self.start=k
        self.xy=f.p[:,:2].copy()
        self.mass_g=f.mass*1000
        self.pre=well_levels(f)
        self.contact=np.zeros(len(f.p),bool)
        self.impulse=0.
        self.rows=[]

    def update(self,f,k):
        for e in f.events:
            if 'press_ids' not in e:continue
            self.contact[e['press_ids']]=True
            self.impulse+=e['squeeze_Ns']
            self.rows.append(dict(tick=k,**e))

    def finish(self,f,k):
        from plan import WELLS
        ids=np.flatnonzero(self.contact)
        xy=self.xy[ids]
        end=f.p[ids,:2]
        d=np.linalg.norm(end-xy,axis=1)
        dr=np.linalg.norm(end-WELLS[self.i],axis=1)-np.linalg.norm(xy-WELLS[self.i],axis=1)
        grams=self.mass_g[ids]
        return dict(well=self.i,centre_xy_m=WELLS[self.i],start_tick=self.start,last_tick=k,
                    before=self.pre,after=well_levels(f),ids=ids,initial_xy_m=xy,final_xy_m=end,
                    moved_over_2mm_g=grams[d>.002].sum(),outward_over_2mm_g=grams[dr>.002].sum(),
                    contact_g=grams.sum(),squeeze_Ns=self.impulse,presses=self.rows)
