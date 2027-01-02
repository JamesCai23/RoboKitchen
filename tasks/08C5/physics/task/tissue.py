"""Lagrangian tissue coordinates, interlayer conduction and mass release, SI units."""
import numpy as np

AMBIENT = 21.
NX, NY = 9, 13
# Fit the parent to the measured 350 g lot at 1040 kg/m3. Preserve
# thickness, feature placement and the continuous seam on both portions.
XY_SCALE = (.350 / (.2724424316533563 + .26676995042720936))**.5
CENTER = .045*XY_SCALE
DX = .1*XY_SCALE


def midline(u):
    return .009*np.sin(2.8*u+.3) + .004*np.cos(6*u)

def outline(u,mid,v):
    breadth = .073 * np.sqrt(np.maximum(.006, 1 - u*u))
    return mid + v*breadth*(1+.065*np.sin(5*u+2*v)+.04*np.cos(11*u-3*v))

def anatomy(x, v):
    # One field on the *parent*, including both sides of its eventual cut.
    u = x / DX
    x = x / XY_SCALE
    y = outline(u,midline(u),v)
    edge = np.maximum(0, (1-u*u)*(1-v*v))
    lobes = .004*np.cos(48*x-22*y)+.0025*np.sin(63*y+9*x)
    bottom = -.012 + .002*(1-edge) + .00085*np.sin(71*x+38*y)
    top = bottom + .0028 + edge**.47*(.029+lobes)
    return y*XY_SCALE, bottom, top


def envelope(side):
    # Identical samples for the PhysX hull and the isolated gravity check.
    u,v=np.meshgrid(np.linspace(0,1,57)[::7],np.linspace(-1,1,85)[::7],indexing='ij')
    x=u.ravel()*DX*side
    y,b,h=anatomy(x,v.ravel())
    xy=np.c_[x-side*CENTER,y]
    return np.r_[np.c_[xy,b],np.c_[xy,h]]


def cell_index(x, y, side):
    absolute = x + side*CENTER
    # Fork, droplets and visible rays need only the outline on their side
    # of the midline. Keep the original scaled endpoint subtraction.
    u = absolute / DX
    mid = midline(u)
    y0 = mid*XY_SCALE
    sign = np.where(y<y0,-1.,1.)
    edge = outline(u,mid,sign)*XY_SCALE
    v = (y-y0)/np.maximum(.002,sign*(edge-y0))
    i = np.clip((np.abs(absolute)/DX*NX).astype(int),0,NX-1)
    j = np.clip(((v+1)*NY/2).astype(int),0,NY-1)
    return i,j


class Tissue:
    def __init__(self, side):
        self.side = side
        x,v = np.meshgrid((np.arange(NX)+.5)/NX*DX*side,
                          (np.arange(NY)+.5)/NY*2-1,indexing='ij')
        y,b,t = anatomy(x,v)
        self.xy = np.stack([x-side*CENTER,y],axis=-1)
        self.bot,self.top = b,t
        area = np.abs(anatomy(x,1.)[0]-anatomy(x,-1.)[0])*DX/(NX*NY)
        self.area = area
        self.mass = area*(t-b)*1040
        self.mass *= (.175/self.mass.sum())
        # Cell-centred finite volumes, from attached skin to exposed muscle.
        self.fractions=np.array([.095,.225,.36,.21,.11])
        self.capacity=self.mass[...,None]*self.fractions*3440.
        self.T=np.full((NX,NY,5),6.)
        self.peak=self.T.copy()
        self.section_W=0.
        # Exposed perimeter of the separated half. The central cut exposes a
        # full-thickness wall, the other three edges taper to a thin lip.
        self.edge_length=np.zeros_like(b)
        self.edge_length[0]=area[0]/(DX/NX)
        self.edge_length[-1]=area[-1]/(DX/NX)
        self.edge_length[:,[0,-1]]+=DX/NX
        self.centres=np.cumsum(self.fractions)-.5*self.fractions
        self.water=self.mass*.052
        # Mobile muscle moisture is distinct from skin water and exuded juice.
        self.mobile=self.mass[...,None]*self.fractions[1:]*.53
        self.fat = self.mass*.073
        self.juice_pool=self.mass*.10
        self.set_fraction=np.zeros_like(self.mass)
        self.skin_set=np.zeros_like(self.mass)
        self.thick=np.unravel_index(np.argmax(t-b),t.shape)
        self.sag=np.zeros_like(b)
        self.load=0.
        self.drape=np.zeros_like(b)
        self.on_plate=None
        self.plate_stats={}
        self.sauce_thickness=np.zeros_like(b)
        self.herb=np.zeros_like(b)
        self.gap=np.zeros_like(b)
        self.pan_J=0.
        self.flux_W=0.
        self.support=0.
        self.pressure=np.zeros_like(b)
        self.distance=np.zeros_like(b)
        self.brown = np.zeros_like(self.mass)
        self.coat = {k:np.zeros_like(self.mass) for k in ('salt','pepper','flour','sauce')}
        self.damage = np.zeros_like(self.mass)
        self.puncture = np.zeros_like(self.mass)
        self.vapour = self.rendered = self.drip = 0.
        self.contact = np.zeros_like(self.mass)
        self.turn_contact = np.zeros_like(self.mass)
        # Finite-volume lateral flux in every layer, including the curled edge.
        self.links=[]
        for ix,iy in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
            spacing=np.maximum(.003,np.linalg.norm(self.xy[ix]-self.xy[iy],axis=2))
            face=np.minimum(self.mass[ix],self.mass[iy])/1040/spacing**2
            self.links.append((ix,iy,face[...,None]*self.fractions*np.array([.32,.45,.49,.49,.49])))
        self.v=v
        self.u=x/DX
        self.shape_fields=None
        self.shape()
        self.film_depth=0.
        self.seat_grid=np.empty((9,NX,NY))
        self.idle=np.zeros_like(b)
        self.free_air=np.ones_like(b)
        self.heat_book=np.empty((11,NX*NY),float)

    def shape(self):
        # The same contracted, scored envelope drives the layer resistances,
        # the wet contact footprint, the registration and the visible mesh.
        # Geometry of the cold control often stays fixed for thousands of
        # steps. Check every changing input by value, even for in-place loss.
        # Contact, wall fluxes and the heat solve still run every step.
        fields=tuple(a.tobytes() for a in (self.set_fraction,self.skin_set,self.brown,
                    self.water,self.mobile,self.fat,self.juice_pool,self.damage))
        if fields==self.shape_fields:return
        self.shape_fields=fields
        contraction=np.average(self.set_fraction,weights=self.mass)
        self.width=1-.042*contraction
        self.length=1-.052*contraction
        self.plan=self.xy*[self.width,self.length]
        self.surface_area=self.area*self.width*self.length
        self.curl=(.0016*self.skin_set+.0019*self.brown)*(np.abs(self.v)**3+.4*self.u**4)
        self.skin=self.bot+self.curl
        # Exudate, water vapour and rendered lipid leave the local column.
        # Use the remaining thermal mass and volume. Allow ~15% of the lost
        # volume to persist as voids. Plan contraction already accounts for
        # some shrinkage. Do not apply a second fixed shortening.
        remaining=(self.mass*(1.-.052-.53*.905-.073-.10)+self.water+
                   self.mobile.sum(axis=2)+self.fat+self.juice_pool)
        retained=remaining/self.mass
        self.capacity=remaining[...,None]*self.fractions*3440.
        self.recession=(self.top-self.bot)*np.clip(1.-(.15+.85*retained)/(self.width*self.length),0.,.40)
        self.flesh=np.maximum(self.skin+.0027,self.top-self.damage-self.recession)
        self.depth=self.flesh-self.skin
        # Thermal resistances to either side of each internal face.
        resistance=self.depth[...,None]*self.fractions/(2*np.array([.32,.45,.49,.49,.49]))
        self.axial=self.surface_area[...,None]/(resistance[...,:-1]+resistance[...,1:])

    def seat(self,dt,panpos,panrot,pos,rot,load,film_depth):
        self.shape()
        self.load=load
        self.support+=(max(0.,load)-self.support)*(1-np.exp(-dt/.065))
        self.film_depth=film_depth
        normal=panrot[:,2]
        alignment=normal@rot[:,2]
        on_skin=alignment>=0
        face=self.skin if on_skin else self.flesh
        pts=np.dstack([self.plan,face])@rot.T+pos
        local=(pts-panpos)@panrot
        from thermal import boundary
        exposure=boundary(self,local,alignment,dt)
        # Once separated, the open section also sees the pan and hot plume.
        # Integrate by exposed layer area and height. No solid-contact credit
        # on the vertical wall. Debit the pan for all hot-side exchange.
        if getattr(self,'separated',False):
            span=np.minimum(self.depth,.0028)
            span[0]=self.depth[0]
            edge=(self.edge_length*span*self.length)[...,None]*self.fractions
            height=self.gap[...,None]+abs(alignment)*self.depth[...,None]*(
                self.centres if on_skin else 1.-self.centres)
            view=exposure[...,None]*np.exp(-np.maximum(height,0.)/.041)
            self.wall_pan=edge*view*24.
            self.wall_air=edge*(1.-view)*8.
        else:
            self.wall_pan=self.wall_air=0.
        return bool(np.any(exposure>.1))

    def plate(self,dt,pos,rot,force):
        from stations import PLATE
        # The rigid hull supplies the reaction. Let the softened columns
        # settle under that measured reaction, with recovery when lifted.
        self.on_plate=None
        if force<=.02 or rot[2,2]>-.62:
            self.drape*=np.exp(-dt/.07)
            self.plate_stats={}
            return
        self.on_plate=(pos.copy(),rot.copy())
        xyz=np.dstack([self.plan,self.flesh])@rot.T+pos-PLATE
        h=np.interp(np.linalg.norm(xyz[:,:,:2],axis=2),[.102,.132,.151],[0,.008,.017])
        gap=xyz[:,:,2]-h
        flex=np.clip(.028/self.depth,.78,1.4)
        limit=min(1.,force/1.1)*.010*flex
        goal=np.clip(gap/rot[2,2],-limit,.004)
        self.drape+=(goal-self.drape)*(1-np.exp(-dt/.062))
        self.sag[:]=self.drape
        self.gap=gap-self.sag*rot[2,2]
        contact=np.clip(1-self.gap/.0009,0,1)*self.surface_area
        self.pressure=force*contact/np.maximum(1.e-10,contact.sum())/self.surface_area
        self.plate_stats=dict(N=force,min_m=self.gap.min(),area_m2=contact.sum(),
            displacement_m=np.max(abs(self.sag)))

    def heat(self,dt,pan):
        t=self.T
        # Every column, live boundary coefficient and moisture reservoir.
        # Only the reductions and NumPy exponentials remain outside the kernel.
        from thermal import advance
        advance(self,dt,pan)
        book=self.heat_book
        self.section_W=float(book[:5].sum())
        self.flux_W=float(book[5].sum())+self.section_W
        self.pan_J+=dt*self.flux_W
        ev=float(book[6].sum()+book[7:].sum())
        self.vapour+=ev
        fat=self.fat*(1-np.exp(-dt*.00038*np.maximum(t[:,:,0]-55,0)))
        juices=self.juice_pool*(1-np.exp(-dt*.000070*np.maximum(t[:,:,2]-55,0)))
        self.juice_pool-=juices
        lost=float(juices.sum());self.drip+=lost
        self.fat-=fat
        rendered=float(fat.sum());self.rendered+=rendered
        dryness=1-np.minimum(1,self.water/(.052*self.mass))
        rate=self.contact*np.maximum(t[:,:,0]-116,0)*(.00017+.0005*dryness)
        self.brown+=(1-self.brown)*(1-np.exp(-dt*rate))
        self.set_fraction=np.maximum(self.set_fraction,np.clip((t[:,:,2]-38)/35,0,1))
        self.skin_set=np.maximum(self.skin_set,np.clip((t[:,:,0]-42)/36,0,1))
        return rendered,lost,ev,self.flux_W

    def surface(self,x,y,part,z=None):
        return self.visible(x,y,part,z,self.width,self.length,self.side,self.T,self.sag,
                            self.skin,self.depth,self.fractions)

    @staticmethod
    def visible(x,y,part,z,width,length,side,T,sag,skin,depth,fractions):
        i,j=cell_index(x/width,y/length,side)
        if part=='skin':return T[i,j,0]
        if part=='muscle':return T[i,j,-1]
        fraction=(z+sag[i,j]-skin[i,j])/depth[i,j]
        layer=np.searchsorted(np.cumsum(fractions)[:-1],fraction)
        return T[i,j,layer]

    def probe(self,idx):
        return dict(cell=list(idx),local_xy_m=self.plan[idx],thickness_m=self.depth[idx],
                    profile_C=self.T[idx].copy(),gap_m=self.gap[idx],pressure_Pa=self.pressure[idx],
                    remaining_water_kg=self.water[idx]+self.mobile[idx].sum())

    def summary(self):
        core=self.T[:,:,2]
        return dict(plate_contact=self.plate_stats,core_min_C=core.min(),core_median_C=np.median(core),
                    skin_side_min_C=self.T[:,:,1].min(),section_W=self.section_W,inner_peak_min_C=self.peak[:,:,1:4].min(),
                    total_area_m2=self.surface_area.sum(),peak_recession_m=self.recession.max(),
                    core_max_C=core.max(),skin_max_C=self.T[:,:,0].max(),
                    muscle_surface_min_C=self.T[:,:,-1].min(),muscle_surface_max_C=self.T[:,:,-1].max(),
                    deep_min_C=self.T[:,:,1:4].min(),coldest_core=self.probe(np.unravel_index(core.argmin(),core.shape)),
                    thickest=self.probe(self.thick),support_N=self.load,pan_W=self.flux_W,pan_J=self.pan_J,
                    gap_m=np.percentile(self.gap,[0,50,100]),film_depth_m=self.film_depth,
                    mobile_water_kg=self.mobile.sum(),remaining_kg=self.mass.sum()-self.drip-self.vapour-self.rendered,
                    brown_area=float(np.sum(self.area*self.brown)/self.area.sum()),
                    skin_contact_m2=np.sum(self.contact*self.surface_area),
                    muscle_contact_m2=np.sum(self.turn_contact*self.surface_area),
                    rendered_kg=self.rendered,juice_kg=self.drip,vapour_kg=self.vapour,
                    score_depth_m=self.damage.max(),punctured_cells=int((self.puncture>.001).sum()),
                    deposits_kg={k:v.sum() for k,v in self.coat.items()})
