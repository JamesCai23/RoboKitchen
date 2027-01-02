"""Hydrostatic cylindrical cavity, free overfall, ballistic parcels and cohesive deposits."""
from .spec import *
from math import sqrt
from scipy.interpolate import PchipInterpolator
# Cumulative fluid volume by angle and free surface height using circular slices
radius=.0828
floor=.005
rim=.149
def prepare_table():
    a=np.arange(0,126,.25)*pi/180
    z=np.linspace(floor,rim,241)[1:]-.0003
    cs=np.cos(a);sn=np.sin(a)
    lo=np.minimum(cs*floor,cs*rim)-sn*radius
    hi=np.maximum(cs*floor,cs*rim)+sn*radius
    dz=np.linspace(0,1,181)**1.85
    table=[]
    for i in range(len(a)):
        heights=lo[i]+(hi[i]-lo[i])*dz
        if i==0:vol=pi*radius**2*(heights-lo[i])*1e6
        else:
            cut=np.clip((heights[:,None]-cs[i]*z)/(radius*sn[i]),-1,1)
            vol=((np.arcsin(cut)+pi/2+cut*np.sqrt(1-cut**2)).sum(1)*radius**2*.0006*1e6)
        table.append(np.interp(np.arange(0,121),vol,heights))
    return A(table)
TABLE=None
# Invert the revolved interior section used in scene.vessels. The horizontal
# bottom starts at 5 mm. Each interval above it is a conical frustum.
BASIN_Z = np.linspace(.005, .091, 4301)
BASIN_R = np.interp(BASIN_Z, [.005, .007, .011, .082, .091], [.092, .097, .100, .114, .115])
BASIN_ML = np.r_[0., np.cumsum(pi * np.diff(BASIN_Z) * 1e6 / 3 *
                               (BASIN_R[:-1]**2 + BASIN_R[:-1]*BASIN_R[1:] + BASIN_R[1:]**2))]
def basin_level(volume_ml):
    z = np.interp(volume_ml, BASIN_ML, BASIN_Z)
    return z, np.interp(z, BASIN_Z, BASIN_R)

def closed_volume_ml(rings):
    # Signed volume of the side quads (split along their first diagonal)
    # and the two oriented end polygons. A local origin reduces cancellation.
    a = rings - rings[0,0]
    b = np.roll(a, -1, axis=1)
    six_volume = np.sum(a[:-1]*np.cross(b[:-1], b[1:]))
    six_volume += np.sum(a[:-1]*np.cross(b[1:], a[1:]))
    for ring in (a[0,::-1], a[-1]):
        six_volume += np.sum(ring[0]*np.cross(ring[1:-1], ring[2:]))
    return six_volume * (1.e6/6)


def conserve_sheet_volume(rings, sheet, amount_ml):
    # Width and footprint follow the emitting lip. Only thickness is unknown.
    # Each ring's thickness offsets are collinear. The signed volume is at
    # most quadratic in their common multiplier, including the curved mouth.
    offset = rings - sheet
    v0 = closed_volume_ml(sheet)
    v1 = closed_volume_ml(rings) - v0
    v2 = closed_volume_ml(sheet + 2*offset) - v0
    quadratic = .5*v2 - v1
    linear = v1 - quadratic
    target = amount_ml - v0
    root = np.sqrt(max(0., linear*linear + 4*quadratic*target))
    scale = 2*target/(linear + root)
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError(f'Invalid liquid section for {amount_ml} mL')
    # A curved rim can tilt the thickness direction between adjacent
    # vertices, adding a cubic term absent from a straight sheet.
    v3=closed_volume_ml(sheet+3*offset)-v0
    cubic=(v3-3*v2+3*v1)/6
    quadratic-=3*cubic
    linear+=2*cubic
    for _ in range(3):
        error=((cubic*scale+quadratic)*scale+linear)*scale-target
        scale-=error/((3*cubic*scale+2*quadratic)*scale+linear)
    return sheet + scale*offset


class Water:
    def __init__(self):
        global TABLE
        if TABLE is None:TABLE=prepare_table()
        self.ml=120.;self.caught=self.lost=self.hit=self.out=0.
        self.emission_head = 0.
        self.optical_depth = {}
        self.waves = []
        self.surface_key=None
        self.crossings=[];self.parcels=[];self.temp=37.;self.dest=22.;self.flight=0.
    def geometry(self,L):
        rot=L.rot[0]
        self.a=np.degrees(np.arccos(np.clip(rot[2,2],-1,1)))
        h=rot[2,:2];sn=np.linalg.norm(h)
        self.down=-h/max(sn,1.e-10)
        if sn<1.e-8:self.down=A([0.,1.])
        self.crest=L.p[0]+rot@np.r_[self.down*radius,rim]
        # Liquid follows the rolled rim before detaching on its outer face.
        self.lip=L.p[0]+rot@np.r_[self.down*.0876,.1487]
        self.level = self.liquid_level()
    def liquid_level(self):
        i=min(self.a*4,len(TABLE)-1.001)
        j=int(i);k=min(119,int(self.ml))
        x=self.ml-k
        return (1-i+j)*((1-x)*TABLE[j,k]+x*TABLE[j,k+1])+(i-j)*((1-x)*TABLE[j+1,k]+x*TABLE[j+1,k+1])
    def advance(self,L):
        self.geometry(L)
        self.hit=self.out=0.
        self.emission_head = 0.
        self.crossings=[]
        if self.ml>0:
            self.temp+=(L.T[0,0]-self.temp)*H*1.7/(max(.25,self.ml)*4.18)
            head=max(0.,self.level+L.p[0,2]-self.crest[2])
            if self.a>90:head=max(head,.004*min(1,self.ml**(1/3)))
            if head>0:
                width=min(.105,2*sqrt(2*head*radius))
                flow=.43*width*sqrt(19.62)*head**1.5
                self.out=min(self.ml,flow*H*1e6)
                self.ml-=self.out
                self.emission_head = head
                self.level = self.liquid_level()
                vel=L.v[0]+np.cross(L.w[0],self.lip-L.p[0])+L.rot[0,:,2]*sqrt(12*head)
                self.parcels.append([self.lip.copy(),vel,self.out,self.temp,L.n])
        if self.caught>0:
            self.dest+=(L.fixed['receiver']-self.dest)*H*1.3/(4.18*max(self.caught,.5))
        self.waves=[wave for wave in self.waves if L.n-wave[0]<48]
        new=[];self.flight=0
        for p,v,m,t,birth in self.parcels:
            previous = p.copy()
            v[2]-=9.81*H;p+=v*H
            level, wetted_radius = basin_level(self.caught)
            height = BOWL[2] + level
            if p[2]<=height+.004 and v[2]<0:
                height=self.receiver_z(p[:2],L.n,level,wetted_radius)
            if p[2] <= height and v[2] < 0:
                fraction = np.clip((height-previous[2])/(p[2]-previous[2]), 0., 1.)
                hit_xy = previous[:2] + fraction * (p[:2]-previous[:2])
                if np.linalg.norm(hit_xy-BOWL[:2]) <= wetted_radius:
                    height=self.receiver_z(hit_xy,L.n,level,wetted_radius)
                    self.crossings.append((birth, np.r_[hit_xy, height], v.copy(), m, t, float(fraction)))
                    self.waves.append((L.n,hit_xy-BOWL[:2],m*.001*abs(v[2])))
                    self.dest=(self.dest*self.caught+t*m)/(self.caught+m)
                    self.caught+=m;self.hit+=m*abs(v[2])
                else:self.lost+=m
            else:
                new.append([p,v,m,t,birth]);self.flight+=m
        self.parcels=new
    def pot_boundary(self, L):
        # A horizontal slice of the tilted cavity is bounded by the two end
        # planes and the cylindrical wall. Sample both sides of each chord.
        r = L.rot[0]
        sn = np.linalg.norm(r[2, :2])
        c = r[2, 2]
        low = min(c*floor, c*rim) - sn*radius
        high = max(c*floor, c*rim) + sn*radius
        top = min(self.level, high)
        depth = top - low
        if depth <= 1.e-10:
            return None
        zfrac = .5 - .5*np.cos(np.linspace(0., pi, 21))
        # A submicrometre bevel gives a finite bottom cap at a tangent.
        zfrac[0] = min(1.e-6, 1.e-7/depth)
        h = (low + depth*zfrac)[:, None]
        lo = np.full_like(h, -np.inf)
        hi = np.full_like(h, np.inf)
        if abs(c) > 1.e-9:
            k1, k2 = (-radius+sn*h)/c, (radius+sn*h)/c
            lo, hi = np.minimum(k1, k2), np.maximum(k1, k2)
        if sn > 1.e-9:
            lo = np.maximum(lo, (floor-c*h)/sn)
            hi = np.minimum(hi, (rim-c*h)/sn)
        chord = .5 + .5*np.cos(np.linspace(0., pi, 40))
        frac = np.r_[chord, chord[::-1]]
        k = lo + (hi-lo)*frac
        x = -sn*h + c*k
        y = np.sqrt(np.maximum(0., radius**2-x*x))
        y[:,len(chord):] *= -1.
        side = np.array([-self.down[1], self.down[0]])
        xy = x[:,:,None]*self.down + y[:,:,None]*side
        xyz = np.concatenate([xy, (c*h+sn*k)[:,:,None]], axis=2)
        wall = xyz@r.T + L.p[0]
        outer = wall[-1]
        center = outer.mean(axis=0)
        rho = np.array([1., .96, .87, .71, .48, .25, .04])
        surface = center + rho[:,None,None]*(outer-center)
        # Axisymmetric profile has zero area-weighted mean. On the star-shaped
        # section the same radial weights apply to every boundary triangle.
        surface[:,:,2] += min(.00018, depth*.09)*(rho**16-1/9)[:,None]
        return np.concatenate([wall[:-1], surface])

    def receiver_surface(self,step,height,r):
        key=(step,height,len(self.waves))
        if self.surface_key!=key:
            t=np.arange(96)*2*pi/96
            xy=np.c_[np.cos(t),np.sin(t)]
            self.surface_data=self.wave_profile(step,height,r,xy)
            self.surface_key=key
        return self.surface_data

    def wave_profile(self,step,height,r,xy):
        f=np.linspace(1.,.025,27)
        amplitude = min(1., (height - .005) / .0004)
        plane=f[:,None,None]*r*xy
        depth=height-.005
        # Local momentum transfer launches damped shallow capillary-gravity
        # waves at the actual receiver crossing, including after flow stops.
        speed=np.sqrt((9.81+.055/1000*380**2)*depth)
        wave=np.zeros(plane.shape[:2])
        spread=.006
        for born,center,impulse in self.waves:
            age=(step-born)*H
            front=speed*age
            dist=np.hypot(plane[:,:,0]-center[0],plane[:,:,1]-center[1])
            phase=(dist-front)/spread
            amplitude_m=.012*impulse/(1000*pi*.012**2*max(.035,speed))
            decay=np.exp(-age/.22)*sqrt(spread/(spread+front))
            wave+=amplitude_m*decay*(2*phase**2-1)*np.exp(-phase**2)
        wave*=1-f[:,None]**8
        limit=.40*depth
        wave=limit*np.tanh(wave/max(1.e-9,limit))
        weights=-np.gradient(f*f)
        weights[[0,-1]]*=.5
        wave-=np.average(wave.mean(1),weights=weights)
        z=height+amplitude*.00035*(f[:,None]**18-.1)+wave
        return f,plane,z

    def receiver_z(self,xy,step,height,r):
        if height<=.005000001:
            return np.full(np.asarray(xy).shape[:-1],BOWL[2]+height)
        f,_,z=self.receiver_surface(step,height,r)
        delta=xy-BOWL[:2]
        azimuth=np.mod(np.arctan2(delta[...,1],delta[...,0]),2*pi)*z.shape[1]/(2*pi)
        j=np.floor(azimuth).astype(int)%z.shape[1]
        a=azimuth-np.floor(azimuth)
        radial=np.clip((1-np.linalg.norm(delta,axis=-1)/r)/(1-f[-1])*(len(f)-1),0,len(f)-1)
        i=np.minimum(radial.astype(int),len(f)-2)
        t=radial-i
        k=(j+1)%z.shape[1]
        return BOWL[2]+(1-t)*((1-a)*z[i,j]+a*z[i,k])+t*((1-a)*z[i+1,j]+a*z[i+1,k])

    def pools(self,L):
        t=np.arange(96)*2*pi/96
        xy=np.c_[np.cos(t),np.sin(t)]
        if self.ml>1.e-6:
            pool = self.pot_boundary(L)
            if pool is not None:
                top=pool.copy()
                top[:,:,2]=self.level+L.p[0,2]
                local=(top-L.p[0])@L.rot[0]
                vertical=L.rot[0,2]
                radial=local[:,:,:2]@vertical[:2]
                tilt2=vertical[:2]@vertical[:2]
                wall=(radial+np.sqrt(np.maximum(0.,radial**2+
                    tilt2*(radius**2-(local[:,:,:2]**2).sum(2)))))/max(tilt2,1.e-14)
                if tilt2<1.e-12:wall.fill(np.inf)
                base=(floor if vertical[2]>=0 else rim)
                end=(local[:,:,2]-base)/vertical[2] if abs(vertical[2])>1.e-8 else np.inf
                self.optical_depth['pool']=np.maximum(0.,np.minimum(wall,end))
                yield 'pool', pool, True
        if self.caught>.001:
            height, r = basin_level(self.caught)
            # Include the submerged floor and the actual bowl section so a
            # transmitted ray encounters the exit surface at the correct depth.
            side_z = np.array([z for z in (.005, .007, .011, .082) if z < height])
            side_r = np.interp(side_z, BASIN_Z, BASIN_R)
            side = np.concatenate([xy*side_r[:,None,None],
                np.broadcast_to(side_z[:,None,None],(len(side_z),len(t),1))],axis=2)
            _,plane,z=self.receiver_surface(L.n,height,r)
            surface=np.concatenate((plane,z[:,:,None]),axis=2)
            basin = np.concatenate([side,surface])
            local_floor = np.interp(np.linalg.norm(basin[:,:,:2],axis=2), BASIN_R, BASIN_Z)
            self.optical_depth['recovered'] = np.maximum(0., height-local_floor)
            yield 'recovered', BOWL+basin, True
        if len(self.parcels)==1:
            center, _, amount, _, _ = self.parcels[0]
            # A detached parcel below the spatial resolution of a continuous
            # jet has its own finite, volume-conserving droplet boundary.
            latitude = np.linspace(-pi/2+.001, pi/2-.001, 72)
            rings = np.empty((len(latitude),16,3))
            rings[:,:,:2] = np.cos(latitude)[:,None,None]*xy[None,::6,:]
            rings[:,:,2] = np.sin(latitude)[:,None]
            radius_m = np.cbrt(amount/closed_volume_ml(rings))
            self.jet_arc = np.zeros(len(rings))
            self.jet_boundaries = np.empty(0)
            self.jet_landed = False
            self.optical_depth['jet'] = 2*radius_m*np.linalg.norm(rings[:,:,:2],axis=2)
            yield 'jet', center + radius_m*rings, True
        if len(self.parcels)>=2:
            p=A([row[0] for row in self.parcels])
            vol=[row[2] for row in self.parcels]
            if self.crossings and self.crossings[-1][0]+1 == self.parcels[0][4]:
                # Terminate the continuous sheet exactly where its immediate
                # predecessor crossed the solved free surface in this substep.
                _, impact, _, impact_ml, _, _ = self.crossings[-1]
                p=np.vstack([impact,p])
                vol.insert(0,impact_ml)
            landed = len(p) > len(self.parcels)
            if self.out > 0:
                p=np.vstack([p,self.lip])
                vol.append(self.out)
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            distance=np.linspace(0.,arc[-1],64)
            curve=PchipInterpolator(arc,p,axis=0)
            centers=curve(distance)
            tangent=curve.derivative()(distance)
            tangent/=np.maximum(1.e-12,np.linalg.norm(tangent,axis=1,keepdims=True))
            # Transport the lip-width direction along the falling centreline.
            across=L.rot[0]@np.r_[-self.down[1],self.down[0],0.]
            width_axis=across-(tangent@across)[:,None]*tangent
            width_axis/=np.linalg.norm(width_axis,axis=1,keepdims=True)
            normal=np.cross(width_axis,tangent)
            area=A(vol)*1.e-6/np.maximum(np.gradient(arc),.0002)
            if self.out>0:area[-1]=area[-2]
            radius_at=np.sqrt(area/pi)
            # Recover each parcel's own overflow head from the weir law.
            flux=A(vol)*1.e-6/H
            heads=np.maximum(np.sqrt(flux/(.86*sqrt(2*radius*19.62))),
                             (flux/(.43*.105*sqrt(19.62)))**(2/3))
            lip_width=np.minimum(.0525,np.sqrt(2*radius*heads))
            born=[x[4] for x in self.parcels]
            if landed:born.insert(0,self.crossings[-1][0])
            age=(L.n-np.asarray(born)+1)*H
            if self.out>0:age=np.r_[age,0.]
            axial_speed=np.maximum(.001,np.gradient(arc)/H)
            spread_width=lip_width*np.sqrt(np.minimum(1.,np.sqrt(12*heads)/axial_speed))
            if self.out>0:spread_width[-1]=lip_width[-1]
            film=2*area/(pi*np.maximum(spread_width,radius_at))
            # Taylor-Culick edge retraction is fastest on the thinnest young
            # sheet. Its oldest low-flux parcels round into a leading drop.
            edge_speed=np.sqrt(2*.055/(1000*np.maximum(film,1.e-6)))
            widths=np.maximum(radius_at,spread_width-edge_speed*age)
            if not landed:
                bead=min(np.cbrt(3*vol[0]*1.e-6/(4*pi)),1.8*radius_at[0])
                widths[0]=bead
                area[0]=pi*bead**2
            width=PchipInterpolator(arc,widths)(distance)
            thick=PchipInterpolator(arc,area)(distance)/(pi*width)
            phi=np.arange(32)*2*pi/32
            u=np.sin(phi)[None,:,None]
            v=np.cos(phi)[None,:,None]
            side=width[:,None,None]*u
            radial=L.rot[0]@np.r_[self.down,0.]
            # Each transverse filament leaves a different point on the circular lip.
            sag=np.sqrt(np.maximum(0.,.0876**2-side**2))-.0876
            middle=centers[:,None,:]+side*width_axis[:,None,:]+sag*radial*np.exp(-np.linalg.norm(centers-self.lip,axis=1)/.032)[:,None,None]
            half=thick[:,None,None]*v*normal[:,None,:]
            rings=middle+half
            def end_cap(index,sign):
                direction=sign*tangent[index]
                angles=np.linspace(.02,pi/2,7)[:-1]
                length=thick[index]
                if sign<0:
                    level,_=basin_level(self.caught)
                    length=min(length,max(.00001,(centers[index,2]-BOWL[2]-level)/max(.001,-direction[2])))
                tip=centers[index]+length*np.cos(angles)[:,None]*direction
                scale=np.sin(angles)[:,None,None]
                band=tip[:,None,:]+scale*(middle[index]-centers[index])
                return band+scale*half[index],band
            if not landed:
                cap,axis=end_cap(0,-1)
                rings=np.concatenate((cap,rings))
                middle=np.concatenate((axis,middle))
            if self.out>0:
                # The rounded wire carries a finite film over its crown.
                # Orient the cross section continuously with the free strand.
                sign=1 if normal[-1]@radial>0 else -1
                uy=u[0,:,0]
                r_sections=[];mid_sections=[]
                for angle in np.linspace(.32,2.48,12):
                    rr=.0872+.0015*cos(angle)
                    offset=width[-1]*uy
                    radius_dir=(np.sqrt(1-(offset/rr)**2)[:,None]*radial+
                                (offset/rr)[:,None]*across)
                    outward=cos(angle)*radius_dir+sin(angle)*L.rot[0,:,2]
                    wire=L.p[0]+rr*radius_dir+(.148+.0015*sin(angle))*L.rot[0,:,2]
                    h=thick[-1]*np.sqrt(np.maximum(0.,1-uy**2))[:,None]
                    band=wire+h*outward
                    mid_sections.append(band)
                    r_sections.append(band+sign*thick[-1]*v[0]*outward)
                # Blend the last span onto the outer wire tangent, preserving
                # the lower face's contact with the rounded metal at the mouth.
                blend=np.linspace(0,1,7)[:,None,None]**2
                rings[-7:]+=blend*(r_sections[0]-rings[-1])
                middle[-7:]+=blend*(mid_sections[0]-middle[-1])
                rings=np.concatenate((rings,r_sections[1:]))
                middle=np.concatenate((middle,mid_sections[1:]))
            elif len(self.parcels)>1:
                # Close the upstream end after the last parcel detaches.
                tip=centers[-1]+thick[-1]*tangent[-1]
                weights=np.sin(np.linspace(pi/2,.02,7)[1:])[:,None,None]
                band=tip+weights*(middle[-1]-tip)
                rings=np.concatenate((rings,band+weights*half[-1]))
                middle=np.concatenate((middle,band))
            if landed:
                # The oblique jet meets the moving water along its whole
                # footprint. Flatten the submerged seam onto the local surface.
                level,r=basin_level(self.caught)
                for band in (rings,middle):
                    join=self.receiver_z(band[0,:,:2],L.n,level,r)-.00005
                    blend=np.exp(-np.linalg.norm(band.mean(1)-band[0].mean(0),axis=1)/.006)
                    band[:,:,2]+=blend[:,None]*(join-band[0,:,2])
            rings=conserve_sheet_volume(rings,middle,self.flight)
            # Material coordinate on the exact published rings. Neither the
            # receiver crossing nor the lip extension is an airborne parcel.
            stations = arc[int(landed):int(landed)+len(self.parcels)]
            self.jet_boundaries = (stations[1:] + stations[:-1]) * .5
            leading = 0 if landed else len(cap)
            self.jet_arc = np.pad(distance, (leading,len(rings)-leading-len(distance)), mode='edge')
            self.jet_landed = landed
            # Mean optical chord for a ray through this local elliptical section.
            # Coefficients are in reciprocal metres in the native broth material.
            self.optical_depth['jet']=2*np.linalg.norm(rings-middle,axis=2)
            yield 'jet',rings,True
BOND_J=1.5e-5
SHEAR_COEFF=.22
def debond(energy,ids,work):
    """Partition positive local force times slip across the contacted bonds."""
    if work<=0 or not len(ids):return 0.
    # Every contacted bond receives an equal share, with surplus available
    # for compression of a neighbour or for dissipation in sliding.
    old=energy[ids]
    actual=np.minimum(BOND_J,old+work/len(ids))
    energy[ids]=actual
    return float(np.sum(actual-old))

class Soil:
    def __init__(self,stage):
        from .deposit import Relief
        self.relief=[Relief(stage,'/World/'+soil(i),.00006) for i in range(18)]
        self.centers=np.array([mesh.center for mesh in self.relief])
        self.gaps=np.zeros((18,18))
        for i,s in enumerate(self.relief):
            for j in GROUPS[ORIGIN[i]]:
                if i!=j:self.gaps[i,j]=s.advance_gap(self.relief[j],SCRAPS[i,0]-SCRAPS[j,0])
        self.front=np.array([mesh.local_triangles[:,:,1].max() for mesh in self.relief])
        self.height=np.array([mesh.local_triangles[:,:,2].max() for mesh in self.relief])
        self.seats=[]
        self.local=SCRAPS.copy()
        self.state=np.zeros(18,int) # stuck, sliding, flight, caddy, drain, stray
        self.p=SCRAPS+A(DISH)[ORIGIN]
        self.v=np.zeros_like(self.p)
        self.quat=np.tile([0.,0.,0.,1.],(18,1))
        self.spin=np.zeros_like(self.p)
        self.C=np.linspace(24,26,18)
        self.energy=np.zeros(18)
        self.shear=np.zeros(3)
        self.slide_heat=np.zeros(3)
        self.hit=0.
    def seat(self,i,dest,base,dt=H):
        # Wet pieces arrest on impact. Their actual pulp and inclusion relief
        # sets the first vertical contact with earlier deposits in this vessel.
        p=self.p[i]
        supports=np.flatnonzero(self.state==dest)
        # First exclude the whole swept approach to the floor/pile using
        # rotation-invariant mesh bounds. Only near contact needs a raster.
        ceiling=max((self.p[k,2]+self.relief[k].radius for k in supports),default=base)
        if p[2]-self.relief[i].radius>max(base,ceiling):return
        self.relief[i].orient(Rot.from_quat(self.quat[i]).as_matrix())
        lower=base-self.relief[i].base
        def limit(at):
            h=lower
            which=-1
            pt=None
            for k in supports:
                xy=at[:2]-self.p[k,:2]
                if xy@xy>(self.relief[i].radius+self.relief[k].radius)**2:continue
                off,local=self.relief[i].touch(self.relief[k],xy)
                stop=self.p[k,2]+off
                if stop>h:h=stop;which=int(k);pt=self.p[k]+local
            return h,which,pt
        if p[2]>limit(p)[0]:return
        # Semi-implicit flight uses the post-gravity velocity over H. Find
        # first touch on that segment instead of sinking to the slab below.
        before=p-dt*self.v[i]
        low,high=0.,1.
        for j in range(10):
            f=(low+high)/2
            at=before+f*dt*self.v[i]
            if at[2]>limit(at)[0]:low=f
            else:high=f
        p[:]=before+high*dt*self.v[i]
        h,other,point=limit(p)
        if other<0:point=np.r_[p[:2]+self.relief[i].first,base]
        impact=-self.v[i]*(MASS_G[i]*.001)
        self.seats.append((int(i),dest,other,point,impact,high,h-p[2]))
        p[2]=h
        self.state[i]=dest
        self.hit+=abs(self.v[i,2])*MASS_G[i]/.2
        self.v[i]=0.
        self.spin[i]=0.
    def advance(self,L):
        self.hit=0.
        self.seats=[]
        flight_dt=np.full(18,H)
        for d in range(3):
            ids=GROUPS[d];sl=slice(ids[0],ids[-1]+1);k=d+1
            pose=L.rot[k];base=L.p[k];state=self.state[sl];local=self.local[sl]
            alive=state<2
            if alive.any():
                previous_attitude=Rot.from_quat(self.quat[sl][np.argmax(alive)]).as_matrix()
                self.quat[sl][alive]=L.pose[k,3:]
                self.spin[sl][alive]=L.w[k]
                supported_fraction=np.ones(len(ids))
                self.C[sl]+=H*(L.T[k,1]-self.C[sl])*.062*alive
                blade=pose.T@(L.p[4]-base)
                if abs(blade[2])<.025 and abs(blade[0])<.04:
                    dy=blade[1]-local[:,1]
                    push=alive&(abs(blade[0]-local[:,0])<.024)&(dy<self.front[sl]+.0015)&(dy>-.012)&(blade[2]<local[:,2]+self.height[sl])
                    speed=max(0.,float((L.v[k]-L.v[4])@pose[:,1]))
                    work=L.press[d]*speed*H*SHEAR_COEFF if push.any() else 0.
                    self.shear[d]+=work
                    bonds=self.energy[sl]
                    available=max(0.,work-debond(bonds,np.flatnonzero(push),work))
                    state[push&(bonds>=BOND_J)]=1
                    slides=push&(state==1)
                    previous_local=local[:,:2].copy()
                    local[slides,1]=np.minimum(local[slides,1],blade[1]-.0015-self.front[sl][slides])
                    # Axial non-penetration for moist fragments pushed as a train.
                    if slides.any():
                        for j in np.argsort(-local[:,1]):
                            if state[j]!=1:continue
                            for l in range(len(ids)):
                                if j==l or state[l]>=2 or local[l,1]>local[j,1]:continue
                                gap=self.gaps[ids[j],ids[l]]
                                if local[j,1]-local[l,1]<gap:
                                    available=max(0.,available-debond(bonds,[l],available))
                                    if bonds[l]>=BOND_J:
                                        state[l]=1;local[l,1]=local[j,1]-gap
                    self.slide_heat[d]+=available
                    local[:,2]=surface(d,np.linalg.norm(local[:,:2],axis=1))
                    falls=alive&(state==1)&(np.linalg.norm(local[:,:2],axis=1)>R[d])
                    if falls.any():
                        # Intersect the pushed centre trajectory with the
                        # circular rim. Gravity acts only for the free fraction.
                        start=previous_local[falls]
                        delta=local[falls,:2]-start
                        a=np.sum(delta*delta,axis=1)
                        b=np.sum(start*delta,axis=1)
                        c=np.sum(start*start,axis=1)-R[d]**2
                        fraction=np.clip((-b+np.sqrt(np.maximum(0.,b*b-a*c)))/np.maximum(a,1.e-18),0.,1.)
                        supported_fraction[falls]=fraction
                        remaining=H*(1.-fraction)
                        flight_dt[sl][falls]=remaining
                        attitude=Rot.from_quat(L.pose[k,3:])
                        self.quat[sl][falls]=(Rot.from_rotvec(-remaining[:,None]*L.w[k])*attitude).as_quat()
                        state[falls]=2
                # Inherit the actual world velocity of the pressure-driven
                # slide, including motion of the tilted dish.
                travel=local[alive]@pose.T+base-self.p[sl][alive]
                centroid_travel=self.centers[sl][alive]@(pose-previous_attitude).T
                self.v[sl][alive]=(travel+centroid_travel)/H
                self.p[sl][alive]+=travel*supported_fraction[alive,None]
        deposited=self.state==3
        exchange=(self.C[deposited]-L.fixed['caddy'])*H*.047
        self.C[deposited]-=exchange
        L.fixed['caddy']+=(exchange@MASS_G[deposited])*3.55/350
        self.C+=H*(22-self.C)*.004
        flight=self.state==2
        if flight.any():
            # Gravity exerts no torque about the particle centre. Rotate by
            # the carried angular velocity before the translational sweep.
            dt=flight_dt[flight]
            previous=Rot.from_quat(self.quat[flight])
            attitude=Rot.from_rotvec(dt[:,None]*self.spin[flight])*previous
            self.quat[flight]=attitude.as_quat()
            # The mesh origin is on its foot. Translate the material centroid
            # ballistically and recover the origin from the integrated attitude.
            self.v[flight,2]-=9.81*dt
            self.p[flight]+=(previous.apply(self.centers[flight])-attitude.apply(self.centers[flight])
                             + self.v[flight]*dt[:,None])
            for i in np.flatnonzero(flight)[np.argsort(self.p[flight,2])]:
                p=self.p[i]
                if self.v[i,2]>=0:continue
                if np.linalg.norm(p[:2]-CADDY[:2])<.09:
                    self.seat(i,3,CADDY[2]+.005,flight_dt[i])
                elif .247<p[0]<.869 and .091<p[1]<.48:
                    if np.linalg.norm(p[:2]-DRAIN[:2])<.046:self.seat(i,4,DRAIN[2],flight_dt[i])
                    else:self.seat(i,5,.7895,flight_dt[i])
                else:self.seat(i,5,.927,flight_dt[i])
