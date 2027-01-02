"""Oil heights on the pan in metres. The visual mesh uses the same samples."""
import math
import numpy as np
from .design import FLOOR, LOTS, PAPER_X, PAPER_Y, R_BASE

STEP=.002
RHO=LOTS['FryingOil'][1]  # g/ml
G_PER_M=STEP**2*1e6*RHO
# Estimated retained volume of the folded pad, effective void depth 2.24 mm.
CAPACITY=5.65*RHO
AXIS=STEP*np.arange(-54,55)
X,Y=np.meshgrid(AXIS,AXIS)
BASE=np.hypot(X,Y)<R_BASE-2*STEP

def pose(p,pad):
    # Express the *bottom* of the rigid grip's paper fold in pan coordinates.
    dx,dy,dz=pad.p-p.p
    c,s=math.cos(p.a),math.sin(p.a)
    return (c*dx-s*dz,dy,s*dx+c*dz-FLOOR,pad.a-p.a)

def patch(q):
    x,y,z,a=q
    c=math.cos(a)
    footprint=(np.abs(X-x)<=PAPER_X*c)&(np.abs(Y-y)<=PAPER_Y)&BASE
    return footprint,z-(X-x)*math.tan(a)

class Film:
    def __init__(self):
        self.g=np.zeros_like(X)
        self.last=None
        self.rub_J=0.
        self.conduct_J=0.

    def add(self,g,dx,dy):
        # Impact pool spreading kernel, 37 mm outer radius, normalized per parcel.
        w=BASE*np.maximum(0.,1.-((X-dx)**2+(Y-dy)**2)/.037**2)
        self.g+=w*(g/w.sum())

    def wick_into_batter(self, sheet, pan_C):
        """Debit only oil covered by the supported, spreading liquid sheet."""
        if not sheet.mass_in or sheet.yawless or not np.all(sheet.supports == 1):
            return None
        # The liquid solver works in the pan plane. Its disk is centred on
        # (liquid_x, 0) at the returned pose. Require all four corners of each
        # 2 mm cell to be inside the disk, including at a moving contact line.
        dx = np.abs(X - sheet.liquid_x) + STEP/2
        dy = np.abs(Y) + STEP/2
        covered = BASE & (dx*dx + dy*dy <= sheet.radius**2)
        wet = covered & (self.g > 0)
        supply = float(self.g[wet].sum())
        # The original 0.9% capacity belongs to the whole wet portion. Unused
        # capacity remains as the sheet spreads after the stream has stopped.
        room = max(0., .009*sheet.mass_in - sheet.oil_g)
        take = min(supply, room)
        if take:
            self.g[wet] *= 1. - take/supply
            sheet.receive(0., take, pan_C)
            sheet.load[0] = sheet.mass*.00981
        return dict(centre_x_m=float(sheet.liquid_x), radius_m=float(sheet.radius),
                    wet_cells=int(wet.sum()), available_g=supply, room_g=room,
                    absorbed_g=take, remaining_g=float(self.g.sum()), pan_C=float(pan_C))

    def surface(self):
        # Two triangles per grid square. Dry squares expose the metal.
        z=self.g/G_PER_M
        i,j=np.nonzero((z[:-1,:-1]+z[1:,:-1]+z[:-1,1:]+z[1:,1:])>0.)
        a=i*z.shape[1]+j
        b=a+z.shape[1]
        faces=np.vstack((np.c_[a,a+1,b],np.c_[a+1,b+1,b]))
        return np.stack((X,Y,FLOOR+z),axis=-1),faces

    def read(self,p,pad):
        q=pose(p,pad)
        face,z=patch(q)
        gap=z-self.g/G_PER_M
        wet=face&(self.g>0.)
        return dict(paper_local_x_y_gap_pitch=q,base_min_gap_m=q[2]-PAPER_X*abs(math.sin(q[3])),
                    film_min_gap_m=float(gap[wet].min()) if wet.any() else None,
                    footprint_oil_g=float(self.g[face].sum()),wet_contact_m2=float(((gap<=0)&wet).sum()*STEP**2))

    def advance(self,m,q0,v0,dt):
        """Use the returned PhysX step, including its contact impulse, once."""
        pan,pad=m.b['Pan'],m.b['Paper']
        q1=pose(pan,pad)
        # Momentum balance subtracts the bounded grip, gravity and carried oil.
        # PhysX itself applies the equal/opposite pan reaction and friction.
        ext=pad.lastforce.copy()
        ext[2]-=9.81*pad.mass+.00981*m.paper_oil
        reaction=pad.mass*(pad.v-v0)/dt-ext
        normal=np.array([math.sin(pan.a),0.,math.cos(pan.a)])
        # A hand pushing the pad alone cannot supply the pan reaction.
        # Use the current paper/pan pair for seating, and tangential
        # momentum balance for friction after subtracting the hand load.
        axial=float(reaction@normal)
        N=m.paper_pan_N
        Ft=reaction-axial*normal
        reaction=N*normal+Ft
        delta=np.subtract(q1[:2],q0[:2])
        ds=float(np.linalg.norm(delta))
        foot0,h0=patch(q0)
        foot1,h1=patch(q1)
        film=self.g/G_PER_M
        # Conservative quadrature. A finite, overlapping oil column must
        # actually touch the bottom at BOTH ends of the integration interval.
        under=foot0&foot1
        gap0=h0-film
        gap1=h1-film
        wet=under&(film>0)
        contact=wet&(gap0<=0)&(gap1<=0)
        # Also require loaded seating at the pan, within 40 microns of
        # the metal. A first brush of the pool on descent cannot wick.
        seated=contact&(np.maximum(h0,h1)<=.000040)
        loaded=bool(N>.002 and seated.any())
        before=m.oil
        take=work=conduct=0.
        if loaded:
            factor=min(1.,N/.022)
            # Capillary pickup is limited by volume under the moving pad,
            # pore storage, and local slip. Preserve a boundary lubricant.
            residue=np.maximum(.000008,np.maximum(h0,h1))*G_PER_M
            mobile=np.maximum(0.,self.g[seated]-residue[seated])
            available=float(mobile.sum())
            take=min(max(0.,CAPACITY-m.paper_oil),available*(-math.expm1(-ds*factor/.009)))
            if take:
                if not m.paper_oil:m.event.append(('paper_uptake',m.t))
                self.g[seated]-=mobile*(take/available)
                m.paper_oil+=take
                m.oil-=take
            # Squeeze the remaining liquid sideways under the contacting sole.
            # Only sites at the loaded base receive a thin rubbed-out film.
            coat=under&(np.maximum(h0,h1)<=.000008)
            need=np.maximum(0.,.000008*G_PER_M-self.g[coat])
            excess=np.maximum(0.,self.g[seated]-residue[seated])
            if need.sum()>0 and excess.sum()>0:
                moved=min(need.sum(),excess.sum())*(-math.expm1(-ds*factor/.001))
                self.g[seated]-=excess*(moved/excess.sum())
                self.g[coat]+=need*(moved/need.sum())
            m.wipe_travel+=ds
            tangential=np.array([math.cos(pan.a)*delta[0],delta[1],-math.sin(pan.a)*delta[0]])
            work=max(0.,-float(Ft@tangential))
            self.rub_J+=work
            m.signal['wipe']=math.sqrt(work/dt*6.)
            # Heat the contacted paper and carry in the absorbed oil's enthalpy.
            conduct=dt*570.*seated.sum()*STEP**2*factor*(m.pan_temp-m.temp_paper)
            self.conduct_J+=conduct
            m.temp_paper+=(conduct+work+take*1.76*(m.pan_temp-m.temp_paper))/(pad.mass*1300.+m.paper_oil*1.76)
            m.pan_temp-=conduct/(.52*790)
        self.last=dict(start_s=m.t-dt,end_s=m.t,paper_start_local_x_y_gap_pitch=q0,
            paper_end_local_x_y_gap_pitch=q1,base_gap_start_m=q0[2]-PAPER_X*abs(math.sin(q0[3])),
            base_gap_end_m=q1[2]-PAPER_X*abs(math.sin(q1[3])),
            film_gap_start_m=float(gap0[wet].min()) if wet.any() else None,
            film_gap_end_m=float(gap1[wet].min()) if wet.any() else None,
            overlap_oil_g=float(film[wet].sum()*G_PER_M),contact_area_m2=float(contact.sum()*STEP**2),
            seated_wet_area_m2=float(seated.sum()*STEP**2),
            loaded=loaded,normal_N=N,normal_impulse_Ns=N*dt,tangential_N=Ft.tolist(),
            grip_N=pad.lastforce.tolist(),reaction_N=reaction.tolist(),grip_work_J=pad.work,
            displacement_m=ds,loaded_slip_m=ds if loaded else 0.,rub_J=work,conduction_J=conduct,
            oil_before_g=before,absorbed_g=take,oil_after_g=m.oil,paper_g=m.paper_oil,
            field_error_g=float(self.g.sum()-m.oil),paper_C=m.temp_paper,pan_C=m.pan_temp,
            wipe_excitation=m.signal['wipe'])
