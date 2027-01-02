"""08C2: compliant parallel pinch, in SI units. The guided wrist keeps the pads parallel."""
import numpy as np

class Pinch:
    mu = .55
    stiffness = 12000.             # N/m per crumb contact
    damping = 20.                 # Ns/m
    limit = 4.                    # N per side
    thickness = .00058
    depth = .012
    span = .013

    def __init__(self, wrist):
        self.wrist = wrist
        self.half = .0355
        self.aperture = self.half + .00036
        self.closed = False
        self.normal = np.zeros(2)
        self.contact = np.zeros(3)
        self.impulse = np.zeros(3)
        self.overlap = 0.
        self.work = 0.
        self.squeeze_work = 0.
        self.slip = 0.
        self.begin()

    def begin(self):
        self.impulse[:] = 0.
        self.floor_impulse = 0.
        self.impact = 0.
        self.closing_speed = 0.

    def solve(self, cake, dt, gravity, operating):
        # Carrier.step integrated the unloaded wrist. Solve the two-body
        # velocity constraint before accepting that free step. Only the
        # resulting contact impulse can move cake off the board.
        w = self.wrist
        before = cake.p.copy()
        gap = before[2] - cake.floor
        vz = cake.v[2]
        cake.v[2] -= gravity*dt
        old = self.aperture
        target = self.half + (-.00033 if self.closed else .00036)
        self.aperture += np.clip(target-old, -.006*dt, .006*dt)
        d = w.p-cake.p
        self.overlap = max(0., min(d[2]+self.depth, cake.h)-max(d[2],0.))
        self.normal[:] = 0.
        self.contact[:] = 0.
        if operating and self.overlap>0 and abs(d[1])<.031+self.span and abs(d[0])<.004:
            reduced = 1./(1./w.mass+1./cake.mass)
            # Implicit spring/damper force at the end of this substep.
            # A separating pad has no attraction. Limit by real overlap.
            cap = self.limit * min(1.,self.overlap/self.depth,(.031+self.span-abs(d[1]))/(2*self.span))
            vfree = cake.v-w.v
            dx_free = -d[0]+cake.v[0]*dt
            lo,hi = -cap,cap
            for _ in range(20):
                fx = (lo+hi)*.5
                dv = fx*dt/reduced
                offset = dx_free+dt*dv
                relative = vfree[0]+dv
                def pressure(sign):
                    compression = self.half-self.aperture+sign*offset
                    if compression<=0:return 0.
                    return min(cap,max(0.,self.stiffness*compression+sign*self.damping*relative))
                left,right = pressure(-1),pressure(1)
                if fx<left-right:lo=fx
                else:hi=fx
            self.normal[:] = left,right
            limit = self.mu*(left+right)
            tangent = -vfree[1:]*reduced/dt
            tangent *= min(1.,limit/max(1e-12,np.linalg.norm(tangent)))
            self.contact[:] = left-right,*tangent
            impulse = self.contact*dt
            self.impulse += impulse
            cake.v += impulse/cake.mass
            w.v -= impulse/w.mass
            w.p -= impulse*dt/w.mass
            self.squeeze_work += (old-self.aperture)*(left+right)
            if limit>0:self.slip += dt*np.linalg.norm((cake.v-w.v)[1:])
        cake.p += cake.v*dt
        if cake.p[2]<=cake.floor:
            self.floor_impulse += max(0.,-cake.mass*cake.v[2])
            # A supporting constraint still supplies m*g*dt at rest. Only a
            # closing gap dissipates impact energy. Interpolate to touchdown
            # so the part of a gravity step after contact cannot excite sound.
            if gap > 1.e-9 and cake.v[2] < 0.:
                fraction = min(1., gap/(-cake.v[2]*dt))
                speed_in = max(0., -(vz + fraction*(cake.v[2]-vz)))
                self.closing_speed = max(self.closing_speed, speed_in)
                self.impact += .5*cake.mass*speed_in**2
            speed = np.linalg.norm(cake.v[:2])
            cake.v[:2] *= max(0.,1.-.48*max(0.,-cake.v[2])/max(speed,1.e-12))
            cake.p[2] = cake.floor
            cake.v[2] = max(0.,cake.v[2])
        self.work += self.contact @ (cake.p-before)

    def report(self, cake):
        return dict(wrist_m=self.wrist.p.copy(),wrist_m_s=self.wrist.v.copy(),
                    pad_faces_x_m=self.wrist.p[0]+np.array([-1,1])*self.aperture,
                    half_width_m=self.half,overlap_m=self.overlap,normal_N=self.normal.copy(),
                    mu=self.mu,contact_N=self.contact.copy(),impulse_Ns=self.impulse.copy(),
                    cake_m=cake.p.copy(),cake_m_s=cake.v.copy(),lift_m=cake.p[2]-cake.floor,
                    gravity_N=cake.mass*9.81,board_N=cake.support,contact_work_J=self.work,
                    squeeze_J=self.squeeze_work,slip_m=self.slip,
                    board_impulse_Ns=self.floor_impulse,closing_m_s=self.closing_speed,
                    board_impact_J=self.impact)
