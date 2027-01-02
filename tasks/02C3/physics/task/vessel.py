"""Level two-shoe bowl lift. Coordinates refer to the flat inner floor.
Only the underside of the out-turned lip can take the lifting impulse.
The reserve has a horizontal, damped gravity-wave mode relative to the bowl.
"""
import math
import numpy as np

R = .048
SHELL = .052
LIP = .059
LEDGE = .027
BRIM = .033
FOOT = .010
TARE = .184
SHOE_OPEN = .063
SHOE_CLOSED = .053
Z = np.array([0., 0., 1.])
GRAVITY = 9.81
RHO = 965.

def height(g):
    return g*.001/(RHO*math.pi*R**2)


class Reserve:
    """One food lot supported by the inside floor from filling through release."""
    def __init__(self, origin):
        self.g = self.normal = 0.
        self.floor = origin.copy()
        self.velocity = np.zeros(3)
        self.offset = np.zeros(2)
        self.drift = np.zeros(2)

    def slope(self):
        # First moment of a tilted circular free surface.
        return self.offset*(4*height(self.g)/R**2)

    def obs(self):
        h = height(self.g)
        center = self.floor.copy()
        center[:2] += self.offset
        center[2] += .5*(h + self.slope()@self.offset)
        return dict(g=self.g, x=center, v=self.velocity, normal=self.normal,
                    held=False, supported=self.normal>0, support='tartare_bowl',
                    mean_depth_m=h, tilt=self.slope(), centroid_shift_m=self.offset,
                    relative_m_s=self.drift)


class Bowl:
    def __init__(self, cream):
        self.food = cream
        self.p = cream.floor
        self.v = np.zeros(3)
        self.pad = np.zeros(3)
        self.gap = SHOE_OPEN
        self.landed = True
        self.floor_force = TARE*GRAVITY
        self.work = self.peak = self.peak_wave = self.loss = self.impact = 0.
        self.min_freeboard = BRIM
        self.heel = np.zeros(2)
        self.active = False
        self.contact = None
        self.trace = {}

    def obs(self):
        return dict(id='tartare_bowl', tare_g=TARE*1000, gross_g=TARE*1000+self.food.g,
                    origin_m=self.p, foot_m=self.p-FOOT*Z, velocity_m_s=self.v,
                    gross_support_N=self.floor_force if self.active else self.food.normal+TARE*GRAVITY,
                    landed=self.landed, lift_N=self.pad, half_gap_m=self.gap, work_J=self.work,
                    peak_lift_N=self.peak, peak_wave_m=self.peak_wave, damping_W=self.loss,
                    min_freeboard_m=self.min_freeboard, **self.trace)

    def step(self, guide, gap, dt, source, destination):
        """Unilateral normal constraint + Coulomb stick/slip, with fluid feedback."""
        self.active = True
        self.gap = gap
        c = self.food
        mf = c.g*.001
        gross = mf + TARE
        # Viscous emulsion in a cylindrical cup. The first antisymmetric mode
        # stores work from the wall and returns the opposite impulse to it.
        k = 1.841/R
        w2 = GRAVITY*k*math.tanh(k*height(c.g))
        gamma = 1.46*math.sqrt(w2)
        force = -mf*(w2*c.offset + gamma*c.drift)
        self.loss = mf*gamma*float(c.drift@c.drift)
        prev = self.v.copy()
        vf = self.v[:2]+c.drift+dt*force/mf
        self.v[:2] -= dt*force/TARE
        self.v[2] -= GRAVITY*dt
        zfree = self.p[2]+self.v[2]*dt
        # Source trolley and kitchen stone have distinct measured heights.
        station = source if self.p[1] < -.6355 else destination
        base = station[2]
        dx,dy = guide[:2]-(self.p[:2]+self.v[:2]*dt)
        toe = gap+abs(dx)
        reach = math.hypot(toe,abs(dy)+.008)
        bearing = LIP-.0004-reach
        seated = bearing>0 and gap-abs(dx)>=SHELL and guide[2]<=self.p[2]+LEDGE+.006
        zshoe = guide[2]-LEDGE if seated else -math.inf
        lifting = zshoe>base
        stop = max(base,zshoe)
        # Impulse required for nonpenetration. No pull on an opening shoe.
        J = gross*max(0.,(stop-zfree)/dt)
        if lifting and J>12.*dt:
            raise RuntimeError('bowl overload on lip')
        self.v[2] += J/gross
        tangent = -TARE*self.v[:2]
        if lifting:
            tangent += TARE*(guide[:2]-self.p[:2])/dt
        tangent *= min(1.,(.63 if lifting else .39)*J/(np.linalg.norm(tangent)+1e-16))
        self.v[:2] += tangent/TARE
        self.p += self.v*dt
        c.drift = vf-self.v[:2]
        c.offset += dt*c.drift
        c.velocity[:2] = vf
        c.velocity[2] = self.v[2]
        c.normal = mf/gross*J/dt
        self.floor_force = 0. if lifting else J/dt
        self.landed = self.floor_force>0
        self.pad[:2] = tangent/dt if lifting else 0.
        self.pad[2] = J/dt if lifting else 0.
        self.work += float(self.pad@self.v)*dt
        self.peak = max(self.peak,float(np.linalg.norm(self.pad)))
        wave = R*np.linalg.norm(c.slope())
        self.peak_wave = max(self.peak_wave,wave)
        self.min_freeboard = min(self.min_freeboard,BRIM-height(c.g)-wave-.0026)
        if self.min_freeboard<0:
            raise RuntimeError('free surface reaches lip')
        # Centre of pressure for a level bowl. The two finite shoes carry
        # unequal loads under acceleration. A pitch outside them would tip it.
        half_span = gap+.0015
        if J>1e-9:
            self.heel = mf/gross*c.offset+(LEDGE-.009 if lifting else -FOOT-.009)*tangent/J
            if abs(self.heel[0])>half_span or abs(self.heel[1])>(.008 if lifting else .038):
                raise RuntimeError('lost bowl support polygon')
        left = self.pad[2]*(.5-.5*self.heel[0]/half_span)
        side = 'shoes' if lifting and J else ('stone' if station is destination else 'trolley') if J else None
        self.impact = max(0.,J-gross*GRAVITY*dt) if self.contact!=side else 0.
        self.contact = side
        self.trace = dict(support=side,overlap_m=max(0.,bearing), wall_gap_m=gap-abs(dx)-SHELL,
            shoe_normal_N=[left,self.pad[2]-left],pressure_center_m=self.heel,
            points_m=[guide+np.array([s*half_span,self.heel[1],0.]) for s in (-1,1)] if lifting else [],
            normal_Ns=J,tangent_Ns=tangent,wall_on_sauce_N=force,lip_limit_N=12.,
            normal_impulse_excess_Ns=self.impact,friction_limit_Ns=(.63 if lifting else .39)*J,
            floor_gap_m=self.p[2]-base,relative_height_m=self.p[2]+LEDGE-guide[2],
            accel_m_s2=(self.v-prev)/dt)
