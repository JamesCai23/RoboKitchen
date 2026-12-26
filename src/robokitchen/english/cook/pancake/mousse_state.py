"""05C5 optical, thermal and process response from registered contacts.

The recipe quantities and timing use the recipe timing for 05C5. Transport and
structural coefficients are explicit engineering assumptions, not a calibrated
food model. The stratum collision hulls do not expand or interdiffuse.
"""
from math import dist, exp, hypot, isfinite

# Four portions per group. SI lengths. Food masses and heat capacities in g and J/g/K.
GROUPS = (
    ('ENChocolate', 37.5, .025, .014, (0.28,0.12,0.071), 1.8),
    ('ENLoosen', 16.5, .027, .011, (.95,.93,.84), 3.8),
    ('ENFold', 33., .027, .020, (.96,.94,.89), 3.8),
    ('ENSugar', 6.25, .024, .004, (1.,.91,.70), 1.25),
    ('ENRamekin', 78., .038, .050, (.88,.92,.97), .84),
)
NAMES = tuple(g[0]+str(i) for g in GROUPS for i in range(4))
ID = {k:i for i,k in enumerate(NAMES)}
CP = tuple(g[-1]*g[1] for g in GROUPS for i in range(4))
DOORS = ('leftDoor', 'rightDoor')
SHELF = (1.067, 2.078, 1.604)
COLD_CAPACITY = 2500.0  # J/K. Effective cabinet liner + air, added load
LATENT_J = 37.5*32.0
MELT_C = 32.
MIN_CHILL_S = 7200.0
MAX_CHILL_S = 10800.0


def thermal(T, liquid, q, i):
    """Enthalpy with a reversible melting plateau for the chocolate."""
    if i >= 4:
        return T + q / CP[i], 0.0
    enthalpy = (T-MELT_C)*CP[i] + liquid*LATENT_J + q
    fraction = min(1.,max(0.,enthalpy/LATENT_J))
    return MELT_C + (enthalpy-fraction*LATENT_J)/CP[i], fraction


def inside(p):
    x,y,z = p['xyz']
    return .742 < x < 1.389 and 1.930 < y < 2.311 and 1.604 < z < 1.780


def locations(row):
    """Resolve positive impulses against the actual rigid actors, not phase tags."""
    pairs=set()
    for names,impulse in row['contacts_Ns'].items():
        if impulse > 1.e-9:
            a,b = names.split('/')
            pairs.add((ID.get(a,a),ID.get(b,b)))
    return pairs | {(b,a) for a,b in pairs}


class State:
    def __init__(self):
        self.T = [22.0]*20
        self.liquid = [0.0]*20
        self.peak = [22.0]*4
        self.melt = [0.0]*4
        self.foam = [0.0]*4
        self.before = [0.0]*4
        self.whisk_s = [0.0]*4
        self.loosen = [0.0]*4
        self.fold = [0.0]*4
        self.gel = [0.0]*4
        self.first = [None]*4
        self.second = [None]*4
        self.chill = [0.0]*4
        self.dwell = 0.0
        self.stirred = [0.0]*4
        self.contact_s = [0.0]*4
        self.peak_gap_s = [0.0]*4
        self.still_s = [0.0]*4
        self.plate_s = [0.0]*4
        self.total_pan = self.total_cold = self.total_air = 0.
        self.prev = None
        self.t = None

    def step(self, row):
        t = row['t']
        dt = t - self.t if self.t is not None else 0.
        if not isfinite(t) or (self.t is not None and abs(dt-.05) > 1.e-6):
            raise ValueError("expected 20 Hz physical samples")
        self.t = t
        ps = row['pieces']
        if len(ps) != 20:
            raise ValueError("expected four ramekins plus sixteen ingredient portions")
        pairs = locations(row)
        cabinet = row['cold_C']
        closed = max(abs(a) for a in row['door_deg']) <= 2.5
        in_cold = [inside(p) for p in ps]
        xyz = [p['xyz'] for p in ps]
        hot = row['pan_C']
        if not (0. <= cabinet <= 35. and 0. <= hot <= 350.):
            raise ValueError("invalid native temperatures")
        prev = self.prev if self.prev is not None else xyz
        self.prev = xyz
        q = [0.0]*20
        pan_J = cold_J = 0.
        for i,p in enumerate(ps):
            # Measured impulses couple layers in contact in either direction.
            for a,b in ((i,'frypan'),):
                if (a,b) in pairs and p['support']=='pan':
                    conductance = (1.58 if i<4 else 0.8)
                    heat = dt*conductance*(hot-self.T[i])
                    pan_J += heat
                    q[i] += heat
            # Air and cabinet loads. Reverse the cabinet transfer exactly once.
            air = cabinet if in_cold[i] else 22.
            heat = dt*(.026 if i<16 else .078)*(air-self.T[i])
            q[i] += heat
            if in_cold[i]:
                cold_J -= heat
            else:
                self.total_air += heat
        for a,b in pairs:
            if type(a) is int and type(b) is int and a < b:
                heat = dt*(1.2 if b<16 else .52)*(self.T[b]-self.T[a])
                q[a] += heat
                q[b] -= heat
        self.total_pan += pan_J
        self.total_cold += cold_J
        for i in range(20):
            self.T[i], self.liquid[i] = thermal(self.T[i],self.liquid[i],q[i],i)

        supported = []
        for i in range(4):
            choc, first, rest, sugar, cup = (i+4*j for j in range(5))
            self.peak[i] = max(self.peak[i],self.T[i])
            self.melt[i] = max(self.melt[i],self.liquid[i])
            base = (i,'frypan') in pairs and ps[i]['support']=='pan'
            path = dist(xyz[i][:2],prev[i][:2])
            if base:
                self.contact_s[i] += dt
                if self.liquid[i] < .98:
                    stirring = ps[i]['peak_N'] > .001 and path > .0003
                    self.still_s[i] = 0. if stirring else self.still_s[i]+dt
                    self.peak_gap_s[i] = max(self.peak_gap_s[i],self.still_s[i])
                    if stirring:
                        self.stirred[i] += path
            # Orbital travel in the preparation vessel, before the chocolate.
            p = xyz[first]
            tray = row['prep_xyz']
            d = dist(p[:2],prev[first][:2])
            loaded = ps[first]['peak_N']>.001
            if (dist(p[:2],tray[:2]) < .091 and .003 < p[2]-tray[2] < .065
                    and dist(xyz[rest],p)<.034 and loaded and d>.00015):
                sugared = dist(xyz[sugar],p)<.019 and xyz[sugar][2]>p[2]
                limit = 1.0 if sugared else .61
                self.foam[i] += (limit-self.foam[i])*(1.-exp(-d/.42))
                if sugared:
                    self.whisk_s[i] += dt
                else:
                    self.before[i] = max(self.before[i],self.foam[i])
            if base and (first,choc) in pairs:
                if self.first[i] is None:
                    self.first[i] = (t, self.liquid[i], self.foam[i])
                if loaded and self.second[i] is None:
                    self.loosen[i] += d
            if (self.first[i] and (rest,sugar) in pairs and xyz[rest][2] > p[2]
                    and (base or self.second[i] is not None)):
                if self.second[i] is None:
                    self.second[i] = (t,self.loosen[i])
            if self.second[i] and dist(xyz[choc][:2],row['pan_xyz'][:2])<.103 and                     0. < xyz[choc][2]-row['pan_xyz'][2] < .046 and ps[rest]['peak_N'] > .001:
                travel = dist(xyz[rest],prev[rest])
                speed = travel/max(dt,1.e-4)
                if speed < .065:
                    self.fold[i] += abs(xyz[rest][2]-prev[rest][2])
                else:
                    self.foam[i] *= exp(-2.6*travel)

            filled = all(dist(xyz[k][:2], xyz[cup][:2])<.013 and
                         -.022 < xyz[k][2]-xyz[cup][2]<.036 for k in (choc,first,rest,sugar))
            if filled and (cup,'ENDish') in pairs and (choc,cup) in pairs:
                self.plate_s[i] += dt
            stored = (filled and in_cold[cup] and (cup,'refrigerator') in pairs and
                      abs(xyz[cup][2]-SHELF[2]-.025)<.004 and (choc,cup) in pairs and
                      all(ps[k]['peak_N']<.02 for k in (choc,first,rest,sugar,cup)))
            supported.append(stored)
            if stored and closed:
                self.chill[i] += dt
            # Kinetic setting takes time at low core temperature, even after
            # chocolate begins to re-solidify. A short spike will not set it.
            if self.second[i] and filled:
                core = max(self.T[k] for k in (choc,first,rest,sugar))
                rate = max(0.,min(1.,(14.-core)/7.))/1160.
                self.gel[i] += (1.-self.gel[i])*(1.-exp(-dt*rate))
        if all(supported) and closed:
            self.dwell += dt
        return pan_J, cold_J

    def residual_J(self):
        stored = sum((T-22.)*c for T,c in zip(self.T,CP)) + LATENT_J*sum(self.liquid)
        return self.total_pan+self.total_air-self.total_cold-stored
