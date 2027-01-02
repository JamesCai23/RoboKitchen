"""Material coordinates are centred on each steak. SI mechanics, Celsius, grams."""
import math
import numpy as np

DT = .05
ROOM = 21.
SX, SY, SZ = .064, .039, .029
BOARD = np.array([1.79, -.543, .944])
OVEN = np.array([2.115, -.215, .956])
PAN = np.array([1.784, -.853, .992])
PLATE = np.array([1.766, -.215, .934])
OFF = np.array([[(i % 2 - .5)*SX, (i//2-.5)*SY, 0.] for i in range(4)])
SPREAD = OFF * [1.57, 1.75, 1.]
PAN_OFF = OFF * [1.23, 1.31, 1.]
SKIN = np.array([-.0001, .0002, .0001, -.0002])
HALF = np.array([0., 0., SZ/2])
NORI = np.array([[2.101+(j-1.5)*.046, -.586, .9277] for j in range(4)])
COUNTER = .927  # kitchen_04 Panel_46
PLATE_R = .124
RIM_R = 1.008*PLATE_R
# Flat stock occupies y=-424.04..-350.04 mm. The nearest board edge is
# -433.5 mm and the rolled rim ends at -339.992 mm.
CHEESE = np.array([[1.664+(j//2)*.139, -.38704+(j%2-.5)*.037, COUNTER] for j in range(4)])
PARK = np.array([1.60, -.45, 1.12])
KNIFE_REST = np.array([1.627,-.712,1.13])
ISSUE = dict(potato_starch=8., vegetable_oil=13.8, sake=7.425, mirin=16.8, soy_sauce=17.4)
LIQUID = tuple(ISSUE)[1:]
# Dissolved fractions by mass (estimates). Water and alcohol are volatile.
SOLUTE = {'sake':.055, 'mirin':.48, 'soy_sauce':.28}
CURD_DRY = 11.25
RAW_WATER = 63.75
BLADE = (-.066, .066)
NORI_CELLS = np.arange(-.0915,.092,.001)



def cap(v, limit):
    return v * min(1., limit / max(1e-12, float(np.linalg.norm(v))))


def rotate_x(v, a):
    c, s = np.cos(a), np.sin(a)
    q = np.array(v, dtype=float, copy=True)
    q[..., 1] = c*v[..., 1] - s*v[..., 2]
    q[..., 2] = s*v[..., 1] + c*v[..., 2]
    return q


class Handle:
    """A force-actuated material handle with unilateral fixture contact."""
    def __init__(self, pos, mass, limit):
        self.p = np.array(pos, dtype=float)
        self.v = np.zeros(3)
        self.mass, self.limit = mass, limit
        self.work = self.force = self.reaction = 0.
        self.impulse = np.zeros(3)
        self.peak = 0.
        self.travel = 0.

    def advance(self, target, floor, dt=DT, stiffness=240., external=None, samples=None):
        self.impulse[:]=0.
        self.peak=self.travel=0.
        self.y_min=self.y_max=self.p[1]
        if (target is not None and external is None and self.p[2]>=floor and self.limit>=self.mass*9.81 and
            float(self.v@self.v)<1.e-18 and np.max(abs(target-self.p))<1.e-10):
            self.reaction=0.
            self.force=self.peak=self.mass*9.81
            if samples is not None:samples[:]=self.p
            self.impulse[2]=self.force*dt
            return
        h = dt/8
        self.reaction = 0.
        for _ in range(8):
            f = np.zeros(3) if target is None else cap(
                self.mass*(stiffness*(target-self.p) - 2*math.sqrt(stiffness)*self.v + [0,0,9.81]), self.limit)
            self.force = float(np.linalg.norm(f))
            self.impulse+=h*f
            self.peak=max(self.peak,self.force)
            self.work += float(np.dot(f, self.v))*h
            acc = f/self.mass + [0,0,-9.81]
            if external is not None:
                acc += external/self.mass
            self.v += h*acc
            self.p += h*self.v
            if self.p[2] < floor:
                self.reaction += max(0., -self.mass*self.v[2]/dt)
                self.p[2] = floor
                self.v[2] = 0.
                self.v[:2] *= .84
            if samples is not None:samples[_]=self.p
            self.travel+=h*math.sqrt(float(self.v@self.v))
            self.y_min=min(self.y_min,self.p[1])
            self.y_max=max(self.y_max,self.p[1])


class Bend:
    def __init__(self):
        self.q = self.v = self.torque = self.work = 0.

    def advance(self, target, limit=.0018):
        for _ in range(8):
            self.torque = float(min(limit,max(-limit,.003*(target-self.q)-.00036*self.v)))
            self.work += self.torque*self.v*DT/8
            self.v += self.torque/.000014*DT/8
            self.q = np.float64(min(math.pi,max(0.,self.q+self.v*DT/8)))


class Food:
    def __init__(self):
        self.T = np.full((4,4), ROOM)  # lower face, core, upper face, cheese
        self.brown = np.zeros((4,2))
        self.water = np.full(4, 63.75)
        self.paper_g = self.vapour_g = 0.
        self.pan_C = ROOM
        self.remaining = ISSUE.copy()
        self.pan = {name: 0. for name in LIQUID}
        self.adhered = {name: np.zeros(4) for name in ISSUE}
        self.waste = {name: 0. for name in ISSUE}
        self.volatile = {name: 0. for name in ISSUE}
        self.drops = []
        self.specks=[[] for _ in range(4)]
        self.spill=[]
        self.preheat=False
        self.gel=np.zeros(4)
        self.wet_front=self.pool_volume=0.
        self.splash=0.
        self.ring_xy=np.zeros(2)
        self.rng = np.random.default_rng(4041)
        self.hiss = self.flux = self.watts = self.microwave = 0.
        self.paper_C = ROOM
        self.melt = np.zeros(4)
        self.solids = {k:0. for k in SOLUTE}
        self.face_sauce = np.zeros((4,2))
        self.face_solids = np.zeros((4,2))
        self.sauce_C = ROOM
        self.plate_film = np.zeros(4)
        self.plate_stock = {k:np.zeros(4) for k in SOLUTE}
        self.tray_C=np.full(4,ROOM)
        self.boil_rate = 0.
        self.foot=np.tile(PLATE,(4,1))
        self.pan_foot=np.tile(PAN,(4,1))
        self.wet_age=np.full(4,5.)

    def tofu_kg(self):
        return (CURD_DRY+self.water)*.001

    def concentration(self):
        return sum(self.solids.values())/max(1.e-8,sum(self.pan[k] for k in SOLUTE))

    def glaze(self):
        # Thickness and concentration drive the reflected highlights and tint.
        g=self.face_sauce.sum(axis=1)
        fraction=self.face_solids.sum(axis=1)/np.maximum(g,.0001)
        return np.clip((1.-np.exp(-.55*g))*(.42+fraction*1.25),0.,1.)

    def receive(self,name,mass):
        if name in SOLUTE:
            pool=sum(self.pan[k] for k in SOLUTE)
            self.sauce_C=(pool*self.sauce_C+mass*ROOM)/(pool+mass)
            self.solids[name]+=mass*SOLUTE[name]
        self.pan[name]+=mass


    def emit(self,name,point,floor):
        powder=name=='potato_starch'
        rate=4. if powder else 14.
        mass=min(self.remaining[name]-floor,rate*DT)
        if mass<=1e-8:return
        self.remaining[name]-=mass
        count=145 if powder else 12
        # Samples are clusters, each retaining its share of the metered dose.
        for _ in range(count):
            v=self.rng.normal(0,[.121,.104,.025] if powder else [.015,.016,.01])
            p=point+self.rng.normal(0,[.008,.006,.001] if powder else [.001,.001,.0007])
            self.drops.append([name,mass/count,p,v])

    def fall(self,pos,rot,seam):
        flying=[]
        self.flux=0.
        self.splash*=.64
        for name,mass,p,v in self.drops:
            p+=v*DT+[0.,0.,-4.905*DT*DT]
            v[2]-=9.81*DT
            inside=np.all(np.abs(pos[:,:2]-p[:2])<[SX/2,SY/2],axis=1)
            hit=np.flatnonzero(inside & (p[2]<=pos[:,2]+SZ/2+.0007))
            if len(hit):
                i=hit[0]
                self.adhered[name][i]+=mass
                if name in SOLUTE:
                    face=int(rot[i].as_matrix()[2,2]>0.)
                    self.face_sauce[i,face]+=mass
                    self.face_solids[i,face]+=mass*SOLUTE[name]
                self.flux+=mass/DT
                if name=='potato_starch':
                    xy=rot[i].inv().apply(p-pos[i])[:2]
                    top=SZ/2+(.00079 if seam[i] and abs(xy[0])<.023 else .00006)
                    self.specks[i].append([*xy,top+self.rng.uniform(.00006,.00053),self.rng.uniform(.00052,.00179)])
            elif np.linalg.norm(p[:2]-PAN[:2])<.096 and p[2]<=PAN[2]:
                self.receive(name,mass)
                self.flux+=mass/DT
                self.splash+=mass
                self.ring_xy=p[:2]-PAN[:2]
            elif (p[2]<=BOARD[2] and name=='potato_starch') or p[2]<.925:
                self.waste[name]+=mass
                if name=='potato_starch':
                    on_board=np.all(abs(p[:2]-BOARD[:2])<[.177,.109])
                    self.spill.append([p[0],p[1],(.944 if on_board else .9265)+.00023,self.rng.uniform(.00042,.00163)])
            else:flying.append([name,mass,p,v])
        self.drops=flying

    def heat(self, pos, angle, paper_contact, cheese_contact, microwave_on, burner, in_pan):
        bottom = (np.cos(angle)<0).astype(int)
        in_oven = (np.linalg.norm(pos[:,:2]-OVEN[:2],axis=1)<.104) & (abs(pos[:,2]-OVEN[2]-SZ/2)<.006)
        self.microwave = 600.*bool(microwave_on) if np.all(in_oven) else 0.
        self.watts = (1610. if self.preheat else 1040.)*bool(burner)
        absorbed = self.microwave*np.array([.23,.19,.21,.20])*in_oven
        drive = np.zeros_like(self.T)
        drive[:,0] += absorbed*.28
        drive[:,1] += absorbed*.49
        drive[:,2] += absorbed*.23
        # finite capacities for the two thin outer layers and the moist inner matrix
        for face in (0,2):
            q = .46*(self.T[:,1]-self.T[:,face])
            drive[:,face] += q-.066*(self.T[:,face]-ROOM)
            drive[:,1] -= q
        q = .83*(self.T[:,1]-self.T[:,3])*cheese_contact
        drive[:,3] += q-.034*(self.T[:,3]-ROOM)
        drive[:,1] -= q
        contact = 1.38*(self.pan_C-self.T[np.arange(4),2*bottom])*in_pan
        drive[np.arange(4),2*bottom] += contact
        evap = np.minimum(self.water/DT,np.maximum(self.T[:,[0,2]].max(axis=1)-75.,0.)*.00027)
        self.vapour_g += evap.sum()*DT
        wet = np.minimum(self.water/DT-evap, paper_contact*(.005+.0011*np.maximum(self.T[:,1]-32.,0.)))
        self.water -= (wet+evap)*DT
        self.paper_g += wet.sum()*DT
        self.paper_C += DT*(.042*float(paper_contact)*(self.T[:,0].mean()-self.paper_C) -.013*(self.paper_C-ROOM))
        drive[np.arange(4),2*bottom] -= evap*2257
        capacity=np.array([31.,217.,31.,29.])*np.ones_like(self.T)
        capacity[:,:3]*=self.tofu_kg()[:,None]/.075
        self.T += drive*DT/capacity
        self.melt += DT*(np.clip((self.T[:,3]-43.)/16,0.,1.)-self.melt)/7
        self.brown[np.arange(4),bottom] += DT*(1-self.brown[np.arange(4),bottom])*np.maximum(self.T[np.arange(4),2*bottom]-104,0)*.00055*in_pan
        # Well mixed pan reduction. Heat the arriving liquid first. Consume
        # latent heat only after reaching the concentration-dependent boil.
        aqueous=sum(self.pan[k] for k in SOLUTE)
        water=max(0.,aqueous-sum(self.solids.values()))
        heat=0.
        self.boil_rate=0.
        if aqueous>1.e-7:
            boiling=96.+11.*self.concentration()
            heat=min(11.,12.*aqueous)*(self.pan_C-self.sauce_C)
            sensible=3.6*aqueous*max(0.,boiling-self.sauce_C)
            loss=min(water,max(0.,heat*DT-sensible)/2200.)
            self.boil_rate=loss/DT
            self.sauce_C+=(heat*DT-loss*2200.)/(3.6*aqueous)
            for k in SOLUTE:
                dm=loss*max(0.,self.pan[k]-self.solids[k])/max(1.e-8,water)
                self.pan[k]-=dm
                self.volatile[k]+=dm
        rows=np.arange(4)
        for name in LIQUID:
            # Carry both dissolved and volatile material onto the actual
            # contacting face. Gelled starch binds the concentrated film.
            oil=name=='vegetable_oil'
            k=.00072 if oil else .0048+.0028*self.gel
            uptake=np.minimum(self.pan[name]*k*DT,.006)*in_pan
            if not oil:
                deposit=uptake*self.solids[name]/max(1.e-8,self.pan[name])
                self.solids[name]-=deposit.sum()
                self.face_sauce[rows,bottom]+=uptake
                self.face_solids[rows,bottom]+=deposit
            self.pan[name]-=uptake.sum()
            self.adhered[name]+=uptake
        self.wet_age+=DT
        self.wet_age[in_pan]=0.
        self.pan_foot[in_pan,:2]=pos[in_pan,:2]
        # Excess mobile glaze wets the ceramic by contact at the base.
        contact_plate=(np.linalg.norm(pos[:,:2]-PLATE[:2],axis=1)<.095)&(abs(pos[:,2]-PLATE[2]-SZ/2)<.00065)
        available=self.face_sauce[rows,bottom]
        drainage=np.minimum(available,np.maximum(0.,available-.64)*.072*DT)*contact_plate
        initial=(drainage>0)&(self.plate_film==0)
        self.foot[initial,:2]=pos[initial,:2]
        removed=drainage/np.maximum(1.e-8,available)
        self.face_sauce[rows,bottom]-=drainage
        self.face_solids[rows,bottom]*=1.-removed
        retained=sum(self.adhered[k] for k in SOLUTE)
        for k in SOLUTE:
            flow=drainage*self.adhered[k]/np.maximum(1.e-8,retained)
            self.adhered[k]-=flow
            self.plate_stock[k]+=flow
        self.tray_C=(self.tray_C*self.plate_film+drainage*self.T[:,0])/np.maximum(1.e-9,self.plate_film+drainage)
        self.tray_C=np.maximum(ROOM,self.tray_C-.12*DT*(self.tray_C-ROOM))
        self.plate_film+=drainage
        self.pan_C += DT*(self.watts*.71-3.62*(self.pan_C-ROOM)-contact.sum()-heat)/538
        self.hiss = float((evap*in_pan).sum()+self.boil_rate)
        self.gel+=DT*(1.-self.gel)*np.maximum(self.T[:,2]-54.,0.)*.0045*(self.adhered['potato_starch']>0)
        # Film front expands under incoming volume and follows retreat by uptake.
        volume=sum(self.pan[k]/rho for k,rho in zip(LIQUID,(.92,.99,1.12,1.16)))*1.e-6
        self.pool_volume=volume
        self.wet_front+=(min(.092,math.sqrt(volume/(math.pi*.00049)))-self.wet_front)*.16

    def ledger(self):
        return {k:dict(issued_g=ISSUE[k], source_g=self.remaining[k], pan_g=self.pan.get(k,0.),
                       on_portions_g=self.adhered[k].tolist(),
                       on_plate_g=self.plate_stock.get(k,np.zeros(4)).tolist(), off_target_g=self.waste[k],
                       airborne_g=sum(d[1] for d in self.drops if d[0]==k), vapour_g=self.volatile[k]) for k in ISSUE}


def sheet_profile(y, half_width, height, angle):
    """Trace a constant-length strip about a rectangular obstacle, with a moving fold front."""
    reach = np.abs(y)
    q = np.minimum(angle,math.pi/2)
    r = max(0.,angle-math.pi/2)
    climb = np.minimum(np.maximum(0.,reach-half_width),height)
    tail = np.maximum(0.,reach-half_width-height)
    side = np.minimum(reach,half_width) + climb*np.cos(q) + tail*np.cos(q+r)
    z = climb*np.sin(q) + tail*np.sin(q+r)
    return np.sign(y)*side,z
