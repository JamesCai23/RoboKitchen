"""Finite-volume tissue and two finite reservoirs. Quantities in g, J, K and s."""
import math
import numpy as np
from .spec import MASSES, HEIGHT, HOT, COLD, DOSES, DENSITY, MIX, PLATE

class Tissue:
    def __init__(self):
        self.mass = np.repeat(MASSES/2,2)
        # Symmetric through-thickness slab, rim band occupies the outer control volume.
        self.width = np.repeat(HEIGHT/4,2)/6
        self.T = np.full((12,6),8.)
        self.set = np.zeros_like(self.T)
        self.hot_g, self.cold_g = 1000., 1100.
        self.hot, self.cold = 21., 5.
        self.immersion = np.zeros(12)
        self.quench = np.zeros(12)
        self.film = np.zeros(12)
        self.film_source = np.zeros(12,dtype=int)
        self.vapour = 0.
        self.drained = 0.
        self.denatured_loss = np.zeros(12)
        self.evap_rate = 0.
        self.heat_W = 0.
        self.cover = np.zeros((2,12))
        self.peak = self.T.copy()

    def advance(self, pos, dt, watts):
        # Half thickness is measured from each slice centre to either exposed face.
        half = self.width * 6
        areas = self.mass / (1.055e6 * half)
        for b,(ref,r,mw) in enumerate([(HOT,.1,self.hot_g),(COLD,.103,self.cold_g)]):
            depth = mw/1e6/(math.pi*r*r)
            inside = np.linalg.norm(pos[:,:2]-ref[:2],axis=1) < r-.004
            self.cover[b] = inside*np.clip((ref[2]+depth-pos[:,2]+half)/(2*half),0,1)
        hot,cold = self.cover
        self.immersion += dt*(hot>.5)
        self.quench += dt*(cold>.5)
        old = self.T.copy()
        # A two-sided contact area and a calibrated water-side heat-transfer coefficient.
        gh, gc = areas*920*hot, areas*730*cold
        ga = areas*10*(1-np.maximum(hot,cold))
        flux_h = gh*(self.hot-old[:,0])
        flux_c = gc*(self.cold-old[:,0])
        flux = np.zeros_like(old)
        flux[:,0] = flux_h+flux_c+ga*(21-old[:,0])
        face_flux = .48*areas[:,None]/self.width[:,None]*(old[:,:-1]-old[:,1:])
        flux[:,:-1] -= face_flux
        flux[:,1:] += face_flux
        self.T += dt*flux/(self.mass[:,None]*3.56/6)
        self.peak = np.maximum(self.peak,self.T)
        self.set += (1-self.set)*(-np.expm1(-dt*.035*np.exp(np.clip((self.T-60)/6,-16,6))))
        target_loss = self.mass * .055 * self.set.mean(axis=1)
        delta_loss = target_loss-self.denatured_loss
        self.denatured_loss = target_loss
        self.hot_g += np.dot(delta_loss,hot)
        self.cold_g += np.dot(delta_loss,cold)
        self.drained += np.dot(delta_loss,1-np.maximum(hot,cold))
        self.heat_W = watts
        energy = (watts - 1.7*(self.hot-21) - flux_h.sum())*dt
        # The enamelled vessel contributes 0.44 kJ/K to the thermal mass.
        capacity = self.hot_g*4.18 + 443
        self.hot += energy/capacity
        excess = max(0.,self.hot-100)*capacity
        self.evap_rate = excess/(2257*dt)
        self.hot = min(100.,self.hot)
        self.vapour += excess/2257
        self.hot_g -= excess/2257
        self.cold += (1.1*(21-self.cold)-flux_c.sum())*dt/(4.18*self.cold_g)
        wet = np.maximum(hot,cold)
        gain = np.maximum(0,.23-self.film)*wet*(-np.expm1(-dt*6))
        loss = self.film*(1-wet)*(-np.expm1(-dt*.65))
        self.film += gain-loss
        self.hot_g -= np.dot(gain,hot/(wet+1e-15))
        self.cold_g -= np.dot(gain,cold/(wet+1e-15))
        self.hot_g += np.dot(loss,hot)
        self.cold_g += np.dot(loss,cold)
        self.drained += np.dot(loss,1-wet)

class Dressing:
    """Lagrangian free streams, well-mixed bowls, surface-attached deposits."""
    def __init__(self):
        self.stock = np.array(list(DOSES.values()))
        self.bowl = np.zeros(6)
        self.spoon = np.zeros(6)
        self.spill = np.zeros(6)
        self.drops = []
        self.emissions = []
        self.tilts = {}
        self.landing = {}
        self.velocities = {}
        self.angular = {}
        self.deposits = []
        self.puddle = np.zeros(6)
        self.runoff = []
        self.t = 0.
        self.rotation=np.tile(np.eye(3),(36,1,1))
        self.on = {}
        self.mix = 0.
        self.shear_J = 0.
        self.flow = self.impact = 0.
        self.rng = np.random.default_rng(671)

    @property
    def level(self):
        return MIX[2]+.002+math.sqrt(max(0.,np.dot(self.bowl,1/DENSITY))/1e6/.27)

    def emit(self, name, origin, angle, rim, mass):
        # The cup and spoon hinge about world +Y. Carry the lip velocity
        # into the detached parcel, then integrate gravity independently.
        x,z=rim
        c,s=math.cos(angle),math.sin(angle)
        arm=np.array([x*c+z*s,0,z*c-x*s])
        p=origin+arm
        vel=self.velocities.get(name,0.)+self.angular.get(name,0.)*np.array([arm[2],0.,-arm[0]])
        vel+=np.array([.032*c,0.,-.055*s])
        self.drops.append([p.copy(),vel.copy(),mass.copy()])
        self.emissions.append(dict(source=name,angle_rad=float(angle),lip_m=p.tolist(),
                                   velocity_m_s=vel.tolist(),mass_g=float(mass.sum())))

    def land(self,p,v,q,food,heights,names,rad,prev_z):
        # Project each crossing on the live local tangent plane. Drain excess
        # past the nearest free edge to lower surfaces, then onto the dish.
        from .geometry import shoulder
        from .spec import blade_profile,lamina_halfwidth
        zmax=prev_z+.002
        point=p[:2].copy()
        left=q.copy()
        hit=False
        for _ in range(len(names)):
            normal=self.rotation[:,:,2]
            top=food+heights[:,None]*normal
            z=top[:,2]-((point-top[:,:2])*normal[:,:2]).sum(1)/np.maximum(.1,normal[:,2])
            delta=np.column_stack((point-food[:,:2],z-food[:,2]))
            xy=np.einsum('ij,ijk->ik',delta,self.rotation)[:,:2]
            within=np.linalg.norm(xy,axis=1)<rad
            for i,(x,y) in enumerate(xy[12:]):
                a,l,w=blade_profile(i)
                t=(x*np.cos(a)+y*np.sin(a))/l+.43
                b=y*np.cos(a)-x*np.sin(a)-.002*np.sin(4*t+i)
                within[12+i]=0<t<1 and abs(b)<lamina_halfwidth(i,t,w)
            candidates=np.flatnonzero(within & (z<zmax) & (z>PLATE[2]) & (z>=p[2] if not hit else True))
            if not len(candidates):
                if not hit and p[2]>PLATE[2]:return False
                if np.linalg.norm(point-PLATE[:2])<.113:
                    self.puddle+=left
                    self.runoff.append((point-PLATE[:2],float(np.dot(left,1/DENSITY)),self.t))
                else:self.spill+=left
                break
            j=int(candidates[np.argmax(z[candidates])])
            key=names[j]
            vhit=v if not hit else np.array([0.,0.,-math.sqrt(19.62*(zmax-z[j]))])
            self.landing[key]=self.landing.get(key,np.zeros(3))+vhit*left.sum()*.001
            hit=True
            on=self.on.setdefault(key,np.zeros(6))
            # A sub-mm capillary film. Extra sauce cannot form a stack of lenses.
            cap=(.62 if j<12 else .32)
            take=left*min(1.,max(0.,cap-on.sum())/left.sum())
            if take.sum()>0:
                self.deposits.append((j,xy[j].copy(),float(np.dot(take,1/DENSITY)),take[5],self.t))
                on+=take
                left-=take
            if left.sum()<1e-10:break
            direction=xy[j]+.018*self.rotation[j,2,:2]*(-1)
            if np.linalg.norm(direction)<.0001:direction=np.array([.001,.0005])
            direction=direction/np.linalg.norm(direction)
            if j<12:
                hull=shoulder(j)
                rim=hull[np.argmax(hull@direction/np.linalg.norm(hull,axis=1))]
            else:
                a,l,w=blade_profile(j-12)
                rim=direction*.5/np.hypot(np.dot(direction,[np.cos(a),np.sin(a)])/l,np.dot(direction,[-np.sin(a),np.cos(a)])/w)
            point=top[j,:2]+self.rotation[j,:2,:2]@(rim+.0005*direction)
            zmax=z[j]-.001
        return True

    def step(self,dt,cups,angles,whisk,whisk_v,spoon,spoon_angle,food,rad,heights,names):
        self.t+=dt
        self.flow = self.impact = 0.
        self.emissions=[]
        self.landing={}
        for i,(p,a) in enumerate(zip(cups,angles)):
            # Tilt at the rim mobilizes liquids, paste and granular bulk at different angles.
            fraction=self.stock[i]/list(DOSES.values())[i]
            threshold=[.33,.31,.58,.82,.66,.69][i]
            head = max(0.,math.sin(a)-threshold-(.91-threshold)*(1.-fraction)**2)
            amount = min(self.stock[i],dt*head*[32,36,28,8,4,2][i])
            if amount>0:
                q = np.zeros(6); q[i]=amount
                self.stock[i]-=amount
                self.emit(list(DOSES)[i],p,a,(.023,.026),q)
                self.flow += float(amount/dt)
        if np.linalg.norm(whisk[:2]-MIX[:2])<.050 and MIX[2] < whisk[2] < self.level+.007:
            power = .18*np.linalg.norm(whisk_v[:2])**2
            self.shear_J += power*dt
            self.mix += (1-self.mix)*(-np.expm1(-power*dt/.007))
        lip_z=spoon[2]+.009*math.cos(spoon_angle)-.026*math.sin(spoon_angle)
        if (np.linalg.norm(spoon[:2]-MIX[:2])<.034 and
                MIX[2] < lip_z < self.level and abs(spoon_angle)<.24):
            take = min(self.bowl.sum(),max(0,8.-self.spoon.sum()),22*dt)
            q = self.bowl.copy() if take>=self.bowl.sum() else self.bowl/self.bowl.sum()*take
            self.spoon += q
            self.bowl -= q
        drip = min(self.spoon.sum(),max(0,math.sin(spoon_angle)-.24)*13*dt)
        if drip>0:
            q = self.spoon.copy() if drip>=self.spoon.sum() else self.spoon/self.spoon.sum()*drip
            self.emit('spoon',spoon,spoon_angle,(.026,.009),q)
            self.spoon -= q
            self.flow += float(drip/dt)
        flying = []
        for p,v,q in self.drops:
            prev_z = p[2]
            p += v*dt
            p[2] -= .5*9.81*dt**2
            v[2] -= 9.81*dt
            if np.linalg.norm(p[:2]-MIX[:2])<.058 and p[2]<=self.level:
                self.bowl += q
            elif not self.land(p,v,q,food,heights,names,rad,prev_z):
                flying.append([p,v,q])
                continue
            self.impact += float(q.sum()*abs(v[2])/dt)
        self.drops = flying
