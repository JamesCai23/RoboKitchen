"""Attached material coordinates in metres. No per-frame noise or appearance states."""
from math import pi
import numpy as np

SEED = 308269
RHO = 970.  # estimated fresh tissue density, kg/m³, excluding free water

def anatomy(self, food):
    rng = np.random.default_rng(SEED)
    self.rows, self.cols = 113, 79
    shape = (16,self.rows,self.cols)
    self.t = t = np.broadcast_to(np.linspace(0,1,self.rows)[None,:,None],shape)
    y = np.broadcast_to(np.linspace(-1,1,self.cols)[None,None,:],shape)
    u = abs(y)
    def draw(a,b):
        return rng.uniform(a,b,(16,1,1))
    def pair(a,b):
        return np.where(y<0,draw(a,b),draw(a,b))
    def gauss(x):
        return np.exp(-x*x)
    def smooth(x):
        x = x.clip(0,1)
        return x*x*(3-2*x)
    # Shoulder, asymmetry, rolled margins, irregular scallops and small bites.
    # The pale neck is narrow enough to remain attached to its own socket.
    mass = food.mass[:,None,None]
    self.length = draw(.068,.077) + (mass-.007)*2.0
    width = draw(.019,.023) + (mass-.007)*1.4
    phase = draw(0,2*pi)
    crown = np.sin(pi*t**draw(1.04,1.71)).clip(0,1)**draw(.40,.73)
    flare = smooth(t/.35)
    envelope = draw(.0036,.005)*(1-t)+.0016*t+width*crown
    asym = 1 + y*draw(-.11,.11)*np.sin(t*4+phase)
    warp = t + .021*np.sin(draw(8,16)*t+phase+1.2*y)
    edge = np.sin(pair(26,48)*warp+pair(0,6)+2*y)
    edge += .53*np.sin(pair(61,89)*warp+pair(0,6)+5*y)
    edge += .24*np.cos(pair(120,166)*t+pair(0,6)-6*y)
    scallop = 1 + u**3*(draw(.041,.081)*edge + .035*np.sin(13*t+phase))
    for _ in range(4):
        notch = gauss((t-pair(.23,.955))/pair(.009,.039))
        scallop -= notch*u**4*pair(.015,.178)
    self.side = y*envelope*asym*scallop
    self.skew = (draw(-.0055,.0055)*np.sin(pi*t)+draw(-.0045,.0045)*t*t
                 +.0013*t*np.sin(draw(6,11)*t+phase))
    self.tip = (self.length*t - draw(.001,.004)*t**4*y*y
                +.0006*t**4*np.sin(11*y+phase) + .00032*(1-t)**10*np.sin(17*y+phase))
    mid = self.primary = gauss(self.side/(draw(.0025,.0039)*(1-t)**1.4+.00065))
    # Independently spaced left/right veins. A curved secondary narrows
    # towards the margin. Its side branches begin on that same centreline.
    ribs = np.zeros(shape)
    fine = np.zeros(shape)
    pocket = np.zeros(shape)
    for sign in (-1,1):
        cols = slice(None,self.cols//2) if sign<0 else slice(self.cols//2,None)
        for i in range(16):
            a = (i,slice(None),cols)
            v,h = u[a],t[a]
            rand = rng.uniform
            count = rng.integers(5,9)
            starts = np.cumsum(rand(.65,1.36,count))
            starts = .018+starts/starts[-1]*rand(.73,.85)
            for b in starts:
                path = b + rand(.077,.184)*v + rand(-.046,.094)*v*v
                path += .012*np.sin(rand(3.,8.)*v+rand(0.,6.))*v
                d = h-path
                w = rand(.008,.016)*(1-.58*v)
                rib = gauss(d/w)*(1-v**3)*rand(.68,1.)
                ribs[a] = np.maximum(ribs[a],rib)
                pocket[a] += gauss((d-.038)/.038)*np.sin(rand(8.,16.)*v+rand(0,6))**2
                for j in range(4):
                    root = rand(.10,.31)+.155*j
                    f = (v-root)/rand(.23,.44)
                    fork = d - (-1)**j*(.04*f+.025*f*f)
                    line = gauss(fork/.0066)*smooth(f*6)*smooth((1-f)*2.8)
                    fine[a] = np.maximum(fine[a],line)
    # Local buckling between veins, opposing edge curl and a bent tip.
    crimp = np.sin(draw(41,67)*warp+9*y+phase)*np.sin(draw(11,22)*y-18*t+phase)
    cells = np.sin(draw(77,109)*t+5*crimp+phase)*np.sin(25*y+13*t+phase)
    ruffle = np.sin(draw(43,76)*warp+12*y+phase)+.46*np.sin(95*t-19*y+phase)
    self.arch = draw(.0012,.006)*np.sin(pi*t) + draw(-.005,.006)*t**4
    self.arch += draw(-.0038,.0038)*np.sin(t*5.7+phase)*t
    self.relief = (draw(.003,.008)*u**2 + draw(-.0048,.0048)*y*np.sin(4*t+phase)
                   + .0012*pocket + .00079*crimp + .00031*cells
                   + u**2.7*(.0024*ruffle+.00092*edge))*flare
    self.relief += .00056*ribs + .00014*fine + .001*mid*(1-t)
    self.profile = (.98-.70*u**6+.65*mid*(1-t)+.18*ribs+.05*fine)
    self.volume = mass/RHO
    # Pigment follows material cells. Pale tissue along the petiole grades
    # to dark outer folds, with two overlapping ranges of green.
    tier = draw(.0,1.)
    tier[8:] *= .68
    dark = np.array([.018,.105,.005])
    green = dark + tier[...,None]*[.097,.181,.013]
    base = np.array([.483,.624,.155])
    pigment = smooth(.04+draw(1.06,1.54)*t+.31*u+.11*np.sin(8*t+phase+2*y))
    pigment = (.92*pigment+.09*flare+.040*crimp+.027*edge*u).clip(0,1)[...,None]
    flesh = base*(1-pigment)+green*pigment
    vein = (mid*(.91-.61*t)+ribs*(.31-.164*t)+.084*fine+.076*u**12).clip(0,1)[...,None]
    cell = (.97+.055*crimp+.067*pocket+.044*cells+.057*np.cos(13*y+11*t+phase)
            +rng.normal(0.,.037,shape))[...,None]
    self.dry = ((flesh*(1-vein)+vein*[.703,.773,.388])*cell).clip(.003,.95)
    self.dry[:,0] = [.769,.740,.439]
    food.anatomy=self
    return rng

def surfaces(self,food,which=slice(None)):
    """Extrude the actual projected material cells along a common blade axis.
    Integrate both triangles per cell. Curvature changes neither mass nor ID.
    """
    t = self.t[which]
    a = food.angle[which,None,None]
    bend = food.fold[which,None,None]
    pitch = .76*bend
    co,si = np.cos(pitch),np.sin(pitch)
    x = self.tip[which]
    y = self.side[which]+self.skew[which]
    # Continuous cupping during release. No joined/detached shape switch.
    curl = np.clip((bend-.4)/.62,0,1)
    limit = .39*(.014+x*co)
    y = y + curl*(y/(1+(y/limit)**6)**(1/6)-y)
    h = self.arch[which] + self.relief[which]*(1.-.011*food.water[which,None,None])
    h += curl*(.005*np.sin(pi*t)-.002*t)
    # Estimate the volume for a unit thickness field on the two triangles
    # split along (00,11), then normalize for the unchanged per-leaf mass.
    profile = self.profile[which]
    def tri(o,p,q):
        area2 = ((x[p]-x[o])*(y[q]-y[o])-(x[q]-x[o])*(y[p]-y[o]))
        return np.sum(area2*(profile[o]+profile[p]+profile[q]),axis=(1,2),keepdims=True)/6
    i,j,k,l = np.s_[:,:-1,:-1],np.s_[:,1:,:-1],np.s_[:,1:,1:],np.s_[:,:-1,1:]
    scale = self.volume[which]/(tri(i,j,k)+tri(i,k,l))
    thickness = scale*profile
    if which == slice(None): self.thickness = thickness
    # The petiole sample sits 1 mm above its dry support, 1.5 mm above
    # the basket bed. Keep the arched underside tangent at that socket.
    foot = .001+.0005*food.in_basket[which,None,None]
    h -= h[:,0:1,self.cols//2:self.cols//2+1]
    h = np.maximum(h,-x*si/co)
    def project(height):
        reach = x*co-height*si
        z = x*si+height*co-foot
        return np.stack((reach*np.cos(a)-y*np.sin(a), reach*np.sin(a)+y*np.cos(a), z),axis=-1)+food.root[which,None,None,:]
    return project(h+thickness),project(h)
