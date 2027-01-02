"""Metre-scale food and utensil surfaces, sampled in their material coordinates."""
import numpy as np
import plating

TAU = 2 * np.pi


class Surface:
    def __init__(self):
        self.points, self.faces, self.colors = [], [], []

    def patch(self, xyz, rgb, closed=True, reverse=False):
        p = np.asarray(xyz)
        n, m = p.shape[:2]
        i = len(self.points)
        self.points.extend(p.reshape(-1, 3).tolist())
        self.colors.extend(np.broadcast_to(rgb, p.shape).reshape(-1, 3).clip(.001, 1).tolist())
        for a in range(n - 1):
            for b in range(m if closed else m - 1):
                c = (b + 1) % m
                quad=(i+a*m+b, i+a*m+c, i+(a+1)*m+c, i+(a+1)*m+b)
                self.faces.append(quad[::-1] if reverse else quad)

    def tube(self, line, width, rgb, sides=7, flat=1.0):
        line = np.asarray(line)
        tan = np.gradient(line, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1)[:, None], 1e-10)
        ref = np.eye(3)[np.argmin(np.abs(tan).mean(axis=0))]
        u = np.cross(tan, ref)
        u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-10)
        v = np.cross(tan, u)
        a = np.arange(sides)*TAU/sides
        radius = np.broadcast_to(width, (len(line),))[:, None, None]
        self.patch(line[:, None]+radius*(u[:, None]*np.cos(a)[None,:,None]+flat*v[:, None]*np.sin(a)[None,:,None]), rgb)

    def rings(self, r, z, rgb, n=72, scallop=0):
        a = np.arange(n)*TAU/n
        r = np.asarray(r)[:, None]*(1+scallop*np.cos(15*a))
        z = np.broadcast_to(np.asarray(z)[:, None], r.shape)
        self.patch(np.stack((r*np.cos(a), r*np.sin(a), z), -1), rgb)


def smooth_normals(points, faces):
    # The two diagonals give the area-weighted sum of the triangle normals.
    # Charts have disjoint indices so cut edges stay sharp.
    if (points.dtype==np.float32 and faces.dtype==np.int32 and
            points.flags.c_contiguous and faces.flags.c_contiguous and
            points.shape[1]==3 and faces.shape[1]==4):
        from grains import library
        out=np.zeros_like(points)
        library().mesh_normals(points.ctypes.data,faces.ctypes.data,len(points),len(faces),out.ctypes.data)
        return out
    a,b,c,d=faces.T
    cross=np.cross(points[c]-points[a],points[d]-points[b])
    normals=np.zeros_like(points)
    for idx in (a,b,c,d):
        for i in range(3):
            normals[:,i]+=np.bincount(idx,weights=cross[:,i],minlength=len(points))
    lens=np.linalg.norm(normals,axis=1)
    normals[lens<1.e-14]=(0.,0.,1.)
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1.e-14)
    return np.ascontiguousarray(normals,dtype='f')


def ellipsoid(s, center, axes, color, rng, rough=.035, n=32):
    a, b = np.meshgrid(np.arange(n)*TAU/n, np.linspace(-1.55,1.55,17))
    uneven = 1 + rough*(np.sin(3*a+2*b)+.6*np.cos(5*a-4*b))
    p = np.stack((np.cos(a)*np.cos(b), np.sin(a)*np.cos(b),np.sin(b)), -1)
    s.patch(center+p*np.asarray(axes)*uneven[...,None], np.asarray(color)*(1+rng.normal(0,.065,(*a.shape,1))))


def leaf(s, length, width, pivot, angle, color, herb=False):
    t,v=np.meshgrid(np.linspace(0,1,28),np.linspace(-1,1,13),indexing='ij')
    lobes=(.68+.32*np.cos(6*np.pi*t)) if herb else (1+.055*np.sin(13*np.pi*t))
    w=width*(np.sin(np.pi*t)**.64)*lobes
    x=length*(t-.4)
    y=w*v+.06*length*np.sin(2*np.pi*t)
    z=.14*length*np.sin(1.35*np.pi*t)+.19*w*v*v+.055*w*np.sin(4*np.pi*t+3*v)
    cs,sn=np.cos(angle),np.sin(angle)
    p=np.stack((cs*x-sn*y,sn*x+cs*y,z),-1)+pivot
    vein=np.exp(-np.abs(v)*14)+.17*np.exp(-10*np.abs(np.sin(5*np.pi*t-2*np.abs(v))))
    shade=.8+.16*np.sin(np.pi*t)+.06*np.cos(8*t+3*v)
    c=np.asarray(color)*shade[...,None]+vein[...,None]*np.array([.14,.18,.046])
    s.patch(p,c,False,reverse=True)
    s.tube(p[:,6],(.00055 if herb else .0038)*(1.05-t[:,0])+.00012,[.35,.49,.14],7)


def food(kind, seed, grams=None):
    rng=np.random.default_rng(seed)
    s=Surface()
    if kind=='firm_tofu':
        # Six curved face charts. Pores indent the surface as well as darkening it.
        h=rng.uniform(.0095,.011,3)
        for k in range(3):
            for sign in (-1,1):
                u,v=np.meshgrid(np.linspace(-1,1,19),np.linspace(-1,1,19))
                p=np.zeros((*u.shape,3)); p[...,k]=sign
                p[...,(k+1)%3]=u; p[...,(k+2)%3]=v
                norm=np.linalg.norm(p,axis=-1,keepdims=True)
                p=.81*p+.19*p/norm
                pores=np.zeros_like(u)
                for i in range(20):
                    x,y=rng.uniform(-1,1,2)
                    pores+=np.exp(-((u-x)**2+(v-y)**2)/rng.uniform(.001,.011))
                p[...,k]-=sign*(.035*pores+.012*np.cos(7*u+3*v)*np.sin(6*v))
                c=np.array([.89,.77,.53])*(1-.23*pores[...,None])*rng.normal(1,.022,(*u.shape,1))
                s.patch(p*h,c,False,reverse=sign<0)
    elif kind=='dried_shiitake':
        a,b=np.meshgrid(np.arange(96)*TAU/96,np.linspace(0,1,25))
        phase=rng.uniform(0,TAU); r0=rng.uniform(.017,.022)
        flutes=(np.cos(9*a+phase+2*b)+.6*np.cos(15*a-5*b))
        r=r0*(.015+.985*b)*(1+.043*np.sin(3*a+phase)+.035*b*flutes)
        z=.005+.011*(1-b*b)-.0023*b**4+.0018*b*flutes
        crack=np.exp(-8*np.abs(np.sin(4*a+6*b+.7*np.sin(8*b))))*b
        c=(np.array([.245,.112,.048])*(.82+.16*flutes[...,None])+crack[...,None]*[.28,.20,.12])
        s.patch(np.stack((r*np.cos(a),r*np.sin(a),z),-1),c,reverse=True)
        a,b=np.meshgrid(np.arange(224)*TAU/224,np.linspace(0,1,10))
        rib=(.5+.5*np.cos(56*a+phase+.65*b))**3
        r=r0*(.15+.85*b)*(1+.045*np.sin(3*a+phase))
        z=.005-.004*(1-b)-.0026*rib+.0016*b*(np.cos(9*a+phase+2)+.6*np.cos(15*a-5))
        s.patch(np.stack((r*np.cos(a),r*np.sin(a),z),-1),np.array([.61,.43,.25])*(.65+.35*rib[...,None]))
        t=np.linspace(0,1,12)
        s.tube(np.stack((.0025*t,.0008*t,-.008+.014*t),-1),.0029+.0008*np.cos(4*t),[.43,.28,.15],19)
    elif kind=='ramen':
        plating.strands(s,rng)
    elif kind=='pak_choi':
        plating.choi(s,rng)
    elif kind=='chopped_coriander':
        for j in range(8):
            a=rng.uniform(0,TAU)
            leaf(s,rng.uniform(.019,.028),.009,rng.uniform([-.012,-.012,-.004],[.012,.012,.004]),a,[.036,.32,.032],True)
    elif kind.startswith('onion'):
        for j in range(9):
            r=rng.uniform(.0028,.0048); c=[.57,.69,.38] if kind.endswith('white') else [.24,.53,.068] if j%3 else [.46,.68,.17]
            piece=Surface()
            piece.rings([r,r,r*.75,r*.75,r],[-.0019,.0024,.0024,-.0019,-.0019],c,20)
            off=rng.uniform([-.013,-.011,-.002],[.013,.011,.002])
            start=len(s.points); s.points.extend((np.asarray(piece.points)+off).tolist());s.colors.extend(piece.colors);s.faces.extend(tuple(i+start for i in f) for f in piece.faces)
    elif kind in ('carrot','ginger_stick','beansprouts'):
        plating.garnish(s,kind,rng,grams)
    elif kind=='crushed_peanuts':
        for j in range(29):ellipsoid(s,rng.uniform([-.021,-.016,-.002],[.021,.016,.002]),rng.uniform(.0014,.0038,3),rng.choice([[.58,.37,.14],[.76,.53,.25],[.37,.17,.045]]),rng,.13,10)
    else:
        ginger=kind=='ginger'
        ellipsoid(s,np.zeros(3),[.014,.009,.004] if ginger else [.012,.007,.006],[.69,.48,.22] if ginger else [.80,.70,.48],rng,.1)
    plating.relax_garnish(s,kind,rng)
    return s


def vessel(r,h,kind,name=None):
    s=Surface()
    bowl=kind in ('porcelain','ladle')
    foot=r*(.46 if bowl else .89)
    color={'enamel':[.46,.014,.012],'iron':[.042,.039,.036],'porcelain':[.84,.8,.71],'steel':[.53,.54,.54],'ladle':[.45,.46,.45],'cup':[.67,.72,.65],'waste':[.22,.28,.25]}[kind]
    from stations import profile
    if profile(name):
        a,b,z0,z1=profile(name)
        gauge=.0012 if kind=='ladle' else .003
        flutes=.017 if kind=='porcelain' else 0.
        interior=[.85,.74,.55] if kind=='enamel' else color
        s.rings([.0001,a-.002,a,a+gauge,b+gauge,b+gauge,b+.5*gauge,b],
                [0,0,.0002,.001,z1-.001,z1,z1+gauge*.28,z1],color,96,flutes)
        if kind=='porcelain':
            # Resolve the stock's attenuation down the inside of the wall.
            s.rings([*np.linspace(b,a+.001,32),a-.001,.0001],
                    [*np.linspace(z1,z0+.001,32),z0,z0],interior,96,flutes)
        else:s.rings([b,a+.001,a-.001,.0001],[z1,z0+.001,z0,z0],interior,96,flutes)
        if kind=='ladle':
            s.tube([[-r,0,h-.002],[-r,0,h+.012],[-r,0,h+.11],[-r,0,h+.18]],
                   [.005,.0047,.004,.005],color,16,.8)
            s.tube([[-r,0,h+.11],[-r,0,h+.114],[-r,0,h+.17],[-r,0,h+.18],[-r,0,h+.182]],
                   [.004,.007,.008,.007,.0002],[.14,.074,.039],20,.82)
            return s
        if kind=='porcelain':return s
    prof=np.linspace(0,1,15)
    radii=foot+(r-foot)*(np.sin(prof*1.3)/np.sin(1.3))
    interior=[.85,.74,.55] if kind=='enamel' else color
    if not profile(name):
        s.rings([.0001,foot,*radii,r*1.009,r*.989],[0,0,*(h*prof),h+.001,h+.002],color,96,.022 if kind=='porcelain' else 0)
        s.rings([r*.989,*(radii[::-1]-.003),.0001],[h+.002,*(.003+(h-.003)*prof[::-1]),.003],interior,96,.022 if kind=='porcelain' else 0)
    if kind in ('enamel','steel'):
        for sign in [-1,1]:
            a=np.linspace(-np.pi/2,np.pi/2,29)
            s.tube(np.stack((sign*(r-.004+.036*np.cos(a)),.031*np.sin(a),.77*h+.007*np.cos(a)),1),.005,color,13)
    if kind in ('iron','ladle'):
        t=np.linspace(0,1,19)
        s.tube(np.stack((t*0,.88*r+t*(.18 if kind=='iron' else .12),h+.027*t),1),.006+.002*t,color,12,.53)
    return s


def screen(r):
    s=Surface()
    for axis in range(2):
        for y in np.arange(-r+.002,r,.0026):
            x=np.sqrt(r*r-y*y); t=np.linspace(-x,x,25)
            z=.003+.001*((t*t+y*y)/r**2)
            p=np.stack((t,t*0+y,z),1)
            s.tube(p[:,[1,0,2]] if axis else p,.00038,[.49,.49,.47],5)
    for a in np.arange(160)*TAU/160:
        line=np.array([[r*.91*np.cos(a),r*.91*np.sin(a),.003],[r*np.cos(a),r*np.sin(a),.029]])
        s.tube(line,.00043,[.54,.56,.55],5)
    s.rings([r*.98,r*1.015,r*.98],[.026,.029,.032],[.52,.52,.50])
    s.tube([[0,r,.03],[0,r+.09,.033],[0,r+.14,.037]],.0038,[.46,.47,.47],10)
    return s
