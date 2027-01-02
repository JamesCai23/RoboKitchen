"""One metric root in material coordinates. All shared interfaces exist at reset."""
import numpy as np

CUTS = np.array([0, .155, .276, .393, .515, .635, .755, .856, 1.])
SLOPES = np.array([0, .25, -.18, .26, -.23, .19, -.16, .22, 0.])
BOARD = np.array([-.73,.143,.923])
N = 16

def point(u, a, rho):
    # A gently bent, off-centre root with thin tapered ends and asymmetric shoulders.
    taper = .035 + .965 * np.maximum(0, np.sin(np.pi*u))**.55
    ridge = 1 + .027*np.cos(3*a+4*u) + .018*np.sin(5*a-9*u)
    radius = .0396*taper*ridge*rho
    y = radius*np.sin(a)
    return np.array([.227*(u-.5) + np.interp(u,CUTS,SLOPES)*y,
                     .0038*np.sin(2*np.pi*u)+y,
                     .0036*np.sin(np.pi*(u-.22)) + radius*.94*np.cos(a)])

def grid(rows, cols, sample):
    pts=np.array([sample(i/(rows-1),j/(cols-1)) for i in range(rows) for j in range(cols)])
    ids=np.arange(rows*cols).reshape(rows,cols)
    faces=np.stack([ids[:-1,:-1],ids[1:,:-1],ids[1:,1:],ids[:-1,1:]],axis=-1).reshape(-1,4)
    return pts,faces

def generate():
    pieces=[]
    for j,(lo,hi) in enumerate(zip(CUTS[:-1],CUTS[1:])):
        for side in range(2):
            u=lambda x: lo+x*(hi-lo)
            a=lambda y: np.pi*(side+y)
            skin=grid(13,33,lambda x,y:point(u(x),a(y),1))
            faces=[grid(8,33,lambda r,y,t=t:point(t,a(y),r)) for t in (lo,hi)]
            # Both sides of a longitudinal cut interpolate the same radial field.
            faces.extend(grid(13,8,lambda x,r,theta=theta:point(u(x),theta,r))
                         for theta in [a(0),a(1)])
            surfaces=[skin,*faces]
            verts=np.concatenate([p for p,_ in surfaces])
            origin=verts.mean(0)
            volume=0.;moment=np.zeros(3)
            for pts,quads in surfaces:
                for tri in (quads[:,[0,1,2]],quads[:,[0,2,3]]):
                    a0,b,c=pts[tri].transpose(1,0,2)
                    v=np.abs(np.einsum('ij,ij->i',a0-origin,np.cross(b-origin,c-origin)))/6
                    volume+=v.sum()
                    moment+=((origin+a0+b+c)*v[:,None]/4).sum(0)
            pieces.append(dict(surfaces=surfaces,center=moment/volume,volume=volume))
    bottom=min(p[0][:,2].min() for o in pieces for p in o['surfaces'])
    scale=(.500/(1090*sum(p['volume'] for p in pieces)))**(1/3)
    for p in pieces:
        center=p['center'];p['mass']=1090*p['volume']*scale**3
        p['local']=[((points-center)*scale,faces) for points,faces in p.pop('surfaces')]
        p['start']=BOARD+(center-[0,0,bottom])*scale
        p['hull']=np.concatenate([v for v,_ in p['local']])
    return pieces,scale,BOARD[2]-bottom*scale

def albedo(points,skin):
    x,y,z=points.T
    mottles=(np.sin(960*x+33*np.sin(101*y))*np.cos(570*z+80*y)
             +.6*np.sin(460*y+220*z)*np.cos(285*x))*0.5
    if skin:
        freckles=(np.sin(1350*x+930*z)*np.sin(970*y-710*x)>.83)
        return np.clip(np.array([.195,.029,.056])*(1+.31*mottles[:,None])
                       +freckles[:,None]*[.065,.023,.011],0,1)
    grain=np.sin(850*np.hypot(y,z)+.45*np.sin(260*x))
    return np.clip(np.array([.90,.72,.39])*(1+(.055*mottles+.026*grain)[:,None]),0,1)
