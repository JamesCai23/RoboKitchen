"""Immutable tissue coordinates only. No poses, heat, cut status, or treatment here."""
from .surfaces import *
from functools import cache

def rows(*args):
    return np.ascontiguousarray(xyz_many(*args).reshape(-1,len(args)),dtype='d')

def xyz_many(*a):
    return np.stack(np.broadcast_arrays(*a),-1)

def skin_fields(i,x,t,side):
    j=i//2
    angle=t if side>0 else pi-t
    v=(angle+(i%2)*pi)/(2*pi)
    seed=197+71*j
    pigment=noise(x,v,seed,6,26,True)
    fleck=noise(x,v,seed+1,47,57,True)
    pools=noise(x,v,seed+2,13,11,True)
    ridge=noise(x,v,seed+3,21,37,True)
    neck=clip(1-4.85*x+.18*pigment+.045*fleck)
    wax=lerp([.009,.0035,.017],[.039,.009,.063],clip(.42+.39*pigment+.18*pools+.063*fleck))
    rgb=lerp(wax,[.31,.029,.183],neck**1.45)
    rgb=lerp(rgb,[.75,.53,.346],clip((neck-.78)*4.1)**1.6)
    trail=clip(.24+.31*pools+.21*ridge+.19*fleck)
    fold=np.sin(angle*(24+2*j)+12*x+4*pools+1.41*np.sin(23*x+j))
    stress=.43+.59*clip(.5+pools+.35*pigment)
    scale=clip(abs(np.sin(t)-sin(.422))*13)*clip((x-.10)*11)*np.sin(t)*profile(j,x)/R[i]
    return rows(x,profile(j,x),side*np.cos(t),np.sin(t),scale*(.00011*pigment+.000041*fleck+.000095*pools),
        scale*stress*(.00061*fold+.00047*ridge+.00016*fleck),scale*.00012*trail,trail,
        1+.082*fleck+.064*ridge,*np.moveaxis(rgb,-1,0))

@cache
def basis(i):
    j=i//2
    f={}
    for upper in [0,1]:
        x,v=grid(119,89 if upper else 25)
        t=.422+(pi-.844)*v if upper else .422*v
        for side in ([1] if upper else [-1,1]):
            f[f'skin{i}_{upper}_{int(side>0)}']=skin_fields(i,x,t,side)
    dr=np.random.default_rng(2195+i)
    xx=dr.uniform(.069,.903,103)
    theta=dr.uniform(.54,pi-.54,len(xx))
    f['centers']=skin_fields(i,xx,theta,1)
    size=(.00014+.00077*dr.random(len(xx))**2)
    u,v=grid(6,10);v*=2*pi
    dx=size[:,None,None]*np.sin(u*pi)*np.cos(v)*dr.uniform(1.15,2.8,(len(xx),1,1))
    across=size[:,None,None]*np.sin(u*pi)*np.sin(v)
    h=size[:,None,None]*(.43*np.cos(u*pi)-.036)
    t=theta[:,None,None]
    f['dew%d'%i]=rows(dx,h*np.cos(t)-across*np.sin(t),h*np.sin(t)+across*np.cos(t))
    x,v=grid(161,83);yy=v*2-1
    wave=noise(x,v,61+j,9,7)+.32*noise(x,v,60+j,29,24)
    pores=noise(x,v,70+j,73,48)
    blotch=noise(x,v,95+j,17,12)
    longitudinal=noise(x,v,431+i,9,55)
    pits=noise(x,v,415+i,107,73)
    browning=noise(x,v,102+i,7,6)+.36*blotch+.19*pores
    shine=clip(.49+.31*wave+.32*pores+.31*browning)
    runnels=noise(x,v,257+i,6,16)+.43*wave+.54*browning
    flesh=lerp([.931,.887,.559],[.48,.607,.173],abs(yy)**4)
    f[f'face{i}']=rows(x,profile(j,x)*yy,1-yy**2,.000043*pores+.000059*wave,
        .00037*blotch+.00034*wave+.00017*longitudinal+.000053*pits+.00040*np.sin(24*x+i+3*wave),
        shine,runnels,1.05+1.1*np.sin(x*pi)**2-.58*yy**2+.78*browning+.34*longitudinal+.27*pits,
        .44*blotch+.17*pits,.28+.52*shine+.22*longitudinal,clip((abs(yy)-.79)*4.73)*(.62+.18*blotch),
        1+.075*pores+.058*wave+.05*pits,*np.moveaxis(flesh,-1,0))
    rg=np.random.default_rng(916+j);sx=rg.uniform(.25,.91,57)
    sy=(-1)**i*rg.choice([-1,1],57)*(.32+.17*np.sin(sx*13+j)+rg.normal(0,.08,57))
    f['seed_centers']=rows(sx,profile(j,sx)*sy,(sx*160).astype(int)*83+((sy+1)*41).astype(int))
    f[f'seeds{i}']=beads(np.zeros((57,3)),[.00085,.00042,.00017]).reshape(-1,3)
    rng=np.random.default_rng(473+i)
    t,v=grid(44,21);a=profile(j,0)*v
    f[f'collar{i}']=rows(t*0,a*np.cos(pi*t),a*np.sin(pi*t),.9+rng.random(t.shape)*.15)
    for k in [0,1]:
        x,v=grid(43,32);x=.50+.50*x;a=profile(j,x)
        f[f'pocket{i}_{k}']=rows(x,a*(v*2-1)*cos(.422),a*sin(.422)+k*.00003,.91+rng.random(x.shape)*.17)
    x=rng.uniform(.539,.922,129);v=rng.uniform(-.87,.87,129);a=profile(j,x)
    f['dust_centers']=rows(x,a*v*cos(.422),a*sin(.422)+.00021)
    f[f'flour{i}']=beads(np.zeros((129,3)),[.00085,.00086,.00039],6).reshape(-1,3)
    t,ang,seed,rad,x,y,z,curl,k,fat,a,h,turn=mince(i)
    muscle=lerp([.425,.067,.065],[.89,.285,.21],clip(.47+.37*h+.24*curl+.11*k))
    raw=lerp(muscle,[.98,.789,.66],fat**1.45)
    cooked=lerp([.552,.269,.146],[.818,.534,.31],fat)
    f[f'pork{i}']=rows(x,y,z,.0015*k+.003*a*curl,.0033*np.sin(11*t+seed)+.0018*k+.002*h,
        .0019*curl+.0011*k,-rad*np.cos(ang)*np.sin(turn),rad*np.cos(ang)*np.cos(turn),rad*np.sin(ang),
        clip(.58+.31*curl+.28*a),clip(.36+.26*k+.22*curl+.24*h),.98+.055*np.sin(5*ang+2*t+k)+.055*k,
        *np.moveaxis(raw,-1,0),*np.moveaxis(cooked,-1,0))
    u,theta,wav,pore,lump,grain,crack=clot(i)
    lean=lerp([.56,.122,.102],[.957,.414,.321],clip(.41+.43*wav+.18*pore+.18*lump))
    lean=lerp(lean,[.951,.736,.522],clip((pore+grain-.98)*1.23))
    curd=lerp([.35,.118,.046],[.87,.548,.311],clip(grain+.16*wav+.19*pore))
    rough=.065*wav+.043*pore+.119*lump+.135*(grain-.5)+.053*np.cos(3*theta+1.6*i)
    f[f'matrix{i}']=rows(u-.5,lump,.0013*np.sin(theta+2*i),np.minimum(1,(u*(1-u)*8.7)**.44),
        1+rough,crack,np.cos(theta),np.sin(theta),wav,clip(.46-.42*lump+.27*pore+.34*crack+.31*grain),
        1+.11*pore+.065*wav,clip(.28+.28*lump+.20*crack+.18*pore),*np.moveaxis(lean,-1,0),*np.moveaxis(curd,-1,0))
    return f
