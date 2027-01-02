import numpy as np
from math import pi,sin,cos
from process import prep,board,oil,pepper,sugar,salt,paste,lens
from tissue import turn,roll,dims,seams
metal=[.605,.611,.605];china=[.86,.837,.762];handle=[.033,.045,.037]

def blades(o,s):
    if s.dicer is None:return
    j,k=s.dicer
    p=s.d['peel' if k<0 else 'cutter'].p
    dx,dy,h=dims[j]
    if k<0:
        # Spring steel paring loop, conforming to cross-section during feed.
        a=np.linspace(0,2*pi,61)
        x=(p[0]-prep[j+9,0])/dx
        if j==0:
            r=max(.15,1-4*x*x)**.5
            y=.034*r*np.cos(a);z=.0305+.0305*r*np.sin(a)
        else:
            r=.01562-.00755*np.clip(x+.5,0,1)+.00023*np.cos(121*x*dx)
            y=r*np.cos(a);z=r*(1+np.sin(a))
        o.tube(p+np.column_stack((a*0,y,np.maximum(z,.00082))),.00078,metal,16,21,'satin')
        o.tube([p+[0,0,max(z)],p+[0,0,.08],p+[-.015,0,.125]], [.001,.003,.008],handle,16,21,'iron')
        return
    for u in seams(j)[2-k][1:-1]:
        if k==0:
            edge=np.array([[0,-dy/2-.002,u],[0,dy/2+.002,u]])
            spine=[-.012,0,0];wall=[0,0,.00031]
        elif k==1:
            edge=np.array([[-dx/2-.002,u,0],[dx/2+.002,u,0]])
            spine=[0,0,h+.005];wall=[0,.00027,0]
        else:
            edge=np.array([[u,-dy/2-.002,0],[u,dy/2+.002,0]])
            spine=[0,0,h+.005];wall=[.00027,0,0]
        for sign in (1,-1):
            o.mesh(np.stack((edge,edge+np.array(spine)*.09+np.array(wall)*sign,edge+spine+np.array(wall)*sign)),
                   metal,8,21,'satin',p)
    if k==0:
        for y in (-dy*.5-.002,dy*.5+.002):
            o.tube([p+[-.009,y,.002],p+[-.009,y,h+.009]],.002,handle,8,21,'iron')
    for y in ([-.006,.006] if k==2 else [0.]):
        a=.014 if k!=2 else dx*.5
        o.tube([p+[-a,y,h+.007],p+[a,y,h+.007]],.003,handle,8,21,'iron')
    if k!=2:
        o.tube([p+[-.009,-dy*.5,h+.007],p+[-.009,dy*.5,h+.007]],.0032,handle,8,21,'iron')
    o.tube([p+[0,0,h+.007],p+[0,0,h+.045],p+[0,0,h+.064]], [.003,.01,.009],handle,8,21,'iron')

def doses(o,s,tip):
    for k,key in enumerate(('oil','oil2','sugar','salt')):
        d=s.d[key];M=tip(d.tilt);p=d.p
        spoon=k<2
        r,h=(.018,.0159) if spoon else (.015,.012)
        q=p-M@[r,0,h]
        c=metal if spoon else china;m='satin' if spoon else 'glaze'
        i=140+k
        o.turn(q,[(0,-.001),(r*.76,-.001),(r*.97,.0005),(r,.003),(r,h-.0006),(r+.0003,h),(r-.0006,h),(r-.0007,.003),(r-.0016,.0009),(0,.0009)],c,i,21,m,48,M)
        if spoon:
            o.tube(q+np.array([[-r,0,h-.002],[-.027,0,h],[-.036,0,h+.003],[-.091,0,h+.008],[-.115,0,h+.008],[-.119,0,h+.008]])@M.T,
                   [.003,.0022,.0026,.0038,.005,.001],metal,i,21,'satin')
        g=s.grams[key]
        if g>.00001:
            f=g/(13.65 if spoon else (.6 if key=='sugar' else .5))
            a=np.linspace(0,2*pi,49)[None,:];v=np.linspace(.0,1,12)[:,None]
            x=r*.942*np.cos(a)*v;y=r*.942*np.sin(a)*v
            # Moving contact line, capped below the rolled lip.
            z=.001+(.0146 if spoon else .0026)*f+min(1.4,np.tan(max(0,min(1.14,d.tilt))))*x
            z=np.clip(z,.001,h-.00012)
            if not spoon:z+=.00029*np.sin(1617*x)*np.cos(961*y)
            o.mesh(np.stack([x,y,z],-1),[.665,.442,.035] if spoon else china,100+(oil if spoon else (salt if k==3 else sugar)),21,'wet' if spoon else 'grain',q,M)
    d=s.d['paste'];p=d.p;M=tip(d.tilt)
    o.turn(p,[(.003,0),(.0044,.0003),(.0044,.009),(.012,.019),(.012,.023)],metal,144,21,'satin',32,M)
    a=np.linspace(0,2*pi,45)[None,:];v=np.linspace(0,1,20)[:,None]
    # Flatten the squeezed end according to actual extruded mass.
    f=1-.91/(1+np.exp(-(v-(s.grams['paste']/10.5)) * 19))
    z=.022+.086*v+0*a
    x=(.012+.003*(1-f))*np.cos(a);y=.012*np.sin(a)*f
    c=np.where(((v>.14)&(v<.26))|((v>.79)&(v<.83)),1.,0.)+a*0
    o.mesh(np.stack([x,y,z],-1),np.array([.50,.012,.006])+c[...,None]*[.28,.59,.31],144,21,'grain',p,M)
    o.tube(p+np.array([[-.015,0,.108],[.015,0,.108]])@M.T,.0016,metal,144,21,'satin')
    d=s.d['pepper'];p=d.p;M=tip(d.tilt)
    o.turn(p,[(.003,0),(.016,.001),(.018,.005),(.018,.012),(.014,.017),(.013,.036),(.017,.061),(.019,.071),(.017,.075),(0,.075)],[.15,.056,.014],145,21,'grain',42,M)
    o.turn(p,[(.003,.0005),(.017,.0005),(.018,.005),(.017,.006)],metal,145,21,'satin',42,M)
    o.oval(p+M@[0,0,.088],[.018,.018,.017],[.094,.032,.012],145,21,'grain',32,M)
    o.turn(p,[(.004,.103),(.004,.109),(0,.109)],metal,145,21,'satin',20,M)
    for a in np.arange(9)*2*pi/9:
        o.oval(p+M@turn(s.grind+a)@[.0176,0,.088],[.0009,.00086,.0056],[.42,.185,.05],145,21,'grain',8,M)
