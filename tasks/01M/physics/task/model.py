"""Common rigid dynamics and USD collision definitions. Geometry relative to body frames."""
import xml.etree.ElementTree as E
import numpy as np
import mujoco as mj
from scipy.spatial import ConvexHull
from .geometry import *
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ORIGINS=dict(Basin=D,Colander=C,Cup=U,Rails=np.zeros(3),Faucet=np.array([.731,.652,.910]),
             Tap=H,Basket=SEAT,Plug=SEAT+[0,0,MAT_Z],Water=D+[0,0,.032],Jet=J)
def quat(r):
    return np.roll(r.as_quat(),1)
def vec(a):
    return ' '.join('%.10g'%v for v in a)
def food_data(parts):
    out={}
    rng=np.random.default_rng(229)
    for i,name in enumerate(names):
        cap,stem=[np.concatenate([p.p for p in parts if p.body==name and p.label in labs]) for labs in
                  [('Skin','Veil','Lamellae'),('Joint','Stem','Base')]]
        # Density estimated from envelope and the nominal wet button. Monte Carlo quadrature for displacement.
        vox=[];vol=[];surfs=[]
        for v in [cap,stem]:
            hull=ConvexHull(v)
            V=v[hull.vertices]
            # Torn veil carries local pressure but encloses no additional
            # solid flesh. Keep the measured displacement quadrature separate.
            if not surfs:
                cuff=next(p.p for p in parts if p.body==name and p.label=='Cuff')
                external=np.vstack([V,cuff])
                V=external[ConvexHull(external).vertices]
            surfs.append(V)
            vol.append(hull.volume)
            pts=rng.uniform(v.min(0),v.max(0),(1800,3))
            inside=np.ones(len(pts),bool)
            for chunk in np.array_split(hull.equations,25):
                inside &= ((pts@chunk[:,:3].T+chunk[:,3])<=0).all(1)
            vox.append(pts[inside][:360 if len(vol)==1 else 44])
        # Stratified quadrature weights conserve volume, exclude stem above interface.
        vox[1]=vox[1][vox[1][:,2]<.0105]
        vol[1]*=.83
        weights=np.concatenate([np.full(len(v),b/len(v)) for v,b in zip(vox,vol)])
        points=np.vstack(vox)
        mass=sum(vol)*(491+22*sin(i*5))
        com=np.average(points,axis=0,weights=weights)
        rel=points-com
        inertia=np.average((rel**2).sum(1)[:,None]-rel**2,axis=0,weights=weights)*mass
        out[name]=dict(mass=mass,com=com,inertia=inertia,cap=surfs[0],stem=surfs[1],points=points,vol=weights)
    return out

def model(parts,dt=.0025):
    root=E.Element('mujoco',model='Rescue01M')
    E.SubElement(root,'compiler',angle='radian',inertiafromgeom='false')
    option=E.SubElement(root,'option',timestep=str(dt),integrator='implicitfast',iterations='20',cone='elliptic',impratio='4',tolerance='1e-9')
    default=E.SubElement(root,'default')
    E.SubElement(default,'geom',friction='.44 .001 .00035',condim='4',solref='.005 1',solimp='.96 .99 .0003',density='0')
    assets=E.SubElement(root,'asset')
    w=E.SubElement(root,'worldbody')
    data=food_data(parts)
    proxy=[]
    def geom(b,label,kind,pos,size,rot=None,vertices=None,**kw):
        a=dict(name=b.get('name','Ground')+'_'+label,type=kind,pos=vec(pos))
        if rot is not None:a.update(quat=vec(quat(rot)))
        if vertices is None:a.update(size=vec(size))
        else:
            E.SubElement(assets,'mesh',name=a['name'],vertex=vec(vertices.ravel()),maxhullvert='2000',inertia='shell')
            a.update(mesh=a['name'])
        E.SubElement(b,'geom',**a,**kw)
        proxy.append((b.get('name','Ground'),label,kind,pos,size,rot,vertices))
    def body(n,pos=None,q=None,mass=None,com=None,I=None):
        b=E.SubElement(w,'body',name=n,pos=vec(ORIGINS[n] if pos is None else pos))
        if q is not None:b.set('quat',vec(q))
        if mass is not None:
            E.SubElement(b,'freejoint')
            E.SubElement(b,'inertial',mass=str(mass),pos=vec(com),diaginertia=vec(I))
        return b
    def ring(b,label,r,z,th,hh,slope=0,n=24,**opts):
        for j in range(n):
            a=2*pi*j/n
            geom(b,label+str(j),'box',[r*cos(a),r*sin(a),z],[th,r*np.tan(pi/n),hh],
                 Rotation.from_euler('ZY',[a,slope]),**opts)
    b=body('Basin')
    for sign in [-1,1]:
        geom(b,'End'+str(sign),'box',[sign*.42,0,.09],[.0095,.28,.091])
        geom(b,'Side'+str(sign),'box',[0,.282*sign-.00525,.09],[.41,.00975,.091])
        geom(b,'FloorX'+str(sign),'box',[sign*.24025,0,-.0095],[.17025,.278,.0095])
        geom(b,'FloorY'+str(sign),'box',[0,sign*.172,-.0095],[.070,.102,.0095])
    ring(b,'Seat',.0575,-.005-RECESS,.0125,.005,n=32)
    ring(b,'Throat',.047,-.044,.002,.034)
    geom(w,'Counter','box',[1.505,.375,.89],[.355,.375,.02])
    b=body('Rails')
    for j,x in enumerate([-.055,.055]):
        geom(b,'Rail'+str(j),'capsule',[C[0]+x,.276,.917],[.007,.282],Rotation.from_euler('x',pi/2))
    b=body('Colander')
    # Real top wires and heel interact with each cap or stem.
    for j in range(-17,18):
        y=DECK_STEP*j
        geom(b,'Wire'+str(j),'capsule',[0,y,.00853],[.00084,np.sqrt(HEEL**2-y*y)],Rotation.from_euler('y',pi/2))
    ring(b,'Side',.105,.034,.0016,.027,.305)
    ring(b,'Heel',.0928,.0076,.005,.00177,n=48)
    ring(b,'Roll',.115,.063,.003,.003)
    b=body('Cup')
    geom(b,'Foot','cylinder',[0,0,.005],[.058,.004],priority='1',solref='.00125 1')
    ring(b,'Wall',.066,.036,.003,.032,.301,priority='1',solref='.00125 1')
    b=body('Faucet')
    geom(b,'Post','cylinder',[0,0,.148],[.021,.148])
    geom(b,'Head','cylinder',[.0989,-.17842,.263],[.023,.034])
    b=body('Tap')
    E.SubElement(b,'joint',name='valve',type='hinge',axis='1 0 0',range='0 .86',damping='.025',frictionloss='.036')
    E.SubElement(b,'inertial',mass='.11',pos='0 0 .028',diaginertia='.00013 .00013 .000021')
    geom(b,'Lever','capsule',[0,0,.046],[.009,.033])
    b=body('Basket',mass=.09,com=[0,0,-.010],I=[.000095,.000095,.00016])
    ring(b,'Rim',.047,.00135,.005,.0011,n=16)
    for j in range(8):
        a=(j+.5)*pi/4
        geom(b,"Bearing"+str(j),"sphere",[.049*cos(a),.049*sin(a),.001],[.001])
    ring(b,'Shell',.039,-.0125,.0014,.013,.192,n=20)
    ring(b,'Heel',.0355,-.026,.002,.0017,n=18)
    # Woven floor represented by the upper contacting strands.
    for j in range(-11,12):
        y=PITCH*j
        geom(b,'Grid'+str(j),'capsule',[0,y,-.02632],[.00054,np.sqrt(.033**2-y*y)],Rotation.from_euler('y',pi/2))
    b=body('Plug',mass=.0118,com=[0,0,0],I=[3.12e-6,3.12e-6,6.22e-6])
    leaf=next(p for p in parts if p.label=='Leaves')
    geom(b,'Leaf','mesh',[0,0,0],None,vertices=leaf.p[ConvexHull(leaf.p).vertices],friction='.4 .002 .0008',condim='6')
    for i,n in enumerate(names):
        d=data[n]
        rot=Rotation.from_euler('xyz',[(0 if i in (2,4,7) else pi)+.32*cos(i),.42*sin(4*i),i*2.4])
        p=np.r_[xy[i],.7614]-rot.apply(d['com'])
        b=body(n,p,quat(rot),d['mass'],d['com'],d['inertia'])
        for tag in ['cap','stem']:
            geom(b,tag,'mesh',[0,0,0],None,vertices=d[tag],friction='.48 .0015 .0003',solref='.006 1')
    xml=E.tostring(root,encoding='unicode')
    return xml,data,proxy
def create():
    return list(hardware())+[p for i in range(8) for p in mushroom(i)]
def start(xml):
    # In Kit a concurrent locale change can interrupt parsing large mesh attributes.
    # Retry only the unchanged XML at construction, before there is any state.
    for attempt in range(4):
        try:
            m=mj.MjModel.from_xml_string(xml)
            break
        except ValueError as e:
            if attempt==3 or "unknown error in attribute" not in str(e):raise
            print("Retrying unchanged station XML after",e,flush=True)
    d=mj.MjData(m)
    d.joint('valve').qpos[0]=.74
    mj.mj_forward(m,d)
    return m,d
