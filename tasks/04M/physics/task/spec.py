import numpy as np
from math import sin,cos,pi,radians
from scipy.spatial.transform import Rotation as Rot
SUB=4
H=.05/SUB
A=np.array
def rx(a):return Rot.from_euler('x',a,degrees=True).as_matrix()
def ry(a):return Rot.from_euler('y',a,degrees=True).as_matrix()
def rz(a):return Rot.from_euler('z',a,degrees=True).as_matrix()
def quat(r):return Rot.from_matrix(r).as_quat()
I=np.eye(3)
R=[.063,.068,.074]
CY=-.205
CADDY=A([-.524,.147,.927])
BOWL=A([-1.213,.136,.927])
POT=A([-.885,.244,.9274])
SCR=A([-.335,.315,.9415])
DISH=[A([-.251,.093,.9274]),A([-.067,.105,.9274]),A([.119,.125,.9274])]
PIVOT=A([-.132,-.138,.006])
XS=[-.04,.037,.111]
NAMES=['stockpot','dish1','dish2','dish3','scraper','Rack0','tines','WashDoor','arm','Plate01']
PATHS={n:'/World/'+n for n in NAMES}
M=A([.91,.172,.194,.231,.212,1.43,.087,5.1,.118,.29])
COM=A([[0,-.009,.071],[0,0,.004],[0,0,.004],[0,0,.004],[0,0,.055],[0,0,.021],[0,0,.045],[0,-.006,.377],[0,0,0],[0,0,.013]])
J=A([[.005,.004,.006]]+[[m*r*r*.27,m*r*r*.27,m*r*r*.53] for m,r in zip(M[1:4],R)]+[[.000145,.00026,.000135],[.037,.041,.07],[.00014,.00034,.00022],[.975,.388,.63],[.000018,.0019,.0019],[.00078,.00078,.0015]])
P0=[POT,*DISH,SCR,A([-.115,CY,.228]),A([-.115,CY,.228])+PIVOT,A([-.115,.035,.121]),A([-.115,.337,.183]),A([-.23,CY+.126,.232])]
def surface(d,r):return .005+.006*np.clip((r/R[d]-.68)/.30,0,1)
# Plate-local x/y in mm, wet mass in g, length/width, height in mm,
# major-axis heading in degrees, and the exposed pulp material.
LEFTOVERS = (
    ((-9, 17, .70, 2.2, 3.4, 58, 'rust'),
     ( 5, -4, .31, 1.4, 6.0, 24, 'toast'),
     (13,-15, .13, 2.4, 2.2,-25, 'rust'),
     (17,-29, .06, 1.2, 1.8, 40, 'ochre')),
    ((-18,-35,.13,1.5,3.0, 10,'toast'), (-7,-28,.08,1.7,2.2,22,'toast'),
     (  1,-13,.29,2.7,2.9, 18,'toast'), (12,-18,.06,1.2,2.1,42,'rust'),
     ( 18, -3,.09,1.3,3.5,-25,'ochre'), (13,  6,.14,1.8,3.4,70,'rust'),
     (  8, 15,.19,1.7,4.0, 53,'toast'), ( 1, 24,.17,2.1,2.6,25,'toast'),
     (-13, 26,.05,1.3,1.4,  0,'ochre')),
    ((11, 17, .43,1.4,6.9,-29,'ochre'), ( 5, 4,.12,2.1,2.2,52,'toast'),
     (-8, -5, .47,3.1,2.3,-54,'rust'), (-16,-25,.15,2.0,2.6,-70,'rust'),
     ( 9,-37, .03,1.4,1.3, 16,'ochre')),
)
PIECES = tuple(piece for plate in LEFTOVERS for piece in plate)
ORIGIN = np.repeat(np.arange(3), [len(plate) for plate in LEFTOVERS])
GROUPS = tuple(np.flatnonzero(ORIGIN == d) for d in range(3))
MASS_G = A([piece[2] for piece in PIECES])
SCRAPS = A([[x*.001, y*.001, surface(d, np.hypot(x,y)*.001)]
            for d, plate in enumerate(LEFTOVERS) for x,y,*_ in plate])
def soil(i):return 'soil%02d'%i
DRAIN=A([.558,.306,.7971])
