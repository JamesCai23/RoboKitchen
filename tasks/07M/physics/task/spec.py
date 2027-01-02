from math import pi
import numpy as np
V=('AlloyPan','Crepe','Saucier')
D=('FieldNear','FieldFar')
RACK='TwinDrainer'
PATHS={k:'/World/'+k for k in V+D+(RACK,)}
AX=(-.589,-.131)
ZONES=np.array([[x,.295,.937] for x in AX])
BARS=(-1.102,.411,.927)
REJECT=(-.967,.411,.947)
START=dict(zip(V, [ZONES[0],(-1.237,.411,.947),(-.078,.295,.937)]))
# Effective relative permeability is a material-class estimate, used for the
# ferrite detector. Electrical losses after detection are in the 0.87 efficiency.
MATERIAL={V[0]:dict(base='copper clad aluminium',mu_r=1.,cp=600.),
          V[1]:dict(base='ferritic stainless',mu_r=300.,cp=489.),
          V[2]:dict(base='ferritic stainless',mu_r=250.,cp=489.)}
ML=350.
# Floor wetted radius, coupling radius, rim height, tare, handle reach, grip height
DATA={V[0]:(.094,.098,.048,.845,.243,.036),
      V[1]:(.090,.096,.070,.887,.286,.055),
      V[2]:(.081,.087,.126,1.160,.296,.093)}
MASS={k:DATA[k][3]+ML/1000 for k in V}
COM={k:np.array((0,-y,z)) for k,y,z in zip(V,[.017,.021,.019],[.014,.021,.035])}
I={k:np.array(t) for k,t in zip(V,[(.006,.0034,.009),(.008,.004,.011),(.010,.006,.013)])}
SUB=4
H=1/(20*SUB)
TEMP=21.
def depth(k,ml=ML):
    return ml*1e-6/(pi*DATA[k][0]**2)
