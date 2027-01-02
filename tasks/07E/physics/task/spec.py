"""World coordinates in metres, positive Y into the refrigerator."""
import numpy as np
SHELF=np.array([1.553,2.34,.875])
CATCH=np.array([1.235,1.780,.826])
STAGE=np.array([.791,1.705,.867])
SINK=np.array([.928,.535,.97])
TIP=np.array([.765,.403,1.239])
HOLDER=np.array([1.676,2.255,.8795])
CLOTH=np.array([.420,.946,.955])
EGGS=tuple(f'Egg{n+1}' for n in range(6))
CUPS=np.array([(x,y) for y in (-.0305,.0305) for x in (-.061,0,.061)])
NAMES=('Leaker','Intact','Holder','Shelf','Cloth','Chiller','WaterValve','Catch','StrikeLatch','StrikeHinge')+EGGS
PATHS={k:'/World/'+k for k in NAMES}
PATHS['Holder']='/World/Carrier/EggHolder'
PATHS['Cloth']='/World/Drying/Towel'
MASS=dict(Leaker=.844,Intact=.979,Holder=.15,Shelf=1.68,Cloth=.119,Chiller=9.4,WaterValve=.07,Catch=2.85,StrikeLatch=.085,StrikeHinge=.085)
RAD=np.array([[.0206+i*.00018,.0211-i*.00005,.0288+i*.00012] for i in range(6)])
START=dict(Leaker=(1.375,2.205,.9795),Intact=(1.483,2.345,.9795),Holder=HOLDER,Shelf=SHELF,Cloth=CLOTH,
           Chiller=(1.85,2.023,1.334),WaterValve=(.692,.184,.956),Catch=CATCH,StrikeLatch=(1.253,2.06445,1.334),StrikeHinge=(1.853,2.06445,1.334))
for i,k in enumerate(EGGS):
    START[k]=(*((HOLDER[:2]+CUPS[i]).tolist()),HOLDER[2]+.0080+RAD[i,2])
    MASS[k]=.055+i*.0011
STEP=.0125
SUB=4
CASES=('positive','door_only','soil_eggs','return_leaker','single_rail')

def catch_margin(xy,half=0.):
    x,y=xy
    main=min(.187-abs(x),.177-abs(y))-half
    inlet=min(x-.094,.187-x,y+.177,.343-y)-half
    return max(main,inlet)


FILM_PATHS={k:'/World/Fluid/'+k for k in ('Drops','Jet','EggMilk','Runoff')}
FILM_PATHS.update(MilkFilm=PATHS['Shelf']+'/Fluid/MilkFilm',WaterFilm=PATHS['Shelf']+'/Fluid/WaterFilm',
                  CapturedMilk=PATHS['Catch']+'/Fluid/CapturedMilk')
