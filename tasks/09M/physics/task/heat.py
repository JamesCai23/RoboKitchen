"""Energy balance of the physical oven at 1x. Capacities J/K, conductances W/K."""
import math
import numpy as np
ROOM=21.6
NODES=('Air','Liner','LowerRack','UpperRack','Tray1','Tray2','Glass','AirProbe','RackProbe','GripL','GripR','Element','DoorHandle','BakeDial','DisplayHousing')
CAP=np.array([189.,2380.,355.,235.,255.,280.,545.,1.6,2.3,181.,181.,270.,196.,70.,131.])
class Heat:
    def __init__(self):
        self.t=np.full(len(CAP),ROOM)
        self.t[4:6]=[19.7,20.2]
        self.initial=self.t.copy()
        self.input=self.loss=0.
        self.watts=0.
    def update(self,h,dial,door,spin,occupancy,supported,clamps,grip_exposure):
        t=self.t
        aperture=max(0,math.sin(math.radians(max(0,door))))
        fan=min(1,abs(spin)/80.)
        # Proportional thermostat at the commanded dial temperature, with a finite holding bias.
        setpoint=ROOM+159.*min(1,max(0,(dial-3.)/88.))
        self.watts=0. if dial<3. else min(3050.,max(0.,570.+135.*(setpoint-t[7])))
        power=np.zeros(len(CAP));power[11]=self.watts
        def exchange(a,b,g):
            q=g*(t[a]-t[b]);power[a]-=q;power[b]+=q
        exchange(11,0,8.0+fan*12.0);exchange(11,1,5.2);exchange(11,2,.19);exchange(11,3,.14)
        exchange(0,1,11+12*fan);exchange(0,2,1.6+1.4*fan);exchange(0,3,1.7+1.45*fan)
        exchange(1,2,2.8);exchange(1,3,2.4);exchange(2,3,1.8)
        exchange(1,6,2.7);exchange(0,6,4.*(1-aperture));exchange(0,7,2.9);exchange(3,8,4.6)
        ambient=np.zeros(len(CAP));ambient[0]=.5+155.*aperture
        ambient[1]=1.25;ambient[6]=3.4+3.*aperture;ambient[9:11]=.35
        exchange(6,12,.13);exchange(1,13,.035);ambient[12]=1.6;ambient[13]=.65
        exchange(1,14,.22);exchange(13,14,.09);ambient[14]=1.2
        for j,frac in enumerate(occupancy):
            e=4+j;exchange(0,e,frac*(3.6+2.5*fan));exchange(1,e,frac*2.4)
            ambient[e]=(1-frac)*2.9
            for shelf in supported[j]:exchange(2+shelf,e,4.5)
            for hand in clamps[j]:exchange(9+hand,e,.43)
        for hand,frac in enumerate(grip_exposure):
            exchange(0,9+hand,frac*(.22+.18*fan));ambient[9+hand]*=1-frac
        qloss=ambient*(t-ROOM);self.loss+=float(qloss.sum())*h
        self.input+=self.watts*h
        self.t+=(power-qloss)*h/CAP
    def audit(self):
        return self.input-self.loss-float(CAP@(self.t-self.initial))
