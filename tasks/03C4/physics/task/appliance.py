class Appliance:
    def __init__(self):
        self.commands={'dial':None,'door':None}
        self.torque={}
        self.work={'dial':0.,'door':0.}
        self.peak={'dial':0.,'door':0.}
    def measure(self,d,air):
        angle=float(d.joint('dial').qpos[0])
        door=float(d.joint('door').qpos[0])
        setpoint=21+159*angle/np.deg2rad(78.)
        # Dial detent dead band 2 degrees, electrical input follows the sensed contact.
        power=3100. if angle>np.deg2rad(2.) and air<setpoint else 0.
        return power,float(np.clip(door/1.48353,0,1)),dict(dial_rad=angle,door_rad=door,watts=power,oven_on=bool(angle>np.deg2rad(2.)),
            torque_Nm=self.torque.copy(),work_J=self.work.copy(),peak_Nm=self.peak.copy(),setpoint_C=float(setpoint))
