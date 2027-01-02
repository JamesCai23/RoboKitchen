import math
TIP=(-1.114,-1.775,1.017)
LEVER='/World/TapLever'
def drive(sim,sid,pos,theta,torque):
    from pxr import PhysicsSchemaTools
    import carb
    c,s=math.cos(theta),math.sin(theta)
    point=[pos[0]+.05*c,pos[1]+.05*s,pos[2]+.038]
    f=[-20*s*torque,20*c*torque,0.]
    sim.apply_force_at_pos(sid,PhysicsSchemaTools.sdfPathToInt(LEVER),carb.Float3(*f),carb.Float3(*point),'Force')
    return point,f
