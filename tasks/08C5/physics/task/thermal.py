import ctypes as ct
import os
import numpy as np
solve=ct.CDLL(os.environ['CHART_LIB']).heat_columns
solve.argtypes=[ct.c_double,ct.c_double,ct.c_bool]+[ct.c_void_p]*17
solve.restype=None

def advance(t,dt,pan):
    walls=isinstance(t.wall_pan,np.ndarray)
    fields=(t.axial,t.links[0][2],t.links[1][2],t.surface_area,t.skin_h,t.meat_h,
            t.skin_air,t.meat_air,t.wall_pan if walls else t.T,t.wall_air if walls else t.T,
            t.capacity,t.coat['sauce'],t.water,t.mobile,t.T,t.peak,t.heat_book)
    if any(a.size!=n or not a.flags.c_contiguous or a.dtype!=np.float64 for a,n in zip(
            fields,(468,520,540,117,117,117,117,117,585,585,585,117,117,468,585,585,1287),strict=True)):
        raise ValueError('Unexpected thermal layout')
    if any(not a.flags.writeable for a in fields[-5:]):raise ValueError('Frozen tissue')
    solve(dt,pan,walls,*(a.ctypes.data for a in fields))

lib=ct.CDLL(os.environ['CHART_LIB'])
lib.contact_shape.argtypes=[ct.c_void_p]*4+[ct.c_double]*4
lib.contact_boundary.argtypes=[ct.c_void_p]+[ct.c_double]*4
lib.contact_shape.restype=lib.contact_boundary.restype=None

def boundary(t,local,alignment,dt):
    grid=t.seat_grid
    if any(a.dtype!=np.float64 or not a.flags.c_contiguous or a.size!=n for a,n in (
            (local,351),(t.depth,117),(t.sag,117),(grid,1053))):
        raise ValueError('Unexpected contact layout')
    if not t.sag.flags.writeable:raise ValueError('Frozen sag')
    address=grid.ctypes.data
    lib.contact_shape(local.ctypes.data,t.depth.ctypes.data,t.sag.ctypes.data,address,
                      alignment,min(1.,t.support/1.5)*abs(alignment),t.load,1-np.exp(-dt/.09))
    norm=max(1.e-8,(grid[3]*t.surface_area).sum())
    lib.contact_boundary(address,t.load,norm,alignment,t.film_depth)
    t.distance,t.gap,_,_,t.pressure,contact,exposure,h,air=grid
    idle=t.idle
    if alignment>=0:
        t.contact,t.turn_contact=contact,idle
        t.skin_h,t.meat_h=h,idle
        t.skin_air,t.meat_air=air,t.free_air
    else:
        t.contact,t.turn_contact=idle,contact
        t.skin_h,t.meat_h=idle,h
        t.skin_air,t.meat_air=t.free_air,air
    return exposure
