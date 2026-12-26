"""Small reusable functions for measurement-aligned physical frames."""
import gzip
import json
import math


def local(point, origin, xyzw):
    # Inverse unit-quaternion rotation about the measured origin.
    x,y,z,w=xyzw
    if not math.isclose(math.hypot(*xyzw),1,abs_tol=1e-5):
        raise ValueError('invalid orientation')
    a,b,c=[u-v for u,v in zip(point,origin)]
    u,v,r=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    return (a-w*u+y*r-z*v,b-w*v+z*u-x*r,c-w*r+x*v-y*u)


def hit(row,a,b):
    return row['contacts_Ns'].get('/'.join(sorted((a,b))),0.)


def seated(row, tray, rack, oven):
    pos=row['oven_xyz']
    if (abs(pos[2]-rack[2]-.005)>.009 or oven['tray_nz']<.97
            or max(abs(pos[i]-rack[i]) for i in (0,1))>.055):
        return False
    for pair, (impulse, point) in row['contacts'].items():
        if (tray in pair.split('/') and impulse>1e-9 and point
                and abs(point[2]-rack[2])<.0038 and math.dist(point[:2],rack[:2])<.24):
            return True
    return False


def samples(path,meta,oven_key=None):
    previous=None
    dt=meta['dt_s']
    with gzip.open(path,'rt') as f:
        for tick,line in enumerate(f):
            row=json.loads(line)
            if abs(tick*dt-row['time_s'])>1e-5 or row['time_s']!=row['t']:
                raise ValueError('clock discontinuity')
            if row['contacts_Ns']!={k:v[0] for k,v in row['contacts'].items()}:
                raise ValueError('impulse mismatch')
            oven=row[oven_key] if oven_key else None
            watts=(oven['oven_J']-previous[oven_key]['oven_J'])/dt if previous and oven_key else 0.
            if watts<-.0001:
                raise ValueError('invalid heater energy')
            yield previous,row,oven,max(0.,watts)
            previous=row
    if not previous or tick!=meta['samples'] or abs(row['time_s']-meta['elapsed_s'])>1e-5:
        raise ValueError('truncated worker run')
