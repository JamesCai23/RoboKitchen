"""Independently sum symmetric neighbour transfer over a measured material bed."""
from math import dist, expm1, isfinite


def exchange(parts, regions, temp, radius, coefficient):
    """Two supported regions can overlap. Count each unordered pair once."""
    ids=sorted((i for i,r in enumerate(regions) if r),key=lambda i:parts[i]['xyz'][0])
    result=[0.]*len(parts)
    for pos,i in enumerate(ids):
        point=parts[i]['xyz']
        for k in range(pos+1,len(ids)):
            j=ids[k]
            other=parts[j]['xyz']
            if other[0]-point[0]>radius:
                break
            if not (regions[i]&regions[j]) or dist(point,other)>radius:
                continue
            q=coefficient*(temp[j]-temp[i])
            result[i]+=q
            result[j]-=q
    return result


def course_heat(parts,now,previous,inside,vessel_contact,pan_C,dt,wet,mobile=None,cover=None,core_vapor=None):
    """Check the full two-node energy step including evaporation and colour."""
    temperature=[p['C'] for p in previous]
    flux=exchange(now,inside,temperature,.036,dt*(.68 if wet else .19))
    if cover is not None and any(inside):
        weights=[p['mass_g']*ok for p,ok in zip(previous,inside)]
        mean=sum(w*t for w,t in zip(weights,temperature))/sum(weights)
        for i,w in enumerate(weights):
            flux[i]+=(temperature[i]-mean)*w*3.6*expm1(-dt/34.)
    errors=[]
    for i,p in enumerate(now):
        prior=previous[i]
        weight=parts[i]['input_g']
        capacity=max(.2,prior['mass_g']*3.6)
        area_scale=(parts[i]['radius_m']/.015)**2
        skin=prior['C']+flux[i]/(.42*capacity)
        heating=dt*area_scale*(pan_C-skin)*(.85 if wet else .54) if vessel_contact[i] and inside[i] else 0.
        retained=heating-dt*.014*(skin-22.)*area_scale
        mince=core_vapor is not None and i in core_vapor
        into_core=dt*(skin-prior['core_C'])*capacity/(81. if mince else 23.)
        core=prior['core_C']+into_core/(.58*capacity)
        skin+=(retained-into_core)/(.42*capacity)
        available=(mobile[i] if mobile else .58)*weight-prior['vapor_g']
        if mince:
            available+=core_vapor[i]
        vapor=min(max(0.,available),max(0.,skin-100.)*.42*capacity/2257.)
        if cover is not None and inside[i]:
            vapor*=1.-.84*cover
        skin-=vapor*2257./(.42*capacity)
        if mince:
            lost=min(max(0.,weight*.43-core_vapor[i]),max(0.,core-99.5)*.58*capacity/2257.)
            core_vapor[i]+=lost
            vapor+=lost
            core-=lost*2257./(.58*capacity)
        errors.extend((p['internal_J']-flux[i],p['heat_J']-heating,p['C']-skin,p['core_C']-core,
                       p['vapor_g']-prior['vapor_g']-vapor))
        for field,var,offset,rate in (('brown',skin,118.,.00026),('set_frac',core,59.,.00045)):
            if field in prior or field in p:
                state=prior[field]-(1.-prior[field])*expm1(-dt*max(0.,var-offset)*rate)
                errors.append(p[field]-state)
    if not all(isfinite(x) for x in errors):
        raise ValueError('nonfinite food heat measurement')
    return max(map(abs,errors))


def salad_heat(ps,previous,weights,grain,stock,dish,pot,heated,pan_C,cover,dt):
    """Contact heat, reversible internal transfer and lid-dependent air loss."""
    before=[p['core_C'] for p in previous]
    mask=[int(i in dish)+2*int(i in pot) for i in range(len(ps))]
    flux=exchange(ps,mask,before,.041,.65*dt)
    energy=loss=err=0.
    for i,p in enumerate(ps):
        cap=weights[i]*(1.65 if i in grain else 4.18 if i in stock else 3.45)
        from_pan=dt*1.23*(pan_C-before[i]) if i in heated else 0.
        to_air=dt*.019*(before[i]-22.)*(1.-(.72*cover if i in dish else 0.))
        expected=before[i]+(from_pan+flux[i]-to_air)/cap
        if not isfinite(p['core_C']) or not isfinite(expected):
            raise ValueError('nonfinite salad temperature')
        energy+=from_pan
        loss+=to_air
        err=max(err,abs(p['core_C']-expected))
    return energy,loss,err
