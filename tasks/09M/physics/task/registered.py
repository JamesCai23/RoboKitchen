def source(path):
    if path.startswith(W+'Cassette/'):
        if path.endswith('RackProbe'):return 'RackProbe'
        if path.endswith('RackProbeClip'):return 'UpperRack'
        for prefix in ('Bearer','Rim','Wire','Cross'):
            name=path.rsplit('/',1)[-1]
            if name.startswith(prefix) and name[len(prefix):len(prefix)+1] in ('0','1'):
                return ('LowerRack','UpperRack')[int(name[len(prefix)])]
        return 'LowerRack'
    for k in ('Tray1','Tray2','GripL','GripR'):
        if path==W+k or path.startswith(W+k+'/'):return k
    if any(path.startswith(W+k) for k in ('Meter','AIRName','AIRBand','RACKName','RACKBand','Pilot','Cooker/Fascia')):
        return 'DisplayHousing'
    if path==W+'AirProbe':return 'AirProbe'
    if path.startswith(W+'AirProbe'):return 'Liner'
    if path.startswith(W+'Door/Grip'):return 'DoorHandle'
    if path.startswith(W+'Bake/'):return 'BakeDial'
    if path.startswith(W+'Door/'):return 'Glass'
    if any(path.startswith(W+k) for k in ('Cooker/Liner','Cooker/Rear','Cooker/Rail','Catch','Rotor','Cheek','RearStop','Housing','Baffle','FanGuard')):return 'Liner'
    if path.startswith(W+'BakeElement'):return 'Element'
    return None
