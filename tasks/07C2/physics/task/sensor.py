def audio(k,rng):
    # Direct sound, interaural delay and first reflection of the cutting surface.
    t=np.arange(2400)/48000
    pressure=rng.standard_normal(2400)
    low=np.convolve(pressure,np.ones(24)/5,'same')
    high=pressure-np.roll(pressure,1)
    y=pressure*.000042
    y+=min(.046,k.load*.0017)*(high*.46+low*.62)*(.7+.3*np.sin(t*345))
    energy=min(.069,math.sqrt(max(0,k.scrape))*.024)
    y+=energy*(.54*pressure+.27*low)
    y+=min(.037,k.spoon_force*.012)*(low*.77+.41*np.sin(t*760))
    # Only freely bubbling liquid in the pan radiates boiling noise.
    # Residual evaporation from warm plated tissue stays in the heat ledger.
    liquid=min(1.,k.drip/3.)*max(0.,1.-k.served)
    boil=min(.044,math.sqrt(k.hiss/k.scale)*.137)*liquid*np.clip((k.liqT-89.)/8.,0.,1.)
    y+=boil*(.74*low+.3*pressure)*(.45 if k.covered() else 1.)
    for j in range(int(boil*113)):
        u=np.maximum(0,t-rng.uniform(0,.038))
        y+=boil*1.8*np.sin(u*(rng.uniform(1800,9200)+u*68000))*np.exp(-u*198)
    y+=min(.054,k.flow*.006)*(.6*pressure+.7*low)
    vel=0.
    if k.active:vel=np.linalg.norm(k.drives[k.active].v[:3])
    y+=min(.003,vel*.0021)*low
    if k.active=='lid':
        y+=np.linalg.norm(k.lid.v[:3])*.009*high*np.exp(-max(0,k.lid.q[2]-.121)*54)
    freq=1950 if k.active in ('lid','saucepan') else 714
    y+=min(.21,k.impact*2.5)*np.exp(-t*95)*(np.sin(t*freq*2*pi)+.4*high)
    x=k.drives[k.active].q[0] if k.active else (k.dish[0] if k.served else 0.)
    pan=np.clip((x+.32)*1.14,-.82,.82);delay=int(abs(pan)*24)
    side=np.pad(y,(delay,0))[:2400]
    stereo=np.stack((y if pan<=0 else side,side if pan<=0 else y),axis=1)*np.sqrt([1-pan,1+pan])
    stereo[170:]+=.09*stereo[:-170,::-1]
    return np.clip(32767*stereo,-32767,32767).astype('<i2')
