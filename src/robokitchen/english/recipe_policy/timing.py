"""Report selected literal timing differences without changing the registered policy."""


class ScrambleTiming:
    """Time directly from heater, mass, plate, butter and spoon observations."""
    def __init__(self):
        self.heat_start = self.heat_end = self.first_butter = None
        self.load = self.last_stir = self.receive = self.served = None
        self.contacts = []

    def observe(self,t,s,butter_contact):
        if s['active_power_W'] > 1:
            if self.heat_start is None:
                self.heat_start = t
            self.heat_end = t
        if butter_contact and self.first_butter is None:
            self.first_butter = t
        if self.load is None and s['egg_pan_frac']>=.9:
            self.load = t
        if self.load is not None and s['egg_pan_frac']>=.7 and s['spoon_contact_N']>.05:
            if self.last_stir is None or t-self.last_stir>.5:
                self.contacts.append([t,t])
            self.contacts[-1][1] = t
            self.last_stir = t
        if self.receive is None and s['egg_plate_frac']>0:
            self.receive = t
        if self.served is None and s['egg_plate_frac']>=.9:
            self.served = t

    def report(self):
        def interval(a,b,seconds=None):
            if a is None or b is None or b<a:
                return None
            out = dict(from_s=a,to_s=b,observed_s=round(b-a,4))
            if seconds is not None:
                out.update(source_s=seconds,delta_s=round(b-a-seconds,4))
            return out
        return dict(scope='literal time comparison only, independent of engineering dwell criteria',
            definition='Load is at least 90% in the pan. Merge spoon contacts closer than 0.5 s, above 0.05 N with at least 70% still in the pan.',
            preheat_to_butter=interval(self.heat_start,self.first_butter,60),
            load_to_first_stir=interval(self.load,self.contacts[0][0],20) if self.contacts else None,
            first_pause_after_stir=interval(self.contacts[0][1],self.contacts[1][0],10) if len(self.contacts)>1 else None,
            final_stir_to_first_plate=interval(self.last_stir,self.receive),
            last_power_to_first_plate=interval(self.heat_end,self.receive),
            first_plate_to_90_percent=interval(self.receive,self.served),
            pan_spoon_contact_groups_s=self.contacts)


# Source recipe step and selected conventional-oven duration, in seconds.
# Equal bounds are nominal durations. The independent policy gates stay in rules.json.
OVEN_TIMING = {
    '01C3': (6,2100,2700), '03C1': (9,1500,1800), '03C4': (3,600,900),
    '03C5': (8,2100,2400), '04C1': (6,1200,1500), '04C2': (4,3000,3000),
    '05C1': (5,1500,1500), '05C4': (19,1800,1800), '06C2': (10,900,1200),
    '06C4': (11,1800,2100), '06C5': (2,1800,2100), '07C5': (4,3000,3600),
    '08C2': (4,2100,2400), '08C5': (5,4800,4800), '09C2': (7,480,600),
    '09C5': (3,3600,3600), '10C2': (6,600,600), '10C5': (8,1200,1200),
}
NOTES = {
    '03C1':'Oven branch, alternate slow cooking excluded.',
    '04C1':'The conventional tin branch uses eight large portions.',
    '04C2':'Start checking at 1800 to 2400 s. A clean skewer is a separate observation.',
    '05C4':'Final medium bake only. The first beef roast and chilling are separate.',
    '06C4':'The water bath, vent, cooling and caramelization each require observations.',
    '07C5':'Full two-part exposure only. A separate halfway basting is required.',
    '08C5':'The nominal time combines one hour and twenty minutes. Excludes resting.',
    '09C5':'Cooling inside the switched-off oven is separate from baking.',
}


def oven_timing(key,closed,best,accumulated):
    out=dict(scope='comparison only, independent of the ordered recipe gates',
             closed_loaded_s=round(closed,4),longest_in_band_s=round(best,4),
             cumulative_in_band_s=round(accumulated,4))
    if key=='04C5':
        return dict(out,requires_split=True,potato_only_s=1200,grill_range_s=[420,480],
                    note='The combined tray cannot establish either separate exposure.')
    step,minimum,maximum=OVEN_TIMING[key]
    observed=accumulated if key=='07C5' else best
    out.update(source_step=step,source_range_s=[minimum,maximum],nominal=minimum==maximum,
               short_of_source_min_s=round(max(0.,minimum-observed),4),
               over_source_max_s=round(max(0.,observed-maximum),4))
    if key in NOTES:
        out['note']=NOTES[key]
    return out
