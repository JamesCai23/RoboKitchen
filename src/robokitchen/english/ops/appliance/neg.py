"""Wrong actions for real negative runs, without sensor or reset changes.

The same execution path and scoring functions run on both sides. Only the
per-instance execute callable is rebound, before the fleet invokes the trial.
"""
from functools import partial

_cases={
    '01E': (dict(counter_loaf=True),'Set the loaf on the bare cart next to the bag instead of in the keeper.',
            'The loaf still loads the cart and the bread keeper is empty.'),
    '03M': (dict(dry_rinse=True),'Invert the filter and reseat it after a dry pass under the tap.',
            'The filter never receives the required 80 mL rinse.'),
    '04M': (dict(miss_plate=True),'Scrape only the first two side plates before loading all four vessels.',
            'Residue on the third plate exceeds the final 0.2 g limit.'),
    '05M': (dict(dry_rinse=True),'Run the second glass through the sink and drain gestures with the tap shut.',
            'The less-rinsed glass retains soil and lacks 75 mL rinse.'),
    '06M': (dict(heavy_cutoff=73.8),'Shut the heavy burner down at 73.8 C. Move both pans onto their trivets.',
            'Heavy water misses the 77 to 83 C simultaneous hold.'),
    '07M': (dict(omit_centring=True),'Replace the incompatible pan but leave the far pot on its displaced footprint.',
            'The far coil fails to couple and both zones never transfer together.'),
    '07E': (dict(short_blot=True),'Release the towel after 0.25 s at contact depth and reinstall immediately.',
            'Water on the reinstalled shelf exceeds 1 mL.'),
    '09M': (dict(heat_limit=160),'Switch the oven off after eight seconds of preheating.',
            'The real oven and rails remain cold, so the thermal interlock aborts loading.'),
    '10M': (dict(warm_limit=4),'End the residual heat soak after 0.20 s following door closure.',
            'The empty serving tray remains below 40 C.'),
    '10E': (dict(reverse_dates=True),'Place the carton dated 18 at the back and 20 in front of it.',
            'Measured depth order is reversed although both fresh cartons occupy the dairy shelf.'),
}

metadata={k:dict(trigger=t,failure=f) for k,(_,t,f) in _cases.items()}


def patch(key,action):
    from inspect import signature
    kw=_cases[key][0]
    signature(action.execute).bind(None,**kw)
    action.execute=partial(action.execute,**kw)
    return action
