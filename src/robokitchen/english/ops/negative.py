import re
from .common import OWNER
metadata={
'06E':dict(trigger='Serve the first five tortillas only, then scrape, wipe and park normally.',failure='Sixth tortilla left on the griddle. Second plate has fewer than three.'),
'09E':dict(trigger='Take only two ladlefuls. Wash and return the ladle and wipe the counter.',failure='Third bowl lacks liquid, four potato pieces and four carrot pieces.'),
'01M':dict(trigger='Rescue seven of the eight mushrooms before clearing and rechecking drainage.',failure='One button mushroom remains in the basin.'),
'02M':dict(trigger='Use one short brush pass on the filter, then complete the rinse and flow test.',failure='Residual pulp on the filter exceeds 0.02 g.'),
'02P':dict(trigger='Use the wrong jug graduation, retaining 510 mL at the end of the first dose.',failure='Steamer A is below 290 mL and B above 435 mL despite total mass closure.'),
'08M':dict(trigger='Carry and pour the jug only, leaving the second filled graduate in its slot.',failure='Second receiver lacks the 205 mL addition and the cup still holds liquid.'),
'08E':dict(trigger='Scrub only the first of two oily boards. Return the brush.',failure='The other board remains oily and cannot enter the clean rack.')}
def entries():
    from importlib import import_module
    info=metadata.copy()
    for area in ('fresh','appliance'):
        add=import_module('.'+area+'.neg', __package__).metadata
        for key,data in add.items():
            if key in info or not OWNER[key].startswith(area):raise ValueError(key)
            info[key]=data
    return {k:dict(**data,tag='00-'+k+'-negative-*',key=k,mode='physical-action',revision='n1') for k,data in info.items()}
def selected(name,key,explicit=False):
    if '-negative-' in name:
        if not re.fullmatch(r'[0-9]{2}-'+re.escape(key)+r'-negative-.+',name):
            raise ValueError('unexpected negative run label '+name)
        return True
    return explicit
def install(action,key):
    if key in metadata:
        action.mistake=key
    elif OWNER[key].startswith('fresh'):
        from .fresh.neg import patch
        patch(key,action)
    else:
        from .appliance.neg import patch
        patch(key,action)
    return entries()[key]
