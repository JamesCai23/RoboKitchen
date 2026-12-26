"""Private English kitchen preparation operations. Importing this module does not load Kit."""
KEYS=('01P','02E','03E','04P','04E','05P','05E','06P','07P','08P','09P','10P')

def make(key,b,spec):
    if key in ('05P','05E'):
        from .peninsula import Action
        return Action(key,b,spec)
    if key=='09P':
        from .pack import Action
        return Action(spec)
    from .produce import Action
    return Action(key,b,spec)

def score(key,rows):
    try:
        if key in ('05P','05E') and rows and 'PrepStation' not in rows[0]['rot']:
            from .peninsula import evaluate
            return evaluate(key,rows)
        if key=='09P':
            from .pack import evaluate
            result=evaluate(rows)
        else:
            from .produce import evaluate
            result=evaluate(key,rows)
        return {k:bool(value) for k,value in result.items()}
    except (KeyError,ValueError,TypeError,IndexError,OverflowError,AttributeError):
        return {'intact':False}
