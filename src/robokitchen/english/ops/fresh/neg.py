"""Single-action physical counterexamples for the fresh operations.

patch() changes only the execute callable of one action. All observations and
scores still come from the unmodified sensor and judging paths. Omitted picks
leave the actual body on its original support. Nothing is hidden or deleted.
"""
from functools import partial
from inspect import signature

VERSION='fresh-neg-01'
# (command override, instruction given to the same actuator, expected evidence)
_CASES={
'01P':({'rinse_knives':False},'Stow both cutters after cutting without rinsing them.',
       'Both knife rinse totals stay zero. Residue exceeds the terminal limit.'),
'02E':({'leave_on_board':'Round0_11'},'Leave the last carrot coin on the board when loading the lower tray.',
       'Lower load has 11 rounds. The twelfth is still on the cutting board.'),
'03E':({'leave_on_board':'Slice0_00'},'Keep one edible squash wedge on the board when moving the portions.',
       'Five wedges against six. The lighter net weight is short by 45 g.'),
'03P':({'second_spin_rad_s':8.4},'Run the second batch with the speed control at 8.4 rad/s.',
       'The second basket never sustains 150 rpm. The first spin and the intervening drain are unchanged.'),
'04E':({'leave_on_board':'Slice1_00'},'Leave one yellow lobe on the board and deliver all of the red strips.',
       'Seven yellow strips are split unevenly across the two platters.'),
'04P':({'wipe':False},'After returning the sealed source packs, omit the mat wipe.',
       'No cleaning stroke. Soil on the preparation mat remains above the terminal limit.'),
'05E':({'blot':False},'After salting and draining, go directly to plating without the absorbent pad.',
       'No sheet pressure or uptake is measured during drying.'),
'05P':({'close_both':False},'Seal box A only. Leave the second cap in its rack.',
       'Box B has no seated lid or clip contacts.'),
'06P':({'cross_aisle':False},'Lift the complete tray and set it back on its loading shelf.',
       'The rear pass receives neither of the two loaded bowls.'),
'07P':({'leave_on_board':'Spear7'},'Leave one trimmed spear on the board during kit allocation.',
       'One basket has three spears instead of four.'),
'08P':({'clean_rinse':False},'Return the prewashed produce directly to the board without the clean rinse.',
       'Clean rinse volume is zero and measured cutter contacts occur before the second wash.'),
'09P':({'leave_on_platter':'Rice2_8'},'Omit one 30 g rice pickup for the middle box before closing all three.',
       'The middle order is underweight and one rice portion stays on its supply platter.'),
'10P':({'return_both':False},'Return only box A to the refrigerator and shut the door.',
       'The second box stays on its scale, outside the marked cold shelf.'),
}
metadata={key:dict(trigger=trigger,failure=failure) for key,(_,trigger,failure) in _CASES.items()}
METADATA=metadata


def patch(key,action):
    """Install an execution-only command change on a new positive trial instance."""
    if getattr(action,'key',key)!=key:raise ValueError('Mismatched action and counterexample')
    options=_CASES[key][0]
    method=action.execute
    if isinstance(method,partial):raise ValueError('Execution override already present')
    signature(method).bind(None,**options)
    selected=options.get('leave_on_board') or options.get('leave_on_platter')
    if selected is not None and selected not in action.names:raise ValueError('Missing pickup '+selected)
    action.execute=partial(method,**options)
    return action
