from ._schema import g, p, w

DATA = {
'01C1': p('pan', 1, 115, 73, 48, 15, 0, [
    g('butter', 10, 'f9df75', 3),
    g('two whisked eggs', 110, 'ffbc33', 1, 8),
    g('single cream', 90, 'fff6df', 2, 8)],
    [w(1,'whisk cream and eggs together'), w(2,'preheat empty pan',60),
     w(2,'melt butter without browning'), w(3,'first still interval after pouring',20),
     w(3,'lift and fold from base'), w(4,'next still interval',10),
     w(4,'fold again'), w(5,'finish softly set curds off heat'), w(6,'stir and plate')],
    dict(whisk='Combine both eggs and cream before pouring in one batch.',
         butter='Pour only after butter melts without browning.',
         folds='Measure quiescence from pour completion, then between tool strokes. Lift from the base.',
         carryover='Observe continued setting off heat and a final stir before plating soft curds.'),
    'Keep stirring continuously through the first twenty seconds and still reach the target temperature.',
    note='Clock begins when butter enters the preheated pan. Two 55 g eggs, six 15 ml spoons of cream and a 10 g knob. Mixing precedes the first still interval.'),
'07C1': p('pan', 12, 178, 92, 1440, 35, 1, [
    g('plain flour', 100, 'efdfc0', 1),
    g('two eggs', 110, 'f4c05f', 2),
    g('milk', 300, 'fff9e9', 3),
    g('batter oil', 14, 'efcf65', 4)],
    [w(1,'whisk smooth batter'), w(2,'rest batter',1800,optional=True), w(3,'wipe hot pan with oil'),
     w(4,'swirl a half ladle and set first face',60), w(4,'turn and cook second face',60),
     w(4,'keep completed pancakes warm'), w(5,'finish with lemon and sugar')],
    dict(batter='Use one whisked batch and debit each pour from its measured remaining mass.',
         spread='Swirl each pour thinly before setting. Do not place preformed rounds.',
         stack='Track twelve distinct rounds with both faces set in one supported stack.',
         garnish='Serve with lemon and sugar as required by this task.'),
    'Turn the same pancake twice while leaving another round cooked only on one face.',
    sides='5-6', batches=12,
    note='Interpret 60 s per side literally for 12 serial pancakes. This exceeds the 1200 s summary. Each portion uses about 43.67 g before evaporation. Extra oil belongs to the pan.'),
}
