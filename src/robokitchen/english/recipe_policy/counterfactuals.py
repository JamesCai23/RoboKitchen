"""Negative replays of a single, otherwise passing, measured observation stream.

The fixture never runs here. Each case changes observations in memory and sends
them back through the *same* recipe reviewer. The only stored data is a compact
numeric tape of independently reduced observations, never a modified trial.
"""
from array import array
from bisect import bisect_left
from functools import lru_cache
from math import isnan, nan
from itertools import islice
from .review import _rules, _met, review


# Explicit per-recipe perturbations. Clamp an observed channel, never invent a
# channel, insert a new sample, or silently turn a failed baseline into credit.
# Columns are key, process error and dish-specific near miss. "<" is a ceiling,
# ">" is a floor. These are test *inputs*, not the thresholds used for scoring.
CASES = """
01C1 spoon_contact_N>0.12 egg_set_frac>0.99
01C2 paste_particle_mm>8 chicken_coated_frac<0.70
01C3 melt_chocolate_g>200 chocolate_chunks_g<60
01C4 vapour_g_s<0 jam_C<103.5
01C5 face_b_contact_frac<0 both_faces_browned_count<3
02C1 chicken_pan_frac>0.95 rice_hydrated_frac<0.84
02C2 extraction_residue_in_sieve_frac<0.1 complete_bowl_count<1
02C3 fish_submerged_frac<0.1 crumb_coverage_frac<0.74
02C4 steam_batch_count<1 openable_bun_count<17
02C5 direct_heat_W>60 egg_lump_frac>0.06
03C1 beef_brown_frac<0 top_cheddar_g<44
03C2 coated_faces_count<1 peanut_centres_count<3
03C3 well_count<0 intact_yolk_count<3
03C4 oil_covered_fillets_count<3 min_core_opaque_frac<0.89
03C5 apple_slice_count<1 crumb_particle_count<39
04C1 min_oil_at_fill_C<22 puffed_count<7
04C2 creamed_air_frac<0 chip_count<4
04C3 bean_brine_pan_frac<0 retained_skin_frac>0.11
04C4 cream_pan_frac>0.9 reserved_pasta_water_ml<94
04C5 leek_prefry_s<0 fish_above_leeks_count<1
05C1 lid_cover_frac>0.9 golden_dumpling_count<7
05C2 potato_C>65 intact_chunk_frac<0.84
05C3 reserved_spice_frac<0 lentil_soft_frac<0.89
05C4 film_inside_frac>1 free_wine_ml>3.5
05C5 chilled_glass_count<0 mousse_air_frac<0.14
06C1 yogurt_pan_frac>0.9 chicken_cooked_frac<0.94
06C2 vented_count<0 sealed_lid_count<15
06C3 potato_pot_frac>0.9 beef_brown_frac<0.64
06C4 bath_depth_mm<0 custard_set_frac<0.64
06C5 cross_depth_mm<0 crumb_set_frac<0.89
07C1 face_b_contact_frac<0 both_faces_browned_count<11
07C2 lid_cover_frac<0 sauce_waste_g>11
07C3 wine_to_stock_delay_s<0 melted_cheese_frac<0.84
07C4 fork_contact_N<0 free_stock_ml>9
07C5 tray_oil_returned_ml<0 connected_fan_count<7
08C1 lid_lift_since_simmer_count>1 fish_skin_retained_frac>0.03
08C2 distinct_swirl_count<0 marbled_count<9
08C3 bread_turn_count<0 chicken_strip_count<11
08C4 initial_slurry_soy_ml<0 free_noodle_water_ml>11
08C5 chicken_vegetable_contact_N<0 roux_brown_frac<0.14
09C1 later_ladle_count<0 free_stock_ml>26
09C2 min_gap_mm<0 soft_centre_count<27
09C3 beef_wok_frac>0.9 wok_oil_ml>19
09C4 shellfish_pan_frac>0.95 cream_pan_ml<54
09C5 shell_C>70 sauce_drizzle_ml<7
10C1 bay_in_blender_g>1 post_blend_peak_C<84
10C2 tray_at_load_C<22 risen_count<7
10C3 spinach_pan_frac>0.9 sweet_potato_soft_frac<0.89
10C4 power_at_egg_pour_W>300 sauce_lump_frac>0.05
10C5 towel_coverage_frac<0 dimple_count<11
"""


@lru_cache(maxsize=1)
def cases():
    entries = {}
    for line in CASES.strip().splitlines():
        key, wrong, near = line.split()
        assert key not in entries
        rule = _rules()[key]
        entries[key] = {}
        for label, term in [('wrong_operation', wrong), ('task_near_miss', near)]:
            op = '<' if '<' in term else '>'
            name, raw = term.split(op)
            value = float(raw)
            stages = []
            for i, stage in enumerate(rule['stages'], 1):
                for test in stage['all_of']:
                    if name != test[0] or _met(test, {name: value}):
                        continue
                    if (test[1] == '=' or
                            (op == '<' and test[1] == '>=') or (op == '>' and test[1] == '<=')):
                        stages.append(i)
            if not stages:
                raise ValueError('perturbation absent or not adversarial: '+key+' '+term)
            entries[key][label] = (name, 'ceiling' if op == '<' else 'floor', value, stages)
    if set(entries) != set(_rules()):
        raise ValueError('missing negative cases')
    return entries


class Tape:
    """Record numeric observations once without retaining individual raw frames."""
    def __init__(self):
        self.time = array('d')
        self.columns = {}

    def observe(self, rows):
        for row in rows:
            s = row['signals']
            i = len(self.time)
            self.time.append(row['time_s'])
            for name in s:
                if name not in self.columns:
                    self.columns[name] = array('d', [nan])*i
            for name, dst in self.columns.items():
                dst.append(s.get(name, nan))
            yield row

    def rows(self):
        names = tuple(self.columns)
        for t, values in zip(self.time, zip(*self.columns.values())):
            yield {'time_s': t, 'signals': {k:v for k,v in zip(names,values) if not isnan(v)}}


def _reject(card, evidence, details, rows, target, outputs=None):
    altered = dict(evidence, rows=rows)
    if outputs is not None:
        altered['outputs'] = outputs
    trial = review(card['id'], altered)
    errors = trial['errors']
    # No credit for breaking the schema or a mere parsing error.
    details.update(rejected=bool(details['changed'] and not trial['passed']
                   and not any(s.startswith('invalid evidence') for s in errors)
                   and any(s.startswith(target) for s in errors)),
                   errors=errors, ordered_stages=len(trial['witnesses']))
    return details


def attach(result, tape, evidence):
    """Attach six controls only for a raw run with a passing unperturbed replay."""
    outcomes = result['observation_mutations'] = {}
    result['controls_passed'] = False
    result['controls_scope'] = 'in-memory perturbations of measured signals, not simulated failures'
    if not result.get('passed'):
        result['controls_skipped'] = 'baseline did not pass'
        return
    key = result['id']
    card = _rules()[key]
    audit = review(key, dict(evidence, rows=tape.rows()))
    if (not audit['passed'] or audit['witnesses'] != result['witnesses']
            or audit['samples'] != result['samples']):
        result['controls_skipped'] = 'unmodified tape could not reproduce the ordered baseline'
        return
    n = len(tape.time)
    reset = next(tape.rows())['signals']
    # Leave the optimistic lot ledger alone here. A favorable ledger may not
    # turn a repeated reset observation into a completed cooking process.
    frozen = (dict(time_s=t, signals=reset) for t in tape.time)
    count = sum(r['signals'] != reset for r in tape.rows())
    outcomes['no_action'] = _reject(card, evidence,
        dict(changed=count, action='repeat reset signals on the original clock'), frozen,
        'missing or short stage 1 ')
    # Stop one sample *before* the final non-release stage is first complete.
    # A short release tail alone is insufficient for a reliable early-stop test.
    previous = result['witnesses'][-2]
    idx = bisect_left(tape.time, previous['to_s'])
    outcomes['early_stop'] = _reject(card, evidence,
        dict(changed=n-idx, action='truncate before the penultimate milestone', end_s=tape.time[idx-1]),
        islice(tape.rows(), idx), 'missing or short stage %d ' % previous['stage'])

    for label,(name,direction,value,stages) in cases()[key].items():
        fn = min if direction == 'ceiling' else max
        details = dict(signal=name, bound=direction, value=value, stages=stages, changed=0)
        def clamp():
            for i, row in enumerate(tape.rows()):
                s = row['signals']
                if i and name in s:
                    v = fn(s[name], value)
                    if v != s[name]:
                        s[name] = v
                        details['changed'] += 1
                yield row
        outcomes[label] = _reject(card, evidence, details, clamp(),
                                   'missing or short stage %d ' % min(stages))

    # Preserve total output mass and use a lot required by this particular recipe.
    outputs = [dict(x) for x in evidence['outputs']]
    choices = [x for x in outputs if x['id'] in card['required_delivery_lots']]
    lot = max(choices, key=lambda d: d['served_g'])
    removed = lot['served_g']
    lot['retained_g'] += removed
    lot['served_g'] = 0.
    outcomes['missing_core_lot'] = _reject(card, evidence,
        dict(changed=int(removed>0), lot=lot['id'], rerouted_to_retained_g=removed),
        tape.rows(), 'missing core ingredient at service '+lot['id'], outputs)

    def rebound():
        for i, row in enumerate(tape.rows()):
            if i == n-1:
                row['signals']['support_fraction'] = 0.
            yield row
    outcomes['release_rebound'] = _reject(card, evidence,
        dict(changed=1, signal='support_fraction', at_s=tape.time[-1], value=0.),
        rebound(), 'missing or short stage %d ' % len(card['stages']))
    result['controls_passed'] = len(outcomes) == 6 and all(x['rejected'] for x in outcomes.values())
