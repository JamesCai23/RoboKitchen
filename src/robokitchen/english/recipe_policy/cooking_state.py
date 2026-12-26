"""Private, Kit-free cooking state audit over normalized sensor readings.

The input rows use simulated seconds, grams, joules, degrees Celsius and
fractions in [0, 1]. A caller supplies an internal recipe key and observed
signals. No file, video, controller result or intervention flag is consulted.
A thermal criterion alone is not a recipe verdict or evidence of safe food.
"""
from math import isfinite
from typing import NamedTuple, Optional


class Criterion(NamedTuple):
    stage: int
    signal: str
    minimum: float
    maximum: Optional[float]
    dwell_s: float


# Engineering bounds, owned by the private task judge. Each row names one
# challenge that the corresponding process must distinguish. In particular,
# raw meat is not inferred from an oven setting or a worker failure flag.
CRITERIA = {
    '01C1': Criterion(9, 'egg_set_frac', 0.58, 0.98, 1),
    '01C2': Criterion(6, 'sauce_C', 75, None, 510),
    '01C3': Criterion(4, 'oven_effective_C', 155, 185.0, 2100),
    '01C4': Criterion(4, 'jam_C', 95, None, 300),
    '01C5': Criterion(4, 'pan_C', 90, None, 175),
    '02C1': Criterion(1, 'pan_C', 95, None, 300),
    '02C2': Criterion(1, 'broth_C', 82, None, 290),
    '02C3': Criterion(7, 'face_a_min_contact_s', 250, None, 0.1),
    '02C4': Criterion(7, 'min_steam_contact_s', 465, None, 0.1),
    '02C5': Criterion(3, 'whisk_loaded_s', 300, None, 0.1),
    '03C1': Criterion(5, 'oven_effective_C', 205, 235.0, 1450),
    '03C2': Criterion(3, 'min_face_contact_s', 175, None, 0.1),
    '03C3': Criterion(2, 'sauce_C', 85, None, 460),
    '03C4': Criterion(3, 'min_core_opaque_frac', 0.9, None, 0.1),
    '03C5': Criterion(4, 'oven_effective_C', 175, 205.0, 2050),
    '04C1': Criterion(4, 'oven_effective_C', 215, 245.0, 1180),
    '04C2': Criterion(3, 'bake_contact_s', 1750, None, 0.1),
    '04C3': Criterion(3, 'covered_simmer_s', 5300, None, 0.1),
    '04C4': Criterion(4, 'cream_peak_C', 80, None, 0.1),
    '04C5': Criterion(2, 'potato_roast_s', 1180, None, 0.1),
    '05C1': Criterion(4, 'oven_effective_C', 185, 215.0, 1450),
    '05C2': Criterion(1, 'water_C', 93, None, 1170),
    '05C3': Criterion(3, 'soup_C', 85, None, 875),
    '05C4': Criterion(6, 'oven_effective_C', 185, 215.0, 1750),
    '05C5': Criterion(1, 'chocolate_liquid_frac', 0.95, None, 0.1),
    '06C1': Criterion(4, 'sauce_C', 83, None, 1470),
    '06C2': Criterion(4, 'oven_effective_C', 205, 235.0, 890),
    '06C3': Criterion(2, 'pan_C', 80, None, 290),
    '06C4': Criterion(3, 'oven_effective_C', 165, 195.0, 1770),
    '06C5': Criterion(3, 'oven_effective_C', 185, 215.0, 1780),
    '07C1': Criterion(6, 'sugar_plate_frac', 0.9, None, 1),
    '07C2': Criterion(2, 'braise_C', 78, None, 5320),
    '07C3': Criterion(1, 'pan_C', 75, None, 580),
    '07C4': Criterion(1, 'stock_C', 65, None, 0.1),
    '07C5': Criterion(3, 'oven_effective_C', 185, 215.0, 1450),
    '08C1': Criterion(2, 'rice_C', 82, None, 585),
    '08C2': Criterion(4, 'oven_effective_C', 165, 195.0, 2080),
    '08C3': Criterion(2, 'pan_C', 95, None, 235),
    '08C4': Criterion(1, 'wok_C', 100, None, 460),
    '08C5': Criterion(2, 'oven_effective_C', 175, 205.0, 4750),
    '09C1': Criterion(2, 'rice_C', 75, None, 0.1),
    '09C2': Criterion(4, 'oven_effective_C', 175, 205.0, 470),
    '09C3': Criterion(4, 'sauce_C', 85, None, 115),
    '09C4': Criterion(4, 'soup_C', 75, None, 55),
    '09C5': Criterion(2, 'oven_effective_C', 125, 155.0, 3540),
    '10C1': Criterion(2, 'pan_C', 75, None, 575),
    '10C2': Criterion(4, 'oven_effective_C', 205, 235.0, 585),
    '10C3': Criterion(3, 'sauce_C', 80, None, 1470),
    '10C4': Criterion(2, 'pancetta_brown_frac', 0.3, None, 0.1),
    '10C5': Criterion(5, 'oven_effective_C', 205, 235.0, 1175),
}
# Oven, pan and wok temperatures are eligible only with the food in place.
_LOADED = {'oven_effective_C': 'closed_loaded_oven_frac', 'pan_C': 'pan_food_frac',
           'wok_C': 'pan_food_frac'}
_REQUIRED_LOAD = {'01C5': ('face_a_contact_frac',.8), '02C1': ('chicken_pan_frac', .85), '06C3': ('mushroom_pan_frac', .85),
                  '07C3': ('onion_pan_frac', .90), '07C4': ('stock_in_grain_ml',180.),
                  '08C4': ('pork_wok_frac', .85),
                  '10C1': ('aromatic_pan_frac', .90)}
# Selected food-level channels for which low or high *material state* can
# be judged. Other IDs retain exposure-only labels until those sensors exist.
_MARKERS = {
    '01C1': ('egg_set_frac', 'egg_brown_frac', 'egg_mean_C', 'egg_plate_frac'),
    '03C4': ('min_core_opaque_frac', 'salmon_char_frac', 'least_brown_frac',
             'min_fillet_core_C', 'max_fillet_core_C', 'flake_displacement_mm',
             'salmon_served_count', 'oil_covered_fillets_count'),
    '07C1': ('sugar_plate_frac', 'lemon_plate_frac', 'distinct_pancake_count', 'intact_pancake_count',
             'both_faces_browned_count', 'min_pancake_C', 'min_crepe_set_frac',
             'min_face_brown_frac', 'max_face_brown_frac', 'min_face_contact_s',
             'max_face_contact_s', 'holding_oven_s'),
    '07C4': ('grain_hydrated_frac', 'stock_in_grain_ml', 'free_stock_ml'),
    '05C5': ('chocolate_liquid_frac', 'chocolate_C'),
    '01C5': ('intact_patty_count','both_faces_browned_count','filled_pitta_count',
             'face_a_min_contact_s','face_b_min_contact_s','sides_served_frac'),
    '08C4': ('pork_cooked_frac','pork_browned_frac','pork_stirred_frac','noodle_coated_frac'),
    '04C5': ('fish_opaque_count','fish_core_min_C','potato_soft_frac','potato_roast_s'),
    '10C5': ('rosemary_in_dimple_count','crumb_set_frac','loaf_brown_frac','dimple_count'),
    '04C3': ('covered_simmer_s','longest_stir_gap_s','lentil_soft_frac','uncovered_reduction_s'),
}


def _valid(name, value):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"non-numeric cooking observation {name}")
    if name.endswith(('_fraction', '_frac')) and not 0 <= value <= 1:
        raise ValueError(f"invalid fraction {name}")
    if name.endswith('_count') and (value < 0 or value % 1):
        raise ValueError(f"invalid count {name}")
    if name.endswith(('_s', '_W', '_mm', '_ml', '_g')) and value < 0:
        raise ValueError(f"negative observation {name}")
    return value


def _classify(key, last, criterion_met):
    """Never label a dish cooked by thermometer or elapsed time alone."""
    if key == '03C4':
        if 'min_core_opaque_frac' not in last or 'salmon_char_frac' not in last:
            return 'unobserved'
        if last['salmon_char_frac'] > .03:
            if last['min_core_opaque_frac'] < .90:
                return 'overbrowned_surface_and_underdone_core'
            return 'burnt' if last.get('least_brown_frac', -1) >= .85 else 'overbrowned'
        if last['min_core_opaque_frac'] < .90:
            return 'underdone_core'
        if last.get('flake_displacement_mm', -1) < 2:
            return 'opaque_flaking_unverified'
        return 'opaque_and_flaking'
    if key == '01C1':
        if 'egg_set_frac' not in last or 'egg_brown_frac' not in last:
            return 'unobserved'
        if last['egg_brown_frac'] > .10:
            return 'overbrowned'
        if last['egg_set_frac'] > .98:
            return 'over_set'
        return 'under_set' if last['egg_set_frac'] < .58 else 'soft_set'
    if key == '07C1':
        if not last.get('distinct_pancake_count') or 'min_crepe_set_frac' not in last:
            return 'unobserved'
        if last.get('max_face_brown_frac', -1) > .90:
            return 'overbrowned'
        if last['min_crepe_set_frac'] < .84:
            return 'under_set'
        if last.get('min_face_brown_frac', -1) < .07:
            return 'both_faces_unconfirmed'
        if last.get('min_pancake_C', -1) < 35:
            return 'cooled'
        if last['distinct_pancake_count'] != 12:
            return 'partial_batch_set_and_browned'
        return 'set_and_browned'
    if key == '01C5' and last.get('intact_patty_count')==4:
        if 'both_faces_browned_count' in last:
            return 'both_faces_browned' if last['both_faces_browned_count']==4 else 'incomplete_browning'
    if key == '04C5' and 'fish_opaque_count' in last and 'potato_soft_frac' in last:
        if last['fish_opaque_count']!=2:
            return 'incomplete_fillet_opacity'
        return 'opaque_and_potatoes_soft' if last['potato_soft_frac']>=.90 else 'potato_softness_unconfirmed'
    if key == '10C5' and 'crumb_set_frac' in last and 'loaf_brown_frac' in last:
        if last['crumb_set_frac']<.90:
            return 'crumb_under_set'
        return 'set_and_browned' if last['loaf_brown_frac']>=.25 else 'pale_crust'
    if key == '07C4' and 'grain_hydrated_frac' in last:
        return 'under_hydrated' if last['grain_hydrated_frac'] < .90 else 'hydrated'
    if key == '05C5' and 'chocolate_liquid_frac' in last:
        return 'partly_melted' if last['chocolate_liquid_frac'] < .95 else 'melted'
    if criterion_met is None:
        return 'unobserved'
    return 'heating_step_observed' if criterion_met else 'insufficient_heating_step'


class CookingState:
    """Constant-space, single pass audit. No file-system or package dependencies."""
    def __init__(self, key):
        self.key = key
        self.rule = CRITERIA[key]
        self.start = self.last_time = self.window = self.release = self.period = None
        self.max_window = self.energy = self.loaded_s = 0.
        self.minimum = self.maximum = self.first_seen = self.last_seen = None
        self.count = self.observed = 0
        self.milestones = {}
        self.loaded_last = False
        self.last = {}
        self.first = {}
        self.peak_core_C = self.peak_surface_C = self.peak_brown = None

    def add(self, row):
        t = _valid('time_s', row['time_s'])
        s = row['signals']
        if not isinstance(s, dict):
            raise ValueError('missing cooking observations')
        dt = t - self.last_time if self.last_time is not None else 0.
        if self.last_time is None:
            if t != 0:
                raise ValueError('cooking observations must start at zero')
        else:
            if self.period is None:
                self.period = .05 if abs(dt-.05) <= 1.e-5 else .1
            if abs(t-self.count*self.period) > 1.e-5:
                raise ValueError('cooking observations must use one continuous 10 or 20 Hz clock')
        self.last_time = t
        self.count += 1
        power = _valid('active_power_W', s['active_power_W'])
        for field in ('support_fraction', 'unheld_fraction', 'max_speed_m_s'):
            if field in s:
                _valid(field, s[field])
        self.energy += power*dt
        self.last = {name: _valid(name, s[name]) for name in _MARKERS.get(self.key, ()) if name in s}
        for name in ('food_core_C', 'food_surface_C', 'food_brown_frac',
                     'food_set_frac', 'food_vapor_g'):
            if name in s:
                self.last[name] = _valid(name, s[name])
        if self.count == 1:
            self.first = self.last.copy()
        if self.key=='03C4':
            events=(('all_opaque_s',self.last.get('min_core_opaque_frac',-1.)>=.90),
                    ('first_excess_browning_s',self.last.get('salmon_char_frac',-1.)>.03),
                    ('all_severely_browned_s',self.last.get('least_brown_frac',-1.)>=.85),
                    ('all_served_s',self.last.get('salmon_served_count',0)==4),
                    ('all_flaking_s',self.last.get('flake_displacement_mm',-1.)>=2.))
            for event,reached in events:
                if reached:
                    self.milestones.setdefault(event,t)
        for name, attr in (('food_core_C', 'peak_core_C'), ('food_surface_C', 'peak_surface_C'),
                           ('food_brown_frac', 'peak_brown')):
            if name in self.last:
                x = self.last[name]
                v = getattr(self, attr)
                if v is None or x > v:
                    setattr(self, attr, x)
        # A passing oven temperature with an empty or partly seated tray does
        # not count. For cookware require some actual food in the vessel.
        name = self.rule.signal
        context = _LOADED.get(name)
        eligible = True
        if context:
            eligible = context in s and _valid(context, s[context]) > 0
            if eligible and context == 'closed_loaded_oven_frac':
                eligible = s[context] == 1
        if self.key in _REQUIRED_LOAD:
            kind, minimum = _REQUIRED_LOAD[self.key]
            eligible = eligible and kind in s and _valid(kind, s[kind]) >= minimum
        if self.key=='08C4':
            eligible=eligible and 'vegetable_wok_frac' in s and _valid('vegetable_wok_frac',s['vegetable_wok_frac'])<=.02
        if name in s:
            _valid(name, s[name])
        valid = eligible and name in s
        if self.loaded_last and valid:
            self.loaded_s += dt
        self.loaded_last = valid
        if valid:
            v = s[name]
            self.observed += 1
            if self.first_seen is None:
                self.first_seen = t
            self.last_seen = t
            self.minimum = v if self.minimum is None else min(self.minimum, v)
            self.maximum = v if self.maximum is None else max(self.maximum, v)
            if (v >= self.rule.minimum and
                    (self.rule.maximum is None or v <= self.rule.maximum)):
                if self.start is None:
                    self.start = t
                if t-self.start > self.max_window:
                    self.max_window = t-self.start
                    self.window = [self.start, t]
            else:
                self.start = None
        else:
            self.start = None
        released = (power == 0 and s.get('support_fraction') == 1
                    and s.get('unheld_fraction') == 1 and
                    s.get('max_speed_m_s', 1.) <= .02)
        if released:
            if self.release is None:
                self.release = t
        else:
            self.release = None

    def observe(self, rows):
        for row in rows:
            self.add(row)
            yield row

    def report(self):
        t = self.last_time
        released = t-self.release if self.release is not None else 0.
        met = self.max_window+1.e-6 >= self.rule.dwell_s if self.observed else None
        if self.key in ('01C1', '07C1') and self.observed:
            met = self.start is not None and t-self.start+1.e-6 >= self.rule.dwell_s
        raw = None
        burnt = None
        if met is not None:
            # A high excursion can fail a two-sided band. Do not turn it
            # into proof of undercooking. Work from the actual lower bound.
            raw = not met
            if self.rule.maximum is not None and self.maximum > self.rule.maximum:
                raw = False
        if self.key == '03C4':
            opaque = self.last.get('min_core_opaque_frac')
            char = self.last.get('salmon_char_frac')
            raw = None if opaque is None else opaque < .90
            burnt = None if char is None else char > .03
        elif self.key == '07C1':
            sugar = self.last.get('sugar_plate_frac')
            raw = None if sugar is None else sugar < .90
        elif self.key == '01C1':
            setting = self.last.get('egg_set_frac')
            raw = None if setting is None else setting < .58
        target={'07C1':'withheld_sugar','01C1':'insufficient_setting',
                '03C4':'underdone_core'}.get(self.key,'process_shortfall')
        observed=_classify(self.key,self.last,met)
        reason=target if raw else None
        if burnt:
            reason='overbrowned_surface_and_underdone_core' if raw else 'excessive_browning'
        elif self.key=='01C1' and observed in ('over_set','overbrowned'):
            reason=observed
        elif not raw and met is False and self.rule.maximum is not None:
            reason='insufficient_time_in_band'
        return dict(
            failure_type=reason, registered_raw_failure=target, first_observed_s=self.milestones.copy(),
            id=self.key, state=observed,
            scope='measured cooking state only', samples=self.count, end_s=t, dt_s=self.period,
            initial=self.first, terminal=self.last,
            criterion=dict(self.rule._asdict(), observed_samples=self.observed,
                first_seen_s=self.first_seen, last_seen_s=self.last_seen,
                observed_min=self.minimum, observed_max=self.maximum,
                longest_window_s=self.window, longest_dwell_s=round(self.max_window, 6),
                observed_duration_s=round(self.loaded_s, 6), met=met),
            target_failure_observed={'raw': raw, 'burnt': burnt},
            peak_min_core_C=self.peak_core_C, peak_max_surface_C=self.peak_surface_C,
            peak_brown_frac=self.peak_brown,
            released_s=round(released, 6), appliance_energy_J=round(self.energy, 6))


def cooking_state(key, rows):
    """Convert independently measured, timestamped readings into a state record."""
    state = CookingState(key)
    for row in rows:
        state.add(row)
    return state.report()


def evaluate_contrast(key, state, mode, *, complete, ordinary_rejected, independent_rejected,
                      mechanisms_ok, target_reached):
    """Assess a process challenge, independently of approval or pair matching.

    `target_reached` means the challenged operation was actually attempted and
    observed to completion. This must come from contact and delivery evidence.
    The dispatch label selects the question only after the state is measured.
    """
    if key not in CRITERIA or mode not in ('raw', 'burnt') or (mode == 'burnt' and key != '03C4'):
        raise ValueError('unregistered cooking challenge')
    if state.get('id') != key:
        raise ValueError('cross-recipe state')
    tests = dict(
        completed=complete is True,
        measured_target=state['target_failure_observed'].get(mode) is True,
        ordinary_rejection=ordinary_rejected is True,
        independent_rejection=independent_rejected is True,
        mechanics=mechanisms_ok is True,
        attempted=target_reached is True,
        stable_release=state.get('released_s', 0) >= 1. - 1.e-6,
    )
    if key == '03C4':
        terminal = state['terminal']
        tests.update(
            complete_fillet_batch=terminal.get('salmon_served_count') == 4,
            coated=terminal.get('oil_covered_fillets_count') == 4,
            isolated_failure=(state['target_failure_observed'].get('burnt' if mode == 'raw' else 'raw') is False),
        )
        if mode == 'burnt':
            # Crossing the recipe's 0.03 upper limit is a measured excess.
            # Calling the whole batch burnt needs the distinct intervention goal.
            tests['all_four_severely_browned'] = terminal.get('least_brown_frac', -1.) >= .85
    if key == '07C1':
        t = state['terminal']
        tests.update(complete_batch=t.get('distinct_pancake_count') == 12,
                     set_and_browned=state.get('state') == 'set_and_browned',
                     intact=t.get('intact_pancake_count') == 12,
                     both_faces=t.get('both_faces_browned_count') == 12,
                     lemon_present=t.get('lemon_plate_frac', 0) >= .9,
                     warm=t.get('min_pancake_C', 0) >= 35)
    if key == '01C1':
        tests['served_eggs'] = state['terminal'].get('egg_plate_frac', 0) >= .9
    return dict(
        id=key, mode=mode, rejection_observed=all(tests.values()), checks=tests,
        target='excessive_browning' if mode == 'burnt' else state.get('registered_raw_failure',state['failure_type']),
        failed_checks=[name for name, ok in tests.items() if not ok],
    )
