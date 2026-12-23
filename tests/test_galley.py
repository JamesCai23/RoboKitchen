"""Room-level cooking regressions using a synthetic two-site kitchen. No USD or data."""

import pytest

from robokitchen.behaviors.appliances.galley import Batch, Galley, Pot


def portion(**changes):
    profile = {
        "grams": 40.0,
        "water": 0.88,
        "cp_J_gK": 3.8,
        "internal_W_K": 0.8,
        "contact_W_K": 2.2,
        "soft_Ks": 250.0,
        "brown_Ks": 180.0,
    }
    return {**profile, **changes}


def kitchen(kind="gas", water=0.0, ingredient=None):
    devices = {
        "kind": kind,
        "dials": ["left", "right"],
        "tap": "valve",
        "second_tap": {"id": "rinse", "rate_ml_s": 40.0},
        "oven": "door",
        "oven_dial": "bake",
        "hood": "fan",
        "washer": "hatch",
        "washer_dial": "cycle",
        "cold": ["upper", "lower"],
        "freezer": ["ice"],
        "stock": ["juice", "milk"],
        "vessels": {
            "pan": {"cp_J_kgK": 890.0, "conductivity_W_mK": 160.0},
            "pot": {"cp_J_kgK": 500.0, "conductivity_W_mK": 16.0, "lid": "cover"},
        },
    }
    plan = {
        "burners": [{"watts": 2000.0}, {"watts": 1200.0}],
        "water": {"tip": [0.0, 0.0, 1.2], "floor_z": 0.75, "rate_ml_s": 100.0},
    }
    return Galley(devices, plan, {"pot": 1.2, "pan": 0.8}, {"pot": water}, ingredient)


def run(room, seconds, settings=None, contacts=None, lids=(), **kw):
    """Replay measured control fractions at 10 Hz for fast deterministic probes."""
    for _ in range(round(seconds * 10)):
        room.advance(
            0.1, settings or {}, contacts or {}, {"pan": 1.0, "pot": 1.0}, lids, **kw
        )


@pytest.mark.parametrize(
    ("kind", "loaded_W", "empty_W"), [("gas", 480.0, 1000.0), ("induction", 840.0, 0.0)]
)
def test_hob_follows_support_and_loses_heat_when_removed(kind, loaded_W, empty_W):
    room = kitchen(kind)
    dial = {"left": 0.5, "right": 0.0}
    pot = room.pots["pot"]
    run(room, 20, dial, {"left": "pot"})
    assert room.power == [1000.0, 0.0]
    assert pot.heat_J == pytest.approx(20 * loaded_W)
    assert 22 < pot.handle < pot.base
    assert room.pots["pan"].base == 22
    peak = pot.base
    run(room, 10, dial, {"right": "pot"})
    assert room.power == [empty_W, 0.0]
    assert pot.heat_J == pytest.approx(20 * loaded_W)
    assert 22 < pot.base < peak
    run(room, 1, dial, {"left": "pan"})
    assert room.pots["pan"].watts == pytest.approx(loaded_W)
    assert pot.watts == 0


def test_boil_accounts_for_latent_heat_and_stops_when_dry():
    # With both nodes at 100 C there is no handle exchange on the first tick.
    pot = Pot(500.0, 0.15, water_g=2.0, base=100.0, handle=100.0)
    vapor = pot.advance(0.5, 1400.0, lid=False, upright=1.0)
    assert vapor > 0
    assert vapor * 2257 == pytest.approx((1400 - 2.5 * (100 - 22)) * 0.5)
    assert pot.base == pytest.approx(100)
    for _ in range(50):
        pot.advance(0.1, 1400.0, False, 1.0)
    assert pot.steam_g == pytest.approx(2.0)
    assert pot.water_g == 0
    assert pot.base > 100
    assert pot.advance(0.1, 1400.0, False, 1.0) == 0


def test_tilted_vessel_cannot_spill_more_than_it_holds():
    pot = Pot(500.0, 0.15, water_g=80.0)
    pot.advance(0.1, 0, False, 1.0)
    assert pot.escaped_g == 0
    pot.advance(0.1, 0, False, 0.2)
    assert 0 < pot.escaped_g < 80
    assert pot.water_g + pot.escaped_g == pytest.approx(80)
    for _ in range(15):
        pot.advance(0.1, 0, False, -1.0)
    assert pot.water_g == 0 and pot.escaped_g == pytest.approx(80)


def test_matching_lid_reduces_cooling():
    covered, bare = kitchen(water=200.0), kitchen(water=200.0)
    for room in covered, bare:
        room.pots["pot"].base = 93.0
    run(covered, 90, lids={"pot"})
    run(bare, 90, lids={"pan"})
    assert 22 < bare.pots["pot"].base < covered.pots["pot"].base < 93


def test_hood_removes_smoke_and_water_vapor_without_heating_the_pans():
    vented, still = kitchen(water=100.0), kitchen(water=100.0)
    for room, fan in [(vented, 1.0), (still, 0.0)]:
        room.pots["pan"].base = 190.0
        room.pots["pot"].base = 100.0
        run(room, 8, {"fan": fan, "right": 1.0}, {"right": "pot"})
        assert room.pots["pan"].heat_J == 0
    assert vented.captured > 0
    assert still.captured == 0
    assert 0 < vented.smoke < still.smoke
    assert 0 < vented.humidity_g < still.humidity_g
    assert vented.pots["pot"].steam_g == pytest.approx(still.pots["pot"].steam_g)


def test_closed_oven_heats_rack_and_opening_cools_air_first():
    closed, opened = kitchen(), kitchen()
    for room in closed, opened:
        run(room, 180, {"bake": 0.8})
        assert 22 < room.rack_C < room.oven_C
        assert room.oven_J == pytest.approx(2900 * 0.8 * 180)
    run(opened, 30, {"door": 1.0})
    run(closed, 30)
    assert opened.oven_C < closed.oven_C
    assert opened.oven_C < opened.rack_C < closed.rack_C
    assert opened.oven_J == closed.oven_J


def test_dishwasher_interlock_reservoir_limit_and_idle_cooling():
    room = kitchen()
    run(room, 10, {"cycle": 1.0, "hatch": 0.5})
    run(room, 10, {"cycle": 0.1})
    assert room.wash_s == room.wash_ml == 0
    run(room, 320, {"cycle": 1.0})
    assert room.wash_s == pytest.approx(320.0)
    assert room.wash_ml == pytest.approx(3500.0)
    hot = room.wash_C
    assert 22 < hot <= 60
    run(room, 10, {"cycle": 1.0, "hatch": 1.0})
    assert 22 < room.wash_C < hot
    assert room.wash_s == pytest.approx(320.0)


def test_either_fridge_door_admits_air_independently_of_freezer():
    room = kitchen()
    run(room, 90, {"lower": 1.0})
    assert 4 < room.cold_C < 22
    assert room.ice_C == pytest.approx(-18, abs=0.02)
    hot = room.cold_C
    run(room, 180, {"ice": 1.0})
    assert 4 < room.cold_C < hot
    assert 15 < room.ice_C < 22
    cooled = room.cold_C
    run(room, 60, {"upper": 1.0})
    assert room.cold_C > cooled
    assert room.ice_C < 15


def test_retrieved_item_warms_and_recools_independently_of_remaining_stock():
    room = kitchen()
    run(room, 0.1, stock_inside={"juice": True, "milk": True})
    assert room.goods == pytest.approx({"juice": 4.0, "milk": 4.0}, abs=1e-4)
    run(room, 180, stock_inside={"juice": False, "milk": True})
    warm = room.goods["juice"]
    assert 4 <= room.goods["milk"] < warm < 22
    run(room, 180, stock_inside={"juice": True, "milk": True})
    assert room.goods["milk"] < room.goods["juice"] < warm


def test_sink_has_flight_delay_overflow_and_a_conservative_drain():
    room = kitchen()
    taps = {"valve": 0.5, "rinse": 1.0}
    run(room, 0.1, taps, drain=False)
    assert room.supplied == pytest.approx(9.0)
    assert room.volume == room.spill == room.drained == 0
    run(room, 110, taps, drain=False)
    run(room, 1, drain=False)
    assert room.water_flow == 0
    assert room.volume == pytest.approx(9000.0)
    assert room.spill > 0
    assert room.spill + room.volume == pytest.approx(room.supplied)
    run(room, 60)
    assert room.volume == 0
    assert room.drained == pytest.approx(9000.0)
    assert room.drained + room.spill == pytest.approx(room.supplied)


def test_primary_tap_fills_cold_water_into_a_hot_pot_and_excess_reaches_basin():
    room = kitchen()
    pot = room.pots["pot"]
    pot.base = 80.0
    run(room, 15, {"valve": 1.0}, caught="pot", drain=False)
    run(room, 1, caught="pot", drain=False)
    assert 18 < pot.base < 40
    assert pot.water_g == pytest.approx(1200.0)
    assert room.volume == pytest.approx(300.0)
    assert pot.water_g + room.volume == pytest.approx(room.supplied)


def test_food_contact_transfers_equal_and_opposite_heat():
    loaded, empty = kitchen(ingredient=portion()), kitchen()
    for room in loaded, empty:
        room.pots["pan"].base = 130.0
        run(room, 0.1, dish="pan")
    pan = loaded.pots["pan"]
    missing = (empty.pots["pan"].base - pan.base) * 0.88 * pan.capacity
    assert missing > 0
    assert missing == pytest.approx(loaded.food.received)
    assert loaded.pots["pot"].base == 22
    received = loaded.food.received
    run(loaded, 10)
    assert loaded.food.received == received
    assert loaded.food.seconds == pytest.approx(0.1)


def test_material_progression_from_softening_through_browning_to_char():
    food = Batch(portion())
    water = food.water_g
    for source in (80.0, 145.0, 225.0):
        for _ in range(1200):
            food.advance(0.1, source, False)
        assert food.core < food.surface < source
        if source == 80:
            assert 0 < food.soft < 1
            assert food.brown == food.char == 0
            assert food.water_g == water
        elif source == 145:
            assert food.brown > 0
            assert food.char == 0
            assert 0 < food.water_g < water
        else:
            assert 0 < food.char <= 1
    assert food.seconds == pytest.approx(360.0)


def test_wet_contact_transfers_heat_without_drying_and_respects_material_rates():
    wet, dry, slow = Batch(portion()), Batch(portion()), Batch(portion(soft_Ks=1000.0))
    for _ in range(1300):
        for batch in (wet, dry, slow):
            batch.advance(0.1, 99.0, batch is not dry)
    assert wet.core > dry.core
    assert wet.water_g > dry.water_g
    assert wet.brown == wet.char == 0
    assert 0 < slow.soft < wet.soft <= 1
