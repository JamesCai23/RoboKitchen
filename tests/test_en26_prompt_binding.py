"""Check the English brief at the policy boundary. No simulated runs here."""
import pytest
from robokitchen.en26 import crepe_judge
from robokitchen.en26.decisions import verdict
from robokitchen.en26.registry import ROOT, FINAL, config
from robokitchen.en26.session import Preparation

workspace = pytest.mark.skipif(not (ROOT/FINAL/"selected.json").is_file(),
                               reason="requires mounted task workspace")


def test_shutdown_is_part_of_the_published_serving_instruction():
    original = "Slide the single plain pancake onto its plate."
    current = config("07C1")["public_edits"][original]
    assert current == original + " Switch off the hob."
    assert crepe_judge.CLAUSES["plate"] == current
    fields = {"goal": "Thin pancake with a pan turn", "plate": current}
    facts = {"goal": True, "plate": True}
    with pytest.raises(ValueError, match="absent from written task"):
        verdict({"goal": fields["goal"], "steps": [original]}, fields, facts, {})


@workspace
@pytest.mark.parametrize("task,phrase,field,limit", [
    ("01C1","on the toast","toast_servings",1),
    ("01C5","Fill the four toasted pittas","filled_pittas",4),
    ("02C1","in four portions","servings",4),
    ("02C5","spread some curd","toast_samples",1),
    ("07C1","Switch off the hob.","plated_pancakes",1),
    ("07C2","Take out the cinnamon stick","cinnamon_sticks_served",0),
    ("01P","at least 40 mm long","min_baton_length_mm",40),
    ("02E","at least 35 mm long","min_baton_length_mm",35),
    ("03E","at least 120 g","net_a_g",120),
    ("04E","eight strips of each colour","strip_count",16),
    ("04M","at least 95 mL","receiver_ml",95),
    ("04P","at least 25 g","remainder_a_g",25),
    ("05M","four bowls in the upper rack","upper_items",4),
    ("08M","at least 100 mL","jug_ml",100),
    ("09E","at least 20 mL","a_ml",20),
    ("09M","at least 30 mm","tray_spacing_mm",30),
    ("09P","at least 40 g of rice","min_rice_g",40),
    ("10P","at least 80 g","net_a_g",80),
])
def test_public_requirements_are_supported_by_the_task(task, phrase, field, limit):
    live, paused = (Preparation(task, mode) for mode in ("live", "paused"))
    assert live.text == paused.text
    assert phrase in " ".join(live.text.get("steps", [live.text.get("procedure", "")]))
    rules = live.evaluation_contract()
    groups = [rules["checkpoints"][-1], *rules.get("measurements",{}).get("ordered",[])]
    assert any(group["limits"].get(field, [None])[0] == limit for group in groups)


@workspace
def test_potato_salad_describes_both_serving_bowls():
    text = " ".join(Preparation("05C2","live").text["steps"])
    assert "small portion in a separate bowl" in text and "main portion in the serving bowl" in text
