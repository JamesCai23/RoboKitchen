import json
import unittest
from unittest.mock import patch

from robokitchen.en26.metrics import PROTOCOL, outcome, progress, settings, summary, time_report
from robokitchen.en26.registry import IDS, config, public_text, read, resolve


class TestBindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = resolve()

    def test_inventory(self):
        self.assertEqual(set(self.rows), set(IDS))
        self.assertEqual(sum(r["lots"] for r in self.rows.values()), 571)
        self.assertEqual(sum("C" in k for k in self.rows), 50)
        for task, row in self.rows.items():
            self.assertEqual(row["station"], f"scenes/en26/{task}/station.json")
            self.assertNotIn("reset", row["progress_milestones"])
            self.assertTrue(row["budget"]["wall_budget_s"] >= row["release_s"])
            self.assertNotIn("timeout_s", row["budget"])
            self.assertEqual(row["budget"]["simulation_budget_s"], 10800)

    def test_public_fields(self):
        for task, row in self.rows.items():
            text = public_text(row)
            if "C" in task:
                self.assertEqual(set(text), {"goal", "batch", "start", "ingredients", "steps"})
                self.assertEqual(len(text["ingredients"]), row["lots"])
                for item in text["ingredients"]:
                    self.assertFalse(set(item) - {"name", "unit", "quantity", "estimated", "preparation"})
            else:
                self.assertEqual(set(text), {"goal", "start", "procedure"})
            self.assertNotRegex(json.dumps(text), r"authority/|workspaces/|solver|_count|checkpoint|negative_cases")

    def test_replacements_and_override(self):
        shrimp = public_text(self.rows["01C3"])
        self.assertEqual(shrimp["goal"], "Garlic butter shrimp")
        self.assertEqual(shrimp["ingredients"][0], dict(name="shrimp", quantity=14, unit="count"))
        self.assertIn("raw", shrimp["start"])
        self.assertIn("10 min", " ".join(shrimp["steps"]))
        rice = public_text(self.rows["09C1"])
        items = {i["name"]: i["quantity"] for i in rice["ingredients"]}
        self.assertEqual((items["parmesan"], items["mascarpone"]), (20, 30))
        self.assertIn("seven slices", str(public_text(self.rows["05C4"])))
        self.assertIn("425 mL", public_text(self.rows["02P"])["procedure"])
        self.assertEqual(self.rows["06M"]["release_s"], 5)

    def test_mixed_version_refused(self):
        key = "09C1"
        for field in ("revision", "build", "station"):
            changed = dict(config(key), **{field: "older"})
            def change_one(path):
                return changed if path.name == "config.json" else read(path)
            with patch("robokitchen.en26.registry.read", side_effect=change_one):
                with self.assertRaises(ValueError):
                    resolve(tasks=[key])

    def test_matching_clocks(self):
        for task in IDS:
            live, paused = (settings(task, mode) for mode in ("live", "paused"))
            self.assertTrue(live.pop("advance_during_deliberation"))
            self.assertFalse(paused.pop("advance_during_deliberation"))
            self.assertEqual(live, paused)
            self.assertEqual(live["review_s"], 600)
        for sim, ok in [(89.999, False), (90, True), (110, True), (110.001, False)]:
            report = time_report("01C3", "live", simulation_s=sim, wall_s=100, inference_s=50)
            self.assertEqual(report["rtf_in_band"], ok)
        report = time_report("01C3", "paused", simulation_s=100, wall_s=2000, inference_s=1900)
        self.assertIsNone(report["rtf_in_band"])
        self.assertFalse(report["wall_over"])
        self.assertFalse(report["simulation_over"])
        self.assertNotIn("inference_over", report)

    def test_diagnostics(self):
        for key, row in self.rows.items():
            evidence = dict.fromkeys(row["progress_milestones"], True)
            self.assertEqual(progress(key, evidence), 1.0)
            self.assertEqual(outcome(key, success=False, witnesses=evidence)["reward"], 0)
            self.assertEqual(outcome(key, success=True, timeout=True, witnesses=evidence)["reward"], 0)
            with self.assertRaises(ValueError):
                progress(key, {"phase": 1})
            with self.assertRaises(ValueError):
                progress(key, {})
            self.assertEqual(progress(key, dict.fromkeys(evidence, False)), 0.0)

    def test_aggregation(self):
        # Kitchen 01 gets 50% success and kitchen 02 gets 100%.
        ids = ["01P", "01C3", "02P"]
        panel = [dict(seed=s, task=k, reward=int(k != "01C3"), progress=0.5)
                 for s in [0, 1] for k in ids]
        stats = summary(panel, seeds=[0, 1], tasks=ids)
        self.assertEqual(stats["overall"]["success_pct"], 75)
        self.assertEqual(stats["overall"]["progress_pct"], 50)
        for wrong in (panel[:-1], panel + panel[:1], panel[:-1] + [dict(panel[-1], reward=None)]):
            with self.assertRaises(ValueError):
                summary(wrong, seeds=[0, 1], tasks=ids)
        subset = PROTOCOL["development_ablation"]["task_ids"]
        self.assertEqual(len(subset), len(set(subset)))
        self.assertTrue(set(subset) <= set(IDS))
