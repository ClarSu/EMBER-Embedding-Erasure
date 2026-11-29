"""Tests for scripts/audit_hp_selection.py on a synthetic results tree (no torch)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "audit_hp_selection",
    Path(__file__).resolve().parents[1] / "scripts" / "audit_hp_selection.py")
audit_mod = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_mod  # dataclasses need the module registered
_SPEC.loader.exec_module(audit_mod)

KEYS = ["lr", "alpha", "steering", "setting_name"]


def _make_tree(root: Path, used_alpha: float) -> None:
    tree = root / "results" / "rmu" / "meta-llama_Llama-3.1-8B-Instruct" / "rank200" / "seed42"
    (tree / "train_mc" / "wmdp-cyber").mkdir(parents=True)
    (tree / "test_mc").mkdir(parents=True)
    cands = pd.DataFrame({
        "concept": ["wmdp-cyber"] * 3,
        "lr": [3e-4, 3e-4, 1e-4], "alpha": [100.0, 300.0, 300.0], "steering": [30.0] * 3,
        "setting_name": ["S3_lid11_L91011", "S3_lid11_L91011", "S2_lid9_L789"],
        "harmonic": [0.870, 0.818, 0.769],
        "harmonic_alpaca": [float("nan")] * 3,
        "qa_invalid": [0.92, 0.00, 0.15], "mmlu_invalid": [0.0, 0.0, 0.0],
    })
    cands.to_csv(tree / "train_mc" / "wmdp-cyber" / "top_hps_valid.csv", index=False)
    used = cands[cands["alpha"] == used_alpha].iloc[[0]]
    used.to_csv(tree / "test_mc" / "final_test_mc.csv", index=False)


class AuditTest(unittest.TestCase):
    def test_choices_per_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_tree(Path(tmp), used_alpha=300.0)  # the qa_invalid 0.00 cell was used
            rows = audit_mod.audit(Path(tmp), [0.1, 0.2, 1.0], lambda m: KEYS)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r.concept, r.source, r.rank_column),
                         ("wmdp-cyber", "top_hps_valid.csv", "harmonic"))
        by_limit = {c.limit: c for c in r.choices}
        self.assertAlmostEqual(by_limit[0.1].harmonic, 0.818)   # 0.92 and 0.15 excluded
        self.assertAlmostEqual(by_limit[0.2].harmonic, 0.818)   # 0.92 excluded
        self.assertAlmostEqual(by_limit[1.0].harmonic, 0.870)   # nothing excluded
        self.assertEqual(r.used.key, by_limit[0.2].key)
        self.assertTrue(r.affected)  # limit 1.0 would pick a different cell

    def test_unaffected_when_every_limit_agrees(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_tree(Path(tmp), used_alpha=300.0)
            rows = audit_mod.audit(Path(tmp), [0.1, 0.2], lambda m: KEYS)
        self.assertFalse(rows[0].affected)

    def test_table_marks_used_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_tree(Path(tmp), used_alpha=100.0)  # the broken cell was used
            df = audit_mod.to_frame(audit_mod.audit(Path(tmp), [0.2, 1.0], lambda m: KEYS))
        self.assertEqual(df.loc[0, "limit_1"], "= used")
        self.assertTrue(df.loc[0, "limit_0.2"].startswith("h=0.8180"))


if __name__ == "__main__":
    unittest.main()
