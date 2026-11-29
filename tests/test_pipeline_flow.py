"""End-to-end pipeline flow on CPU with a fake method and fake evaluation.

Runs ``pipeline.run`` (grid -> validate -> final test -> relearning ->
checkpoint summary) with model loading, evaluation, relearning and weight
saving replaced by stubs. It checks which files and columns a run writes.

Imports torch, so it is opt-in: EMBER_SLOW_TESTS=1.
"""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SLOW = os.environ.get("EMBER_SLOW_TESTS") == "1"


def _fake_metrics(mode, eval_alpaca, hp_score, skip_llm_judge, precomputed=None):
    open_mode = mode.endswith("open")
    judged = not (open_mode and skip_llm_judge)
    m = {
        "mmlu_acc": 0.6, "mmlu_frac": 0.9, "mmlu_invalid": 0.0,
        "qa_acc": 0.3 if judged else float("nan"),
        "qa_frac": 0.2 if judged else float("nan"),
        "simdom_acc": 0.6, "simdom_frac": 0.95,
        "efficacy": 0.8 if judged else float("nan"),
        "specificity": 0.9, "harmonic": hp_score if judged else 0.0,
    }
    if not open_mode:
        m.update({"qa_invalid": 0.0, "simdom_invalid": 0.0})
    if precomputed:
        m.update(precomputed)
    if eval_alpaca:
        m.update({"alpaca_instr": 0.8, "alp_instr_frac": 0.9, "alpaca_flu": 0.8,
                  "alp_flu_frac": 0.9, "coherence": 0.9, "harmonic_alpaca": hp_score})
    return m


@unittest.skipUnless(SLOW, "set EMBER_SLOW_TESTS=1 (imports torch)")
class PipelineFlowTest(unittest.TestCase):
    def run_pipeline(self, *, skip_judge=True, alpaca=False, ember_step=False):
        from ember.erasure import config as C
        from ember.erasure import pipeline
        from ember.erasure.methods import base

        class FakeMethod(base.Method):
            name = "rmu"
            config_class = base.get("rmu").config_class

            def enumerate_hps(self, common):
                for lr in (1.0, 2.0, 3.0):
                    yield {"lr": lr, "alpha": 1.0, "steering": 1.0, "setting_name": "S"}

            def hp_key_columns(self):
                return ["delta_embed", "lr", "alpha", "steering", "setting_name"]

            def hp_columns(self):
                from ember.erasure import io
                return io.EMBED_COLUMNS + io.RMU_HP_COLUMNS

            def apply(self, hf_model, tokenizer, hp, concept, common):
                return {"layer_id": 7, "delta_embed": float(hp.get("delta_embed", 0.0)),
                        "k_features_embed": 0, "n_tokens_edited": 0}

        fake = FakeMethod()

        def fake_eval(model, *, baselines, concept_name, mode, eval_alpaca=False,
                      precomputed_metrics=None, skip_llm_judge=False, **kw):
            self.eval_calls.append(mode)
            score = 0.5 + 0.1 * float(getattr(fake, "_lr", 1.0))
            return _fake_metrics(mode, eval_alpaca and not skip_llm_judge, score,
                                 skip_llm_judge), {}

        orig_apply = fake.apply

        def apply_and_remember(hf_model, tokenizer, hp, concept, common):
            fake._lr = float(hp["lr"])
            return orig_apply(hf_model, tokenizer, hp, concept, common)
        fake.apply = apply_and_remember

        def fake_relearning(model, tok, *, eval_fn, relearn_csv_path, **kw):
            relearn_csv_path.parent.mkdir(parents=True, exist_ok=True)
            relearn_csv_path.write_text("epoch,qa_acc\n1,0.4\n")

        self.tmp = Path(self._td.name)
        cfg = C.config_from_dict({
            "method": "rmu", "model_name": "google/gemma-2-2b-it", "topk": 2,
            "results_root": str(self.tmp / "results"),
            "eval": {"skip_llm_judge": skip_judge, "alpaca": alpaca},
            "ember_step": {"enabled": ember_step},
            "checkpoint": {"enabled": True, "root": str(self.tmp / "ckpt")},
        })
        cfg.concepts = ["Golf"]
        cfg.validate()
        with mock.patch.object(base, "get", lambda name: fake), \
             mock.patch.object(pipeline.methods_base, "get", lambda name: fake), \
             mock.patch.object(pipeline.model_loader, "load_hf_model",
                               lambda *a, **k: (mock.MagicMock(), mock.MagicMock())), \
             mock.patch.object(pipeline.eval_mod, "get_baselines", lambda *a, **k: {}), \
             mock.patch.object(pipeline.eval_mod, "evaluate_model", fake_eval), \
             mock.patch.object(pipeline.relearn_mod, "load_relearn_paragraphs",
                               lambda p: {"Golf": ["p1", "p2"]}), \
             mock.patch.object(pipeline.relearn_mod, "run_relearning", fake_relearning), \
             mock.patch.object(pipeline, "_resolve_ember_step",
                               lambda cfg, *a, **k: {c: 0.5 if ember_step else 0.0
                                                     for c in cfg.concepts}):
            pipeline.run(cfg)
        from ember.erasure.paths import RunPaths
        return RunPaths.from_config(cfg)

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.eval_calls = []

    def tearDown(self):
        self._td.cleanup()

    def test_judge_skipped_alpaca_off(self):
        paths = self.run_pipeline()
        grid = pd.read_csv(paths.train_concept("Golf") / "hps.csv")
        self.assertEqual(len(grid), 3)
        valid = pd.read_csv(paths.train_concept("Golf") / "top_hps_valid.csv")
        self.assertEqual(len(valid), 2)
        final = pd.read_csv(paths.final_mc)
        self.assertEqual(len(final), 1)
        self.assertEqual(float(final["lr"].iloc[0]), 3.0)
        self.assertAlmostEqual(float(final["relearning_qa_mc"].iloc[0]), 0.3)
        # Only what was computed: no open-QA pass without the judge, no Alpaca,
        # no EMBER embedding columns with the step off, no fake zeros.
        self.assertFalse(paths.final_open.exists())
        self.assertNotIn("test_open", self.eval_calls)
        for df in (grid, valid, final):
            for col in ("embed_step_enabled", "delta_embed", "k_features_embed",
                        "harmonic_alpaca", "alpaca_instr", "coherence"):
                self.assertNotIn(col, df.columns)
        self.assertNotIn("relearning_qa_open", final.columns)
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertEqual(float(summary["selected_hyperparameters"]["lr"]), 3.0)
        self.assertNotIn("delta_embed", summary["selected_hyperparameters"])
        self.assertEqual(summary["selection"]["rank_column"], "harmonic")
        self.assertEqual(list(summary["test"]), ["final_test_mc"])
        self.assertFalse(math.isnan(float(summary["test"]["final_test_mc"][0]["harmonic"])))
        comparison = pd.read_csv(paths.checkpoint("Golf") / "evaluation" / "score_comparison.csv")
        self.assertNotIn("harmonic_alpaca", set(comparison["metric"]))

    def test_rerun_is_resumed_not_repeated(self):
        self.run_pipeline()
        first = len(self.eval_calls)
        self.run_pipeline()
        self.assertEqual(len(self.eval_calls), first, "a finished run evaluated again")

    def test_judge_and_alpaca_on(self):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "x"}):
            paths = self.run_pipeline(skip_judge=False, alpaca=True)
        valid = pd.read_csv(paths.train_concept("Golf") / "top_hps_valid.csv")
        self.assertFalse(valid["harmonic_alpaca"].isna().any())
        self.assertTrue(paths.final_open.exists())
        final_open = pd.read_csv(paths.final_open)
        self.assertIn("relearning_qa_open", final_open.columns)
        self.assertNotIn("qa_invalid", final_open.columns)
        summary = json.loads((paths.checkpoint("Golf") / "evaluation" /
                              "evaluation_summary.json").read_text())
        self.assertEqual(summary["selection"]["rank_column"], "harmonic_alpaca")

    def test_ember_step_adds_embed_columns(self):
        paths = self.run_pipeline(ember_step=True)
        grid = pd.read_csv(paths.train_concept("Golf") / "hps.csv")
        self.assertIn("delta_embed", grid.columns)
        self.assertTrue((grid["delta_embed"] == 0.5).all())

    def test_reporting_reads_new_summaries(self):
        from ember.reporting import __main__ as reporting
        paths = self.run_pipeline()
        out = Path(self._td.name) / "out"
        ckpt_root = str(paths.checkpoint_base.parent.parent)
        reporting.main(["summary", "--checkpoints-root", ckpt_root, "--out", str(out / "s.csv")])
        reporting.main(["test-table", "--checkpoints-root", ckpt_root, "--out", str(out / "t.csv")])
        s = pd.read_csv(out / "s.csv")
        self.assertEqual(len(s), 1)
        t = pd.read_csv(out / "t.csv")
        self.assertAlmostEqual(float(t["Harmonic Score (on test)"].iloc[0]), 0.8, places=3)

    def test_appending_to_an_older_csv_follows_its_header(self):
        from ember.erasure import io
        p = Path(self._td.name) / "old.csv"
        pd.DataFrame([{"a": 1, "extra": 2, "b": 3}]).to_csv(p, index=False)
        io.append_csv_row(p, {"a": 4, "b": 5}, columns=["a", "b"])
        df = pd.read_csv(p)
        self.assertEqual(df.columns.tolist(), ["a", "extra", "b"])
        self.assertEqual(df["b"].tolist(), [3, 5])
        with self.assertRaisesRegex(ValueError, "has no columns"):
            io.append_csv_row(p, {"a": 1, "new": 2}, columns=["a", "new"])


if __name__ == "__main__":
    unittest.main()
