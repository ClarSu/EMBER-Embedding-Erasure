"""Unit tests for ember.erasure.selection (pure pandas, no model needed).

Run from the repo root:  python -m unittest discover -s tests -t .
"""
import math
import unittest

import pandas as pd

from ember.erasure import selection
from ember.erasure.selection import SelectionError

NAN = math.nan


def _validate_rows(harmonic, harmonic_alpaca):
    """Validation-style rows; lr gives a deterministic tie-break order."""
    return pd.DataFrame({
        "lr": [1e-5 * (i + 1) for i in range(len(harmonic))],
        "harmonic": harmonic,
        "harmonic_alpaca": harmonic_alpaca,
    })


class RankColumnTest(unittest.TestCase):
    def test_rank_column_follows_alpaca_setting(self):
        self.assertEqual(selection.rank_column(True), "harmonic_alpaca")
        self.assertEqual(selection.rank_column(False), "harmonic")


class TopkTest(unittest.TestCase):
    def test_alpaca_off_all_nan_ranks_by_harmonic_not_first_row(self):
        # Alpaca off: harmonic_alpaca exists but is all NaN. The best row by
        # harmonic is the third one; the first row by tie-break order is not it.
        df = _validate_rows([0.5, 0.6, 0.9, 0.7], [NAN] * 4)
        top = selection.topk(df, k=1, primary=selection.rank_column(False))
        self.assertAlmostEqual(top.iloc[0]["harmonic"], 0.9)

    def test_old_behaviour_would_have_picked_first_row(self):
        # Documents the bug: ranking by an all-NaN column degenerates to the
        # tie-break order, i.e. the first row. selection.topk refuses instead.
        df = _validate_rows([0.5, 0.6, 0.9, 0.7], [NAN] * 4)
        legacy = df.sort_values(["harmonic_alpaca", "lr"], ascending=[False, True],
                                kind="mergesort").iloc[0]
        self.assertAlmostEqual(legacy["harmonic"], 0.5)
        with self.assertRaises(SelectionError):
            selection.topk(df, k=1, primary="harmonic_alpaca")

    def test_alpaca_on_partially_missing_raises(self):
        # Rows from an Alpaca-on and an Alpaca-off run mixed in one CSV.
        df = _validate_rows([0.5, 0.6, 0.9], [0.4, NAN, NAN])
        with self.assertRaises(SelectionError):
            selection.topk(df, k=1, primary=selection.rank_column(True))

    def test_alpaca_on_fully_filled_ranks_by_harmonic_alpaca(self):
        df = _validate_rows([0.9, 0.6, 0.5], [0.3, 0.8, 0.4])
        top = selection.topk(df, k=1, primary="harmonic_alpaca")
        self.assertAlmostEqual(top.iloc[0]["harmonic_alpaca"], 0.8)

    def test_ties_broken_by_smaller_lr(self):
        df = _validate_rows([0.7, 0.7, 0.7], [NAN] * 3)
        top = selection.topk(df, k=2, primary="harmonic")
        self.assertEqual(list(top["lr"]), [1e-5, 2e-5])

    def test_noop_zero_rows_are_rankable_with_alpaca_off(self):
        # No-op cells are written with explicit zeros (harmonic_alpaca 0.0 even
        # when Alpaca is off); ranking by harmonic must still work.
        df = _validate_rows([0.0, 0.8], [0.0, NAN])
        top = selection.topk(df, k=1, primary="harmonic")
        self.assertAlmostEqual(top.iloc[0]["harmonic"], 0.8)


class EmbedDeltaTest(unittest.TestCase):
    def _grid(self, harmonic, harmonic_alpaca):
        return pd.DataFrame({"delta_embed": [0.1, 1.0, 10.0],
                             "harmonic": harmonic, "harmonic_alpaca": harmonic_alpaca})

    def test_judge_skipped_picks_best_delta_by_harmonic(self):
        # Regression: a missing harmonic_alpaca used to be read as 0, which
        # forced delta_embed to 0 (embedding step silently off).
        grid = self._grid([0.2, 0.9, 0.4], [NAN, NAN, NAN])
        row = selection.pick_best_embed_delta(grid, selection.rank_column(False))
        self.assertEqual(row["delta_embed"], 1.0)

    def test_all_zero_scores_force_delta_zero(self):
        grid = self._grid([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        row = selection.pick_best_embed_delta(grid, "harmonic_alpaca")
        self.assertEqual(row["delta_embed"], 0.0)

    def test_missing_scores_raise(self):
        grid = self._grid([0.2, 0.9, 0.4], [0.5, NAN, 0.1])
        with self.assertRaises(SelectionError):
            selection.pick_best_embed_delta(grid, "harmonic_alpaca")

    def test_ties_prefer_smaller_delta(self):
        grid = self._grid([0.9, 0.9, 0.4], [NAN] * 3)
        row = selection.pick_best_embed_delta(grid, "harmonic")
        self.assertEqual(row["delta_embed"], 0.1)


if __name__ == "__main__":
    unittest.main()
