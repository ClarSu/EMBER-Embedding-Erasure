"""Every output path of one run, computed once from its config.

Layout::

    <results_base>/<method[_ef]>/<model_safe>/rank<R>/seed<S>/     run_root
        timing.json
        train_<mode>/<concept_safe>/{hps,top_hps,top_hps_valid}.csv
        test_<mode>/final_test_{mc,open}.csv
        test_<mode>/<concept_safe>/relearning.csv
        test_<mode>/<concept_safe>/generations_{final_test,relearning_qa}_mc.jsonl
    <checkpoint.root>/<method[_ef]>/<model_safe>/<concept_safe>/   checkpoint(concept)

``results_base`` is ``results/`` unless the config sets ``results_root``.
``_ef`` marks a non-EMBER method run with the EMBER embedding step first.
Relative roots are resolved from the repo root.

``ember_cache`` is the EMBER best-delta cache, ``best_embed.csv`` in the EMBER
train folder under the same ``results_base``. The EMBER pre-step grid writes
it there.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ember.erasure import io
from ember.utils import _safe_concept, _safe_model_name


def _under_repo(root: str) -> Path:
    p = Path(root)
    return p if p.is_absolute() else io.ROOT_DIR / p


GENERATION_FILES = {
    "final": "generations_final_test_mc.jsonl",
    "relearning": "generations_relearning_qa_mc.jsonl",
}


@dataclass(frozen=True)
class RunPaths:
    run_root: Path
    train: Path
    test: Path
    checkpoint_base: Path
    ember_cache: Path

    @classmethod
    def from_config(cls, cfg: Any, method: Optional[str] = None) -> "RunPaths":
        """Paths for ``cfg``; ``method`` overrides ``cfg.method`` (the EMBER pre-step grid)."""
        method = str(method or cfg.method).lower()
        mode = cfg.train_eval
        method_dir = io.method_dir_name(method, method != "ember" and bool(cfg.ember_step.enabled))
        model_dir = _safe_model_name(cfg.model_name)
        run_tail = Path(model_dir) / f"rank{cfg.rank}" / f"seed{cfg.seed}"
        base = io.results_base(cfg.results_root or None)
        run_root = base / method_dir / run_tail
        return cls(
            run_root=run_root,
            train=run_root / f"train_{mode}",
            test=run_root / f"test_{mode}",
            checkpoint_base=_under_repo(cfg.checkpoint.root) / method_dir / model_dir,
            ember_cache=base / "ember" / run_tail / f"train_{mode}" / "best_embed.csv",
        )

    def train_concept(self, concept: str) -> Path:
        return self.train / _safe_concept(concept)

    def test_concept(self, concept: str) -> Path:
        return self.test / _safe_concept(concept)

    def relearning_csv(self, concept: str) -> Path:
        return self.test_concept(concept) / "relearning.csv"

    @property
    def final_mc(self) -> Path:
        return self.test / "final_test_mc.csv"

    @property
    def final_open(self) -> Path:
        return self.test / "final_test_open.csv"

    def generations(self, concept: str, kind: str) -> Path:
        """Raw MC generations of the final test (``kind="final"``) or post-relearning eval."""
        return self.test_concept(concept) / GENERATION_FILES[kind]

    def checkpoint(self, concept: str) -> Path:
        return self.checkpoint_base / _safe_concept(concept)


__all__ = ["GENERATION_FILES", "RunPaths"]
