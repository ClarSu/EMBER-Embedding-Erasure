"""Save the unlearned model (weights, tokenizer, metadata) after the final-test apply step.

The evaluation summary next to it is written by :class:`ember.erasure.recorder.RunRecorder`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ember.erasure import log
from ember.erasure.config import RunConfig
from ember.erasure.recorder import write_json


def _checkpoint_populated(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(path.iterdir())


def save_unlearned_checkpoint(
        model: Any,
        tokenizer: Any,
        cfg: RunConfig,
        concept: str,
        out_dir: Path,
        *,
        hyperparameters: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Persist the post-unlearning model (and tokenizer) to ``out_dir``."""
    if not cfg.checkpoint.enabled:
        return None

    if _checkpoint_populated(out_dir) and not cfg.overwrite:
        log.info("checkpoint already exists at %s; skip save", out_dir)
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("saving unlearned checkpoint -> %s", out_dir)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    meta = {
        "method": cfg.method,
        "model_name": cfg.model_name,
        "concept": concept,
        "rank": cfg.rank,
        "seed": cfg.seed,
        "train_eval": cfg.train_eval,
        "hyperparameters": hyperparameters or {},
    }
    write_json(out_dir / "unlearned_checkpoints.json", meta)
    return out_dir


__all__ = ["save_unlearned_checkpoint"]
