"""Observable behaviour of every committed run config (golden-fixture probe).

``observe(path)`` returns what the code currently does with one config, using
only CPU work (no model is loaded):

  resolved    the fully resolved RunConfig (after load_yaml + validate)
  cells       the grid cells the method enumerates, in order
  keys        the resume key of each cell (as the pipeline builds it)
  paths       train / test / checkpoint folders for a reference concept
  columns     CSV column sets of the grid, validation and final-test stages
  data        SHA-256 of the exact forget / retain text (RMU, CRISP) for a few
              concepts, plus counts

This file is the *only* place allowed to follow internal API changes during
the Phase 2 refactor (renamed functions, moved modules). The fixtures it is
compared against (tests/golden/fixtures/) change only in commits that change
behaviour on purpose, and those commits say so.
"""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_CONCEPT = "Golf"
DATA_CONCEPTS = ("Golf", "Republic of Ireland", "wmdp-cyber")
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def run_config_paths() -> List[str]:
    """Committed YAMLs that are run configs (have a top-level ``method``)."""
    out = []
    for f in sorted(glob.glob(str(ROOT / "configs" / "**" / "*.yaml"), recursive=True)):
        d = yaml.safe_load(open(f)) or {}
        if isinstance(d, dict) and "method" in d:
            out.append(str(Path(f).relative_to(ROOT)))
    return out


def fixture_path(config_path: str) -> Path:
    return FIXTURE_DIR / (config_path.replace("/", "__").removesuffix(".yaml") + ".json")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and math.isnan(x):
        return "NaN"
    if isinstance(x, Path):
        return str(x)
    return x


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


def _count_texts(x: Any) -> int:
    """Number of strings in a (possibly nested / batched) list."""
    return 1 if isinstance(x, str) else sum(_count_texts(v) for v in x)


def _rel(p: Path) -> str:
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _data(cfg: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for concept in DATA_CONCEPTS:
        if cfg.method == "rmu":
            from ember.erasure.methods.rmu import _build_rmu_data
            forget, retain = _build_rmu_data(concept, cfg.rmu.min_len, cfg.rmu.max_len,
                                             cfg.rmu.batch_size, seed=int(cfg.seed),
                                             neutral_path=cfg.neutral_path)
        elif cfg.method == "crisp":
            from ember.erasure.methods.crisp import _build_crisp_data
            forget, retain = _build_crisp_data(concept, cfg.crisp.max_len, int(cfg.seed),
                                               neutral_path=cfg.neutral_path,
                                               truncate_len=int(cfg.crisp.truncate_len or 0))
        else:
            return out
        out[concept] = {"forget_sha256": _sha(forget), "retain_sha256": _sha(retain),
                        "n_forget": _count_texts(forget), "n_retain": _count_texts(retain)}
    return out


def observe(config_path: str) -> Dict[str, Any]:
    # RunConfig.validate() only checks that a Gemini key is *set* for open-QA
    # configs; nothing here calls Gemini.
    os.environ.setdefault("GOOGLE_API_KEY", "golden-fixture-placeholder")
    from ember.erasure import checkpoints, io
    from ember.erasure.config import load_yaml
    import ember.erasure.methods  # noqa: F401  (registers methods)
    from ember.erasure.methods.base import get
    from ember.erasure.pipeline import _hp_key

    cfg = load_yaml(ROOT / config_path)
    if not cfg.concepts:
        cfg.concepts = [REFERENCE_CONCEPT]
    cfg.validate()
    method = get(cfg.method)

    cells = [dict(c) for c in method.enumerate_hps(cfg)]
    key_cols = method.hp_key_columns()
    keys = []
    for c in cells:
        hp = dict(c)
        if method.name != "ember" and "delta_embed" not in hp:
            hp["delta_embed"] = 0.0  # as the pipeline does with the EMBER step off
        keys.append(list(_hp_key(hp, key_cols)))

    embed_suffix = method.name != "ember" and bool(cfg.ember_step.enabled)
    args = (method.name, cfg.model_name, cfg.rank, cfg.seed, cfg.train_eval)
    paths = {
        "train_dir": _rel(io.train_dir(*args, embed_step_enabled=embed_suffix,
                                       results_root=cfg.results_root or None)),
        "test_dir": _rel(io.test_dir(*args, embed_step_enabled=embed_suffix,
                                     results_root=cfg.results_root or None)),
        "checkpoint_dir": _rel(checkpoints.checkpoint_dir(cfg, REFERENCE_CONCEPT)),
    }
    columns = {
        "grid": io.full_columns_for(method.name, cfg.train_eval, is_test=False),
        "validate": io.validate_columns_for(method.name, cfg.train_eval),
        "final_test": io.full_columns_for(method.name, cfg.train_eval, is_test=True),
        "hp_key": list(key_cols),
    }
    return _jsonable({
        "config": config_path,
        "resolved": dataclasses.asdict(cfg),
        "cells": cells,
        "keys": keys,
        "paths": paths,
        "columns": columns,
        "data": _data(cfg),
    })
