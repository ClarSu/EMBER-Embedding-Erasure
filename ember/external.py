"""Imports from the git submodules under ``external/``, in one place.

The submodules are not installed packages; some import their own modules
by bare name (``from crisp import CRISP``, ``from rmu.utils import ...``),
so their folders must be on ``sys.path``. Each function below adds exactly
the paths its submodule needs, when the method first uses it, then imports
and returns what the caller needs. A submodule that is not checked out
raises an ImportError that says how to fetch it.

The snmf submodule's packages (``factorization``, ``llm_utils``) are
installed by ``pip install -e .`` (see pyproject.toml);
:func:`use_local_snmf` puts this checkout's copy first.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "external"


def _require(folder: str) -> Path:
    base = EXTERNAL / folder
    if not base.is_dir() or not any(base.iterdir()):
        raise ImportError(f"Submodule external/{folder} is not checked out. "
                          f"Run: git submodule update --init external/{folder}")
    return base


def _add_paths(paths: List[Path], *, first: bool = False) -> None:
    for p in (reversed(paths) if first else paths):
        s = str(p)
        if s in sys.path:
            continue
        if first:
            sys.path.insert(0, s)
        else:
            sys.path.append(s)


def _use(folder: str, *subdirs: str) -> None:
    base = _require(folder)
    # ROOT makes ``external.<folder>`` importable as a namespace package.
    _add_paths([ROOT, base] + [base / s for s in subdirs])


def crisp() -> SimpleNamespace:
    """CRISP training API: ``CRISP``, ``CRISPConfig``, ``unlearn_lora``, ``UnlearnConfig``."""
    _use("CRISP", "crisp")
    from external.CRISP.crisp.crisp import CRISP, CRISPConfig  # type: ignore
    from external.CRISP.crisp.unlearn import UnlearnConfig, unlearn_lora  # type: ignore
    return SimpleNamespace(CRISP=CRISP, CRISPConfig=CRISPConfig,
                           unlearn_lora=unlearn_lora, UnlearnConfig=UnlearnConfig)


def crisp_sae_classes() -> Tuple[Any, Any, Any]:
    """``(JumpReLUSAE, QwenScopeTopkSae, TopkSae)`` from CRISP's SAE module."""
    _use("CRISP", "crisp")
    from external.CRISP.crisp.sae import JumpReLUSAE, QwenScopeTopkSae, TopkSae  # type: ignore
    return JumpReLUSAE, QwenScopeTopkSae, TopkSae


def wmdp_run_rmu() -> Any:
    """``run_rmu`` from the official WMDP RMU implementation."""
    _use("wmdp", "rmu")
    from external.wmdp.rmu.unlearn import run_rmu  # type: ignore
    return run_rmu


def pisces_editor() -> Any:
    """The PISCES ``editor`` module (``Concept``, ``Feature``, ``unlearn_concept``)."""
    _use("PISCES")
    from external.PISCES import editor  # type: ignore
    return editor


def use_local_snmf() -> None:
    """Put this checkout's ``external/snmf`` first, ahead of any installed copy."""
    _add_paths([ROOT, _require("snmf")], first=True)


__all__ = ["crisp", "crisp_sae_classes", "pisces_editor", "use_local_snmf", "wmdp_run_rmu"]
