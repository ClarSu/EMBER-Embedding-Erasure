"""Load the repository's ``.env`` file into the process environment.

Entry points must call :func:`load_env` before importing torch, transformers,
huggingface_hub or any ``ember`` module that pulls them in. Those libraries read
``HF_HOME`` / ``HUGGINGFACE_HUB_CACHE`` once, at import time, so cache paths set
in ``.env`` after that point are silently ignored.

Keep this module free of heavy imports.
"""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def load_env() -> bool:
    """Load ``<repo>/.env``; variables already set in the environment win.

    Returns True if the file existed and was loaded.
    """
    return load_dotenv(ENV_PATH, override=False)


__all__ = ["ENV_PATH", "load_env"]
