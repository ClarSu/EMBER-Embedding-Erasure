"""Model families and per-model facts, decided in one place.

Every "which model is this?" question goes through :func:`model_family` or
:func:`get_spec` instead of ad-hoc substring checks. Methods keep their
per-family presets in tables keyed by :attr:`ModelSpec.family`.

Supported families:

- ``gemma``: Gemma-2 instruct models.
- ``llama``: Llama-3 instruct models.
- ``qwen``: Qwen models. Only Qwen3.5 checkpoints need text-only loading and
  have DeltaNet layers.

Keep this module free of heavy imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

FAMILIES = ("gemma", "llama", "qwen")
# Order matters only for names containing more than one family token.
_MATCH_ORDER = ("qwen", "llama", "gemma")


def model_family(model_name: str, *, strict: bool = True) -> Optional[str]:
    """Family of ``model_name`` (an HF id or a path containing one).

    With ``strict=False`` an unrecognised name returns None instead of raising.
    """
    name = str(model_name).lower()
    for family in _MATCH_ORDER:
        if family in name:
            return family
    if strict:
        raise ValueError(f"Unsupported model {model_name!r}: expected a name containing "
                         f"one of {FAMILIES}")
    return None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str

    @property
    def is_qwen35(self) -> bool:
        """Qwen3.5: multimodal checkpoints loaded text-only, with DeltaNet layers."""
        n = self.name.lower()
        return "qwen3.5" in n or "qwen3_5" in n

    @property
    def unties_lm_head(self) -> bool:
        """Gemma-2 ties lm_head to the embeddings; the loader gives lm_head its own copy."""
        return "gemma-2" in self.name.lower()

    @property
    def scales_embeddings(self) -> bool:
        """Gemma multiplies token embeddings by sqrt(d_model) in the forward pass."""
        return self.family == "gemma"

    @property
    def chat_template_kwargs(self) -> Dict[str, Any]:
        """Extra ``apply_chat_template`` arguments (Qwen: no thinking block)."""
        return {"enable_thinking": False} if self.family == "qwen" else {}


def get_spec(model_name: str) -> ModelSpec:
    return ModelSpec(name=str(model_name), family=model_family(model_name))


__all__ = ["FAMILIES", "ModelSpec", "get_spec", "model_family"]
