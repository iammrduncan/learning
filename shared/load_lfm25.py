"""Shared pinned loader for LiquidAI/LFM2.5-230M used by Track 2 & Track 3 scripts.

Attributes `tok` and `model` are loaded lazily via PEP 562 module `__getattr__`:
- `from load import tok` downloads/loads only the tokenizer (~2 MB).
- `from load import tok, REPO, REV` avoids loading a duplicate bfloat16 model
  when a script loads its own dtype (e.g. float16 or float32).
- `from load import tok, model` loads both tokenizer and bfloat16 model in eval mode.
"""

from __future__ import annotations

REPO = "LiquidAI/LFM2.5-230M"
REV = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"

_CACHE: dict[str, object] = {}


def get_tokenizer():
    """Return the cached pinned AutoTokenizer for LiquidAI/LFM2.5-230M."""
    if "tok" not in _CACHE:
        from transformers import AutoTokenizer

        _CACHE["tok"] = AutoTokenizer.from_pretrained(REPO, revision=REV)
    return _CACHE["tok"]


def get_model(dtype=None):
    """Return the pinned AutoModelForCausalLM in eval mode (default: bfloat16)."""
    import torch
    from transformers import AutoModelForCausalLM

    if dtype is None:
        dtype = torch.bfloat16
    key = f"model:{dtype}"
    if key not in _CACHE:
        _CACHE[key] = AutoModelForCausalLM.from_pretrained(
            REPO, revision=REV, dtype=dtype
        ).eval()
    return _CACHE[key]


def __getattr__(name: str):
    if name == "tok":
        return get_tokenizer()
    if name == "model":
        return get_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
