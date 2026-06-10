"""Thin wrapper over mlx_lm for generating reports from a base model +/- LoRA adapter.

Kept separate from common.py so code paths that don't need MLX (e.g. scoring a
predictions file with the Claude judge) don't pay the heavy import.
"""
from __future__ import annotations

from typing import Any

from .common import build_messages

_DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"


def load_model(model: str = _DEFAULT_MODEL, adapter_path: str | None = None):
    """Return (model, tokenizer). adapter_path=None loads the plain base model."""
    from mlx_lm import load

    kwargs = {"adapter_path": adapter_path} if adapter_path else {}
    return load(model, **kwargs)


def generate_one(bundle, pack: dict[str, Any], max_tokens: int = 900,
                 temp: float = 0.3) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = bundle
    prompt = tokenizer.apply_chat_template(
        build_messages(pack), add_generation_prompt=True, tokenize=False
    )
    return generate(
        model, tokenizer, prompt=prompt, max_tokens=max_tokens,
        sampler=make_sampler(temp=temp), verbose=False,
    ).strip()


def predict_over(packs: list[dict[str, Any]], model: str = _DEFAULT_MODEL,
                 adapter_path: str | None = None, max_tokens: int = 900) -> list[str]:
    bundle = load_model(model, adapter_path)
    out = []
    for i, pack in enumerate(packs, 1):
        print(f"  [mlx] generating {i}/{len(packs)} ({pack['ticker']} {pack['period']})")
        out.append(generate_one(bundle, pack, max_tokens=max_tokens))
    return out
