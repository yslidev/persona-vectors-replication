"""Activation steering: add ``coef * vector`` to the residual stream after a decoder block.

Used both at inference time (steer the model's answers) and during fine-tuning
(preventative steering). Follows the original repo:
  * inference steering uses the raw (unnormalised) mean-difference vector;
  * training-time steering uses the unit-normalised vector (``normalize=True``).
"""
from __future__ import annotations

from contextlib import contextmanager

import torch

from .common import decoder_layers


def load_vector(path: str, layer: int, normalize: bool = False) -> torch.Tensor:
    v = torch.load(path, map_location="cpu")[layer].float()
    return v / v.norm() if normalize else v


@contextmanager
def steer(model, vector: torch.Tensor, layer: int, coef: float, positions: str = "all"):
    """Steer at persona-vector layer ``layer`` (hooks decoder block ``layer-1``).

    positions:
      "all"      add at every token (prompt + response). Used for training.
      "response" add only on generated tokens (decode steps), like the repo's default.
    """
    if coef == 0 or vector is None:
        yield
        return
    block = decoder_layers(model)[layer - 1]
    p = next(model.parameters())
    vec = (coef * vector).to(device=p.device, dtype=p.dtype)

    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if positions == "response" and hidden.shape[1] != 1:
            return output  # prefill pass over the prompt: leave untouched
        hidden = hidden + vec
        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
