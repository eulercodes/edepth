"""Opt-in smoke test with REAL pretrained DINOv2 weights (needs network access).

Skipped by default; run with ``pytest -m network`` (the weekly workflow does).
"""

import pytest
import torch

from edepth import edepth

pytestmark = pytest.mark.network


def test_pretrained_dinov2_small_forward():
    model = edepth.from_preset("s", pretrained=True).eval()
    x = torch.randn(1, 3, 224, 252)  # not square, multiple of 14
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 1, 224, 252)
    assert torch.isfinite(y).all()


def test_pretrained_weights_differ_from_random_init():
    pre = edepth.from_preset("s", pretrained=True)
    rnd = edepth.from_preset("s", pretrained=False)
    w_pre = pre.encoder.net.blocks[0].attn.qkv.weight
    w_rnd = rnd.encoder.net.blocks[0].attn.qkv.weight
    assert not torch.allclose(w_pre, w_rnd)
