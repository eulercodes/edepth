import pytest
import torch

from edepth import ModelConfig, edepth
from edepth.models import DPTDecoder, ViTEncoder, default_out_indices

from .conftest import TINY


@pytest.mark.parametrize("shape", [(1, 3, 64, 64), (2, 3, 96, 128), (1, 3, 70, 100), (1, 3, 33, 47)])
def test_output_matches_input_resolution(tiny_cfg, shape):
    """v1 returned a 14x14 map for a 224x224 input and only accepted exactly 224x224."""
    model = edepth(tiny_cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(*shape))
    assert out.shape == (shape[0], 1, shape[2], shape[3])
    assert torch.isfinite(out).all()


def test_encoder_returns_four_maps_on_the_patch_grid():
    enc = ViTEncoder("vit_tiny_patch16_224", pretrained=False)
    feats = enc(torch.randn(1, 3, 64, 96))
    assert len(feats) == 4
    for f, cls in feats:
        assert f.shape == (1, 192, 4, 6) and cls.shape == (1, 192)


def test_encoder_rejects_non_multiple_of_patch():
    with pytest.raises(ValueError, match="multiple of patch"):
        ViTEncoder("vit_tiny_patch16_224", pretrained=False)(torch.randn(1, 3, 60, 64))


def test_decoder_builds_a_real_pyramid():
    """Reassemble must produce strides p/4, p/2, p, 2p - the heart of DPT."""
    dec = DPTDecoder(in_dim=192, features=32, out_channels=(16, 32, 48, 64))
    feats = [(torch.randn(1, 192, 8, 8), torch.randn(1, 192)) for _ in range(4)]
    sizes = [r(f, c).shape[-2:] for r, (f, c) in zip(dec.reassemble, feats)]
    assert sizes == [(32, 32), (16, 16), (8, 8), (4, 4)]
    assert dec(feats, out_size=(128, 128)).shape == (1, 1, 128, 128)


def test_default_out_indices():
    assert default_out_indices(12) == (2, 5, 8, 11)
    assert default_out_indices(24) == (5, 11, 17, 23)


def test_bad_out_indices_rejected():
    with pytest.raises(ValueError):
        ViTEncoder("vit_tiny_patch16_224", pretrained=False, out_indices=(3, 2, 8, 11))
    with pytest.raises(ValueError):
        ViTEncoder("vit_tiny_patch16_224", pretrained=False, out_indices=(2, 5, 8, 12))


def test_unused_blocks_are_dropped_so_every_parameter_gets_a_gradient():
    cfg = ModelConfig(**{**TINY, "out_indices": (0, 1, 2, 3)})
    model = edepth(cfg)
    assert len(model.encoder.net.blocks) == 4
    model(torch.randn(1, 3, 64, 64)).sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []


def test_metric_output_is_inside_range_and_not_saturated(tiny_cfg):
    cfg = ModelConfig(**{**TINY, "mode": "metric", "min_depth": 0.5, "max_depth": 20.0})
    model = edepth(cfg).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.min() >= 0.5 - 1e-5 and out.max() <= 20.0 + 1e-5
    assert 0.5 < out.mean() < 20.0  # starts mid-range (geometric mean ~3.2), not stuck at a bound


@pytest.mark.parametrize("param", ["log", "linear"])
def test_metric_gradients_flow(param):
    model = edepth(ModelConfig(**{**TINY, "mode": "metric", "depth_param": param}))
    model(torch.randn(1, 3, 64, 64)).mean().backward()
    assert model.decoder.head3.weight.grad.abs().sum() > 0
    assert model.encoder.net.patch_embed.proj.weight.grad.abs().sum() > 0


def test_predict_resizes_and_restores_resolution(tiny_cfg):
    model = edepth(tiny_cfg)
    x = torch.randn(1, 3, 50, 70)
    out = model.predict(x, input_size=96)
    assert out.shape == (1, 1, 50, 70)
    flip = model.predict(x, input_size=96, flip_tta=True)
    assert flip.shape == out.shape and model.training  # train/eval mode restored


def test_flip_tta_is_symmetric(tiny_cfg):
    model = edepth(tiny_cfg).eval()
    x = torch.randn(1, 3, 64, 64)
    a = model.predict(x, flip_tta=True)
    b = model.predict(x.flip(-1), flip_tta=True).flip(-1)
    assert torch.allclose(a, b, atol=1e-4)


def test_param_groups_cover_everything_and_exempt_norms(tiny_cfg):
    model = edepth(tiny_cfg)
    groups = model.param_groups(1e-3, encoder_lr_mult=0.1, weight_decay=0.05)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    by_name = {g["name"]: g for g in groups}
    assert by_name["encoder"]["lr"] == pytest.approx(1e-4) and by_name["decoder"]["lr"] == pytest.approx(1e-3)
    assert by_name["encoder_nodecay"]["weight_decay"] == 0.0 and by_name["encoder"]["weight_decay"] == 0.05
    assert all(p.ndim <= 1 for p in by_name["decoder_nodecay"]["params"])


def test_frozen_encoder_gets_no_gradient(tiny_cfg):
    model = edepth(tiny_cfg)
    model.freeze_encoder(True)
    model(torch.randn(1, 3, 64, 64)).mean().backward()
    assert model.encoder.net.patch_embed.proj.weight.grad is None
    assert model.decoder.head3.weight.grad is not None


def test_checkpoint_roundtrip_is_weights_only_and_exact(tiny_cfg, tmp_path):
    model = edepth(tiny_cfg).eval()
    path = tmp_path / "m.pt"
    model.save(path)
    torch.load(path, weights_only=True)  # must not need arbitrary unpickling
    loaded = edepth.from_checkpoint(path).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert loaded.config.pretrained is False


def test_loading_a_foreign_file_gives_a_clear_error(tmp_path):
    torch.save({"model_state_dict": {}}, tmp_path / "v1.pth")
    with pytest.raises(ValueError, match="not an edepth v2 checkpoint"):
        edepth.from_checkpoint(tmp_path / "v1.pth")


def test_input_validation(tiny_cfg):
    model = edepth(tiny_cfg)
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 64, 64))
    with pytest.raises(ValueError):
        model(torch.randn(3, 64, 64))


def test_unknown_preset():
    with pytest.raises(ValueError, match="unknown preset"):
        edepth.from_preset("xl")


def test_presets_have_expected_encoder_dims():
    for name, dim in (("s", 384), ("b", 768), ("l", 1024)):
        model = edepth.from_preset(name, pretrained=False)
        assert model.encoder.embed_dim == dim and model.patch_size == 14
        del model
