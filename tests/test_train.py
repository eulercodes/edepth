import math

import pytest
import torch

from edepth import EDepth
from edepth.config import config_from_dict, config_to_dict
from edepth.evaluate import evaluate
from edepth.train import Trainer, lr_lambda, make_target


def test_make_target_relative_is_disparity_with_invalid_zero():
    depth = torch.tensor([[[[0.0, 2.0, 4.0]]]])
    mask = depth > 0
    assert make_target(depth, mask, "relative").flatten().tolist() == [0.0, 0.5, 0.25]
    assert torch.equal(make_target(depth, mask, "metric"), depth)


def test_lr_schedule_shape():
    f = lambda s: lr_lambda(s, 100, 10, "cosine", 0.01)  # noqa: E731
    assert f(0) < f(9) <= 1.0 and f(10) == pytest.approx(1.0)
    assert f(100) == pytest.approx(0.01) and f(55) < f(20)
    assert lr_lambda(100, 100, 10, "poly", 0.01) == pytest.approx(0.01)


def test_training_reduces_loss_and_improves_metrics_relative(exp_cfg):
    exp_cfg.train.epochs = 12
    t = Trainer(exp_cfg)
    before = evaluate(t.model, t.val_loader, exp_cfg.model, exp_cfg.data, t.device)
    result = t.fit()
    hist = result["history"]
    assert hist[-1]["train/loss"] < 0.6 * hist[0]["train/loss"]
    after = evaluate(t.model, t.val_loader, exp_cfg.model, exp_cfg.data, t.device)
    assert after["abs_rel"] < before["abs_rel"] and after["d1"] >= before["d1"]
    assert (t.out_dir / "best.pt").exists() and (t.out_dir / "last.pt").exists()
    assert len(list(t.out_dir.glob("epoch_*.pt"))) <= exp_cfg.train.keep_last


def test_metric_mode_trains(exp_cfg):
    d = config_to_dict(exp_cfg)
    d["model"].update(mode="metric", min_depth=0.1, max_depth=10.0)
    d["loss"] = {"terms": {"silog": 1.0}}
    d["train"]["epochs"] = 15
    cfg = config_from_dict(type(exp_cfg), d)
    t = Trainer(cfg)
    before = evaluate(t.model, t.val_loader, cfg.model, cfg.data, t.device)
    t.fit()
    after = evaluate(t.model, t.val_loader, cfg.model, cfg.data, t.device)
    assert after["abs_rel"] < before["abs_rel"]


def test_resume_continues_exactly_where_it_stopped(exp_cfg):
    exp_cfg.train.epochs = 2
    t1 = Trainer(exp_cfg)
    t1.fit()
    step = t1.global_step
    exp_cfg.train.epochs = 3
    exp_cfg.train.resume = "auto"
    t2 = Trainer(exp_cfg)
    assert t2.epoch == 2 and t2.global_step == step
    for a, b in zip(t1.model.parameters(), t2.model.parameters()):
        assert torch.equal(a, b)
    t2.fit()
    assert t2.epoch == 3 and t2.global_step == step + t2.steps_per_epoch


def test_checkpoint_from_trainer_loads_as_model_without_pickle(exp_cfg):
    exp_cfg.train.epochs = 1
    t = Trainer(exp_cfg)
    t.fit()
    m = EDepth.from_checkpoint(t.out_dir / "last.pt").eval()
    x = torch.randn(1, 3, 64, 80)
    t.model.eval()
    with torch.no_grad():
        assert torch.allclose(m(x), t.model(x), atol=1e-6)


def test_grad_accumulation_counts_optimizer_steps(exp_cfg):
    exp_cfg.optim.accum_steps = 2
    exp_cfg.train.epochs = 1
    t = Trainer(exp_cfg)  # 8 samples / batch 4 = 2 micro-batches = 1 optimizer step
    t.fit()
    assert t.global_step == 1


def test_frozen_encoder_warmup_then_thaw(exp_cfg):
    exp_cfg.train.epochs = 2
    exp_cfg.train.freeze_encoder_epochs = 1
    t = Trainer(exp_cfg)
    w0 = t.model.encoder.net.patch_embed.proj.weight.detach().clone()
    t.model.freeze_encoder(True)
    t.train_epoch()
    assert torch.equal(w0, t.model.encoder.net.patch_embed.proj.weight)  # untouched while frozen
    t.model.freeze_encoder(False)
    t.train_epoch()
    assert not torch.equal(w0, t.model.encoder.net.patch_embed.proj.weight)


def test_nonfinite_loss_fails_fast(exp_cfg):
    t = Trainer(exp_cfg)
    with torch.no_grad():
        t.model.decoder.head3.bias.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        t.train_epoch()


def test_oversized_batch_is_a_clear_error(exp_cfg):
    exp_cfg.data.batch_size = 64
    with pytest.raises(RuntimeError, match="larger than the training set"):
        Trainer(exp_cfg)


def test_loss_is_finite_throughout(exp_cfg):
    exp_cfg.train.epochs = 3
    hist = Trainer(exp_cfg).fit()["history"]
    assert all(math.isfinite(h["train/loss"]) for h in hist)
