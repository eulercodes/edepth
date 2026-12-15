from pathlib import Path

import pytest
import yaml

from edepth import ConfigError, ExperimentConfig, load_config
from edepth.config import (
    ModelConfig,
    apply_overrides,
    config_from_dict,
    config_to_dict,
    save_config,
)

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


def test_shipped_configs_all_load():
    assert CONFIGS, "no example configs found"
    for path in CONFIGS:
        cfg = load_config(path)
        assert isinstance(cfg, ExperimentConfig), path


def test_defaults_are_valid():
    ExperimentConfig()


def test_unknown_key_is_rejected_with_a_hint():
    with pytest.raises(ConfigError, match="unknown config key 'optim.learning_rate'"):
        config_from_dict(ExperimentConfig, {"optim": {"learning_rate": 1e-3}})
    with pytest.raises(ConfigError, match="unknown config key 'trainn'"):
        config_from_dict(ExperimentConfig, {"trainn": {}})


def test_yaml_scientific_notation_without_a_dot_still_parses(tmp_path):
    """PyYAML reads `5e-5` as a *string*; v1-style silent breakage if not coerced."""
    p = tmp_path / "c.yaml"
    p.write_text("optim:\n  lr: 5e-5\n")
    assert load_config(p).optim.lr == 5e-5


def test_overrides_are_typed_and_nested(tmp_path):
    cfg = load_config(
        None,
        [
            "train.epochs=3",
            "optim.lr=1e-4",
            "data.train_size=[28, 56]",
            "model.out_indices=[1,3,5,7]",
            "model.mode=relative",
        ],
    )
    assert cfg.train.epochs == 3 and cfg.optim.lr == 1e-4
    assert cfg.data.train_size == (28, 56) and cfg.model.out_indices == (1, 3, 5, 7)


def test_override_syntax_errors():
    with pytest.raises(ConfigError):
        apply_overrides({}, ["no-equals-sign"])
    with pytest.raises(ConfigError, match="cannot interpret"):
        load_config(None, ["train.epochs=abc"])


def test_validation_messages():
    with pytest.raises(ConfigError, match="mode"):
        ModelConfig(mode="depthy")
    with pytest.raises(ConfigError, match="min_depth"):
        ModelConfig(min_depth=5, max_depth=1)
    with pytest.raises(ConfigError, match="out_channels"):
        ModelConfig(out_channels=(1, 2, 3))


def test_loss_must_match_prediction_type():
    with pytest.raises(ConfigError, match="relative.*affine-invariant"):
        config_from_dict(ExperimentConfig, {"model": {"mode": "relative"}, "loss": {"terms": {"silog": 1.0}}})
    with pytest.raises(ConfigError, match="absolute loss"):
        config_from_dict(ExperimentConfig, {"model": {"mode": "metric"}, "loss": {"terms": {"ssi": 1.0}}})


def test_roundtrip_through_yaml(tmp_path):
    cfg = load_config(None, ["model.mode=metric", "loss.terms={silog: 1.0}"])
    save_config(cfg, tmp_path / "out.yaml")
    assert yaml.safe_load((tmp_path / "out.yaml").read_text())["model"]["mode"] == "metric"
    assert load_config(tmp_path / "out.yaml") == cfg
    assert config_to_dict(cfg)["data"]["train_size"] == (392, 518)


def test_filelist_requires_lists():
    with pytest.raises(ConfigError, match="train_list"):
        config_from_dict(ExperimentConfig, {"data": {"name": "filelist"}})
