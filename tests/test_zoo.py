import json

import pytest
import torch

from edepth import edepth, zoo


@pytest.fixture
def ckpt(tmp_path, tiny_cfg):
    p = tmp_path / "m.pt"
    edepth(tiny_cfg).save(p)
    return p


def _same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_local_path_and_from_pretrained(ckpt, tiny_cfg):
    m = edepth.from_pretrained(ckpt)
    assert _same_weights(m, edepth.from_checkpoint(ckpt))


def test_hub_reference_downloads_default_file(ckpt, monkeypatch):
    calls = []

    def fake(repo, filename, cache_dir=None):
        calls.append((repo, filename))
        return str(ckpt)

    monkeypatch.setattr(zoo, "_hf_download", fake)
    edepth.from_pretrained("someone/edepth-x")
    edepth.from_pretrained("someone/edepth-x:other.pt")
    assert calls == [("someone/edepth-x", "model.pt"), ("someone/edepth-x", "other.pt")]


def test_zoo_name_verifies_sha256(ckpt, monkeypatch):
    monkeypatch.setattr(zoo, "_hf_download", lambda repo, filename, cache_dir=None: str(ckpt))
    good = zoo.ZooEntry("o/r", sha256=zoo._sha256(ckpt))
    bad = zoo.ZooEntry("o/r", sha256="0" * 64)
    monkeypatch.setitem(zoo.MODEL_ZOO, "good", good)
    monkeypatch.setitem(zoo.MODEL_ZOO, "bad", bad)
    assert zoo.resolve_checkpoint("good") == ckpt
    with pytest.raises(RuntimeError, match="sha256"):
        zoo.resolve_checkpoint("bad")


@pytest.mark.parametrize("ref", ["does-not-exist.pt", "edepth-s", "a/b/c", "/abs/missing.pt"])
def test_unresolvable_references_fail_clearly(ref):
    with pytest.raises(FileNotFoundError, match="cannot resolve model"):
        zoo.resolve_checkpoint(ref)


def test_zoo_ships_empty():
    assert zoo.MODEL_ZOO == {}  # nothing is published until weights exist


def test_hub_folder_without_metrics_says_not_evaluated(ckpt, tmp_path):
    out = zoo.prepare_hub_folder(ckpt, tmp_path / "hub", "edepth-test", dataset="toy")
    assert {p.name for p in out.iterdir()} == {"model.pt", "config.json", "README.md"}
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "Not evaluated" in card and "edepth-test" in card and card.startswith("---")
    assert json.loads((out / "config.json").read_text())["encoder"] == "vit_tiny_patch16_224"
    assert _same_weights(edepth.from_checkpoint(out / "model.pt"), edepth.from_checkpoint(ckpt))


def test_hub_folder_with_metrics(ckpt, tmp_path):
    out = zoo.prepare_hub_folder(
        ckpt,
        tmp_path / "hub",
        "edepth-test",
        dataset="NYUv2",
        metrics={"abs_rel": 0.0561},
        repo_hint="o/edepth-test",
    )
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "| abs_rel | 0.0561 |" in card and "Not evaluated" not in card and "o/edepth-test" in card


def test_cli_hub_prepare_and_info(ckpt, tmp_path, capsys):
    from edepth.cli import main

    m = tmp_path / "metrics.json"
    m.write_text('{"d1": 0.9}')
    assert (
        main(
            [
                "hub-prepare",
                "--checkpoint",
                str(ckpt),
                "-o",
                str(tmp_path / "h"),
                "--name",
                "n",
                "--metrics",
                str(m),
            ]
        )
        == 0
    )
    assert "| d1 | 0.9000 |" in (tmp_path / "h" / "README.md").read_text(encoding="utf-8")
    assert main(["info"]) == 0
    assert "published models: none yet" in capsys.readouterr().out
