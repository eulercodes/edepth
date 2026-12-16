import json

import cv2
import numpy as np
import pytest
import torch

from edepth import ModelConfig, edepth
from edepth.cli import main
from edepth.export import export_onnx
from edepth.predict import Predictor, save_outputs
from edepth.viz import colorize

from .conftest import TINY


@pytest.fixture
def ckpt(tmp_path, tiny_cfg):
    p = tmp_path / "m.pt"
    edepth(tiny_cfg).save(p)
    return p


def test_predictor_returns_original_resolution(ckpt):
    rgb = np.random.default_rng(0).integers(0, 255, (50, 70, 3), dtype=np.uint8)
    out = Predictor(ckpt, device="cpu", input_size=64).predict(rgb)
    assert out.shape == (50, 70) and out.dtype == np.float32 and np.isfinite(out).all()


def test_predictor_rejects_bad_input(ckpt):
    with pytest.raises(ValueError):
        Predictor(ckpt, device="cpu").predict(np.zeros((8, 8), np.uint8))


def test_save_outputs_modes(tmp_path):
    rgb = np.zeros((20, 30, 3), np.uint8)
    metric = np.full((20, 30), 3.0, np.float32)
    w = save_outputs(metric, rgb, tmp_path / "m", "metric", save_png16=True, save_comparison=True)
    assert set(w) == {"npy", "png16", "color", "comparison"}
    assert cv2.imread(str(w["png16"]), cv2.IMREAD_UNCHANGED).max() == 768  # 3 m * 256
    assert cv2.imread(str(w["comparison"])).shape == (20, 60, 3)
    rel = np.random.default_rng(0).random((20, 30)).astype(np.float32)
    w = save_outputs(rel, rgb, tmp_path / "r", "relative", save_png16=True)
    arr = cv2.imread(str(w["png16"]), cv2.IMREAD_UNCHANGED)
    assert arr.min() == 0 and arr.max() == 65535


def test_colorize_handles_degenerate_input():
    assert colorize(np.full((4, 4), np.nan)).sum() == 0
    flat = colorize(np.ones((4, 4)))
    assert flat.shape == (4, 4, 3)
    with pytest.raises(ValueError):
        colorize(np.ones((2, 2)), cmap="nope")


def test_cli_predict_folder_and_benchmark(tmp_path, ckpt, capsys):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(2):
        cv2.imwrite(
            str(img_dir / f"{i}.png"), np.random.default_rng(i).integers(0, 255, (40, 56, 3), dtype=np.uint8)
        )
    assert (
        main(
            [
                "predict",
                "--checkpoint",
                str(ckpt),
                "-i",
                str(img_dir),
                "-o",
                str(tmp_path / "o"),
                "--device",
                "cpu",
                "--input-size",
                "48",
                "--comparison",
            ]
        )
        == 0
    )
    assert len(list((tmp_path / "o").glob("*_depth.png"))) == 2
    assert main(["benchmark", "--checkpoint", str(ckpt), "--size", "64", "64", "--iters", "2"]) == 0
    out = capsys.readouterr().out
    assert "latency_ms_mean" in json.loads(out[out.index("{") :])


def test_cli_predict_missing_input_errors(tmp_path, ckpt):
    with pytest.raises(FileNotFoundError):
        main(["predict", "--checkpoint", str(ckpt), "-i", str(tmp_path / "none"), "--device", "cpu"])


def test_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    model = edepth(ModelConfig(**{**TINY, "mode": "metric", "min_depth": 0.1, "max_depth": 10.0})).eval()
    res = export_onnx(model, tmp_path / "m.onnx", 64, 96, atol=1e-3)
    assert res["max_abs_diff"] < 1e-3
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": torch.randn(3, 3, 64, 96).numpy()})[0]  # dynamic batch
    assert out.shape == (3, 1, 64, 96)


def test_onnx_rejects_bad_size(tmp_path, tiny_cfg):
    with pytest.raises(ValueError, match="multiples"):
        export_onnx(edepth(tiny_cfg), tmp_path / "x.onnx", 60, 64)


def test_flops_and_grid_benchmark(tiny_cfg, tmp_path):
    from edepth.bench import benchmark_grid, count_flops, grid_to_markdown

    model = edepth(tiny_cfg)
    f = count_flops(model, 64, 64)
    assert f["gflops"] > 0
    assert f["gflops"] == pytest.approx(f["gflops_encoder"] + f["gflops_decoder"])
    # cost grows with resolution
    assert count_flops(model, 128, 128)["gflops"] > 2 * f["gflops"]

    rows = benchmark_grid(("s",), (28,), iters=1, warmup=0)
    assert rows[0]["model"] == "edepth-s" and rows[0]["size"] == 28
    assert "| edepth-s |" in grid_to_markdown(rows, "test-hw")
