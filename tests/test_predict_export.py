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


@pytest.fixture
def varied_model(tiny_cfg):
    m = edepth(tiny_cfg)
    torch.nn.init.normal_(m.decoder.head3.weight, std=0.3)  # untrained models output ~constant maps
    torch.nn.init.constant_(m.decoder.head3.bias, 2.0)
    return m.eval()


@pytest.fixture
def calib_dir(tmp_path):
    d = tmp_path / "calib"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        cv2.imwrite(str(d / f"{i}.png"), (rng.random((80, 96, 3)) * 255).astype(np.uint8))
    return d


@pytest.mark.parametrize(
    "precision,max_size_ratio", [("fp16", 0.65), ("int8-dynamic", 0.5), ("int8-static", 0.5)]
)
def test_reduced_precision_exports(varied_model, tmp_path, calib_dir, precision, max_size_ratio):
    pytest.importorskip("onnxruntime")
    fp32 = export_onnx(varied_model, tmp_path / "fp32.onnx", 64, 96)
    res = export_onnx(
        varied_model,
        tmp_path / f"{precision}.onnx",
        64,
        96,
        precision=precision,
        calibration_dir=calib_dir,
        calibration_samples=4,
    )
    assert res["size_mb"] < max_size_ratio * fp32["size_mb"]
    assert res["mean_rel_err"] < 0.05
    assert not list(tmp_path.glob("*.tmp.onnx"))  # intermediate fp32 file cleaned up
    import onnxruntime as ort

    sess = ort.InferenceSession(str(tmp_path / f"{precision}.onnx"), providers=["CPUExecutionProvider"])
    assert sess.run(None, {"image": np.random.randn(2, 3, 64, 96).astype(np.float32)})[0].shape == (
        2,
        1,
        64,
        96,
    )


def test_precision_argument_validation(tiny_cfg, tmp_path):
    with pytest.raises(ValueError, match="precision"):
        export_onnx(edepth(tiny_cfg), tmp_path / "x.onnx", 64, 64, precision="int4")
    with pytest.raises(ValueError, match="calibration_dir"):
        export_onnx(edepth(tiny_cfg), tmp_path / "x.onnx", 64, 64, precision="int8-static")


def test_parity_gate_rejects_bad_conversion():
    from edepth.quantize import compare_outputs

    ref = np.linspace(1, 3, 1000, dtype=np.float32)
    good = compare_outputs(ref, ref + 1e-4)
    bad = compare_outputs(ref, ref[::-1].copy())
    assert good["correlation"] > 0.999 and good["mean_rel_err"] < 1e-3
    assert bad["correlation"] < 0
    assert bad["spread"] > 0.05


def test_cli_export_int8_dynamic(tmp_path, tiny_cfg):
    pytest.importorskip("onnxruntime")
    ckpt = tmp_path / "m.pt"
    edepth(tiny_cfg).save(ckpt)
    out = tmp_path / "m.int8.onnx"
    rc = main(
        [
            "export",
            "--checkpoint",
            str(ckpt),
            "-o",
            str(out),
            "--size",
            "64",
            "64",
            "--precision",
            "int8-dynamic",
        ]
    )
    assert rc == 0 and out.exists()


@pytest.mark.parametrize("smooth", [0.0, 0.8])
def test_predict_video_runs_with_and_without_smoothing(tmp_path, tiny_cfg, smooth):
    from edepth.predict import predict_path

    src = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(6):
        writer.write((rng.random((48, 64, 3)) * 255).astype(np.uint8))
    writer.release()
    ckpt = tmp_path / "m.pt"
    edepth(tiny_cfg).save(ckpt)

    outs = predict_path(Predictor(ckpt, device="cpu", input_size=64), src, tmp_path / "out", smooth=smooth)
    assert len(outs) == 1 and outs[0].exists() and outs[0].stat().st_size > 0
    cap = cv2.VideoCapture(str(outs[0]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 6
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 128  # RGB | depth side by side
    cap.release()


def test_cli_predict_accepts_smooth_flag(tmp_path, tiny_cfg):
    ckpt = tmp_path / "m.pt"
    edepth(tiny_cfg).save(ckpt)
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.zeros((32, 32, 3), np.uint8))
    rc = main(
        [
            "predict",
            "--checkpoint",
            str(ckpt),
            "-i",
            str(img),
            "-o",
            str(tmp_path / "o"),
            "--input-size",
            "32",
            "--smooth",
            "0.5",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0  # images ignore --smooth
