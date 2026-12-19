import numpy as np
import pytest

from edepth.geometry import (
    Intrinsics,
    depth_to_normals,
    depth_to_points,
    normals_to_rgb,
    point_map,
    relative_to_pseudo_depth,
    write_ply,
)

H, W = 96, 128
K = Intrinsics.from_hfov(W, H, 70.0)


def _rays():
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    return np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], -1)


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))


def test_intrinsics_from_hfov():
    k = Intrinsics.from_hfov(640, 480, 90.0)
    assert k.fx == pytest.approx(320.0) and k.fy == k.fx
    assert (k.cx, k.cy) == (319.5, 239.5)
    with pytest.raises(ValueError):
        Intrinsics.from_hfov(640, 480, 180.0)


def test_backprojection_roundtrip():
    depth = np.random.default_rng(0).uniform(1, 5, (H, W)).astype(np.float32)
    p = point_map(depth, K)
    u = p[..., 0] * K.fx / p[..., 2] + K.cx
    v = p[..., 1] * K.fy / p[..., 2] + K.cy
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    np.testing.assert_allclose(u, uu, atol=1e-3)
    np.testing.assert_allclose(v, vv, atol=1e-3)
    np.testing.assert_allclose(p[..., 2], depth)


def test_fronto_parallel_wall_faces_the_camera():
    n, ok = depth_to_normals(np.full((H, W), 2.0, np.float32), K)
    assert ok[1:-1, 1:-1].all() and not ok[0].any() and not ok[:, 0].any()
    np.testing.assert_allclose(n[ok], np.tile([0, 0, -1], (ok.sum(), 1)), atol=1e-4)


def test_tilted_plane_normal_is_recovered():
    true_n = np.array([0.3, -0.2, -0.93])
    true_n /= np.linalg.norm(true_n)
    depth = (-2.0 / (_rays() @ true_n)).astype(np.float32)  # plane n . P = -2
    assert (depth > 0).all()
    n, ok = depth_to_normals(depth, K)
    err = _angle_deg(n[ok], true_n)
    assert err.max() < 1.0


def test_sphere_normals_match_analytic():
    centre, radius = np.array([0.0, 0.0, 3.0]), 1.0
    r = _rays()
    d = r / np.linalg.norm(r, axis=-1, keepdims=True)  # unit ray directions
    b = d @ centre
    disc = b**2 - (centre @ centre - radius**2)
    hit = disc > 0
    t = np.where(hit, b - np.sqrt(np.where(hit, disc, 0)), 0)
    pts = d * t[..., None]
    depth = pts[..., 2].astype(np.float32)  # depth is the z coordinate of the hit point
    n, ok = depth_to_normals(depth, K)
    expected = pts - centre
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True).clip(1e-9)
    inner = ok & hit
    assert inner.sum() > 500
    err = _angle_deg(n[inner], expected[inner])
    assert np.median(err) < 2.0
    assert np.abs(n[inner][:, 0]).max() > 0.2  # the normals actually vary across the sphere


def test_depth_step_is_masked_not_smeared():
    depth = np.full((H, W), 2.0, np.float32)
    depth[:, W // 2 :] = 4.0
    n, ok = depth_to_normals(depth, K)
    assert not ok[:, W // 2 - 1 : W // 2 + 1].any()  # the occlusion edge itself
    assert ok[H // 2, W // 4] and ok[H // 2, 3 * W // 4]
    assert (n[~ok] == 0).all()


def test_invalid_depth_is_handled():
    depth = np.full((H, W), 2.0, np.float32)
    depth[40:50, 60:70] = np.nan
    depth[10, :] = 0
    n, ok = depth_to_normals(depth, K)
    assert np.isfinite(n).all()
    assert not ok[40:50, 60:70].any() and not ok[10].any()


def test_points_filtering_and_stride():
    depth = np.full((H, W), 3.0, np.float32)
    depth[0, 0] = np.nan
    depth[1, 1] = 50.0
    colors = np.zeros((H, W, 3), np.uint8)
    pts, cols = depth_to_points(depth, K, colors, max_depth=10.0)
    assert len(pts) == H * W - 2 and cols.shape == pts.shape
    pts2, _ = depth_to_points(depth, K, stride=4)
    assert len(pts2) == (H // 4) * (W // 4) - 1  # only the NaN at (0, 0) is on the stride grid
    with pytest.raises(ValueError):
        depth_to_points(depth, K, np.zeros((5, 5, 3), np.uint8))


def test_normals_rgb_encoding():
    n = np.zeros((2, 2, 3), np.float32)
    n[..., 2] = -1
    valid = np.array([[True, False], [True, True]])
    rgb = normals_to_rgb(n, valid)
    assert rgb[0, 0].tolist() == [127, 127, 0]  # (0, 0, -1) -> mid, mid, 0
    assert rgb[0, 1].tolist() == [0, 0, 0]


def test_pseudo_depth_range():
    d = relative_to_pseudo_depth(np.random.default_rng(0).random((8, 8)).astype(np.float32))
    assert d.min() == pytest.approx(1.0, abs=1e-5) and d.max() == pytest.approx(10.0, abs=1e-4)
    assert (
        relative_to_pseudo_depth(np.ones((4, 4), np.float32)) > 0
    ).all()  # constant map does not divide by 0


def test_ply_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(50, 3)).astype(np.float32)
    cols = rng.integers(0, 255, (50, 3)).astype(np.uint8)
    p = write_ply(tmp_path / "a" / "c.ply", pts, cols)
    raw = p.read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    assert b"element vertex 50" in head and b"binary_little_endian" in head
    rec = np.frombuffer(
        body, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")]
    )
    np.testing.assert_array_equal(np.stack([rec["x"], rec["y"], rec["z"]], 1), pts)
    np.testing.assert_array_equal(np.stack([rec["r"], rec["g"], rec["b"]], 1), cols)
    nocol = write_ply(tmp_path / "n.ply", pts)
    assert b"red" not in nocol.read_bytes().split(b"end_header")[0]
    with pytest.raises(ValueError):
        write_ply(tmp_path / "bad.ply", pts, cols[:10])


# --------------------------------------------------------------------------- CLI
def _write_inputs(tmp_path):
    import cv2

    img = tmp_path / "a.png"
    cv2.imwrite(str(img), np.random.default_rng(0).integers(0, 255, (48, 64, 3)).astype(np.uint8))
    depth = tmp_path / "d.npy"
    np.save(depth, np.full((48, 64), 2.5, np.float32))
    return img, depth


def test_cli_pointcloud_and_normals_from_depth_file(tmp_path):
    from edepth.cli import main

    img, depth = _write_inputs(tmp_path)
    assert (
        main(
            [
                "pointcloud",
                "-i",
                str(img),
                "--depth",
                str(depth),
                "-o",
                str(tmp_path / "c.ply"),
                "--stride",
                "2",
            ]
        )
        == 0
    )
    head = (tmp_path / "c.ply").read_bytes().split(b"end_header")[0]
    assert b"element vertex 768" in head  # (48/2) * (64/2)
    assert (
        main(
            [
                "normals",
                "-i",
                str(img),
                "--depth",
                str(depth),
                "-o",
                str(tmp_path / "n.png"),
                "--save-npy",
                "--fx",
                "60",
            ]
        )
        == 0
    )
    n = np.load(tmp_path / "n.npy")
    assert n.shape == (48, 64, 3) and np.allclose(n[10, 10], [0, 0, -1], atol=1e-4)
    assert (tmp_path / "n.png").exists()


def test_cli_rejects_mismatched_depth_and_relative_models(tmp_path, tiny_cfg):
    from edepth import edepth
    from edepth.cli import main

    img, _ = _write_inputs(tmp_path)
    wrong = tmp_path / "w.npy"
    np.save(wrong, np.ones((5, 5), np.float32))
    with pytest.raises(SystemExit, match="must match"):
        main(["pointcloud", "-i", str(img), "--depth", str(wrong), "-o", str(tmp_path / "x.ply")])

    ckpt = tmp_path / "rel.pt"
    edepth(tiny_cfg).save(ckpt)  # relative mode by default
    args = [
        "pointcloud",
        "-i",
        str(img),
        "--checkpoint",
        str(ckpt),
        "-o",
        str(tmp_path / "r.ply"),
        "--device",
        "cpu",
        "--input-size",
        "32",
    ]
    with pytest.raises(SystemExit, match="relative"):
        main(args)
    assert main([*args, "--relative-ok"]) == 0
    assert (tmp_path / "r.ply").stat().st_size > 0
