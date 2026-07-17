"""测试 PLY 文件读写"""
import os
import tempfile
import numpy as np
from recon_eval.utils.ply_io import load_ply


def test_load_ply_radon():
    """测试加载 radon 重建点云"""
    ply_path = os.path.join("data", "radon_reconstruction_points.ply")
    assert os.path.exists(ply_path), f"测试数据不存在: {ply_path}"

    points, intensities = load_ply(ply_path)

    assert points.ndim == 2
    assert points.shape[1] == 3
    assert intensities.ndim == 1
    assert len(points) == len(intensities)
    assert len(points) > 0
    assert np.all(np.isfinite(points))
    assert np.all(np.isfinite(intensities))


def test_load_ply_abel():
    """测试加载 abel 重建点云"""
    ply_path = os.path.join("data", "abel_reconstruction_points.ply")
    assert os.path.exists(ply_path)

    points, intensities = load_ply(ply_path)

    assert points.shape[1] == 3
    assert len(points) == len(intensities)
    assert len(points) > 0


def test_load_ply_nonexistent():
    """测试文件不存在"""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_path = os.path.join(tmpdir, "nonexistent.ply")
        import pytest
        with pytest.raises((FileNotFoundError, OSError)):
            load_ply(fake_path)
