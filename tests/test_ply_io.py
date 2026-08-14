"""测试 PLY 文件读写"""
import os
import tempfile
import struct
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


def _write_ascii_ply(path, rows, props=("x", "y", "z", "intensity"), header_extra=""):
    """生成 ASCII PLY 测试文件"""
    lines = ["ply", "format ascii 1.0", header_extra,
             f"element vertex {len(rows)}"]
    for name in props:
        lines.append(f"property float {name}")
    lines.append("end_header")
    for r in rows:
        lines.append(" ".join(str(v) for v in r))
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


def _write_binary_ply(path, rows, endian="<", props=("x", "y", "z", "intensity"), types=("f4", "f4", "f4", "f4")):
    """生成二进制 PLY 测试文件"""
    fmt = "binary_little_endian" if endian == "<" else "binary_big_endian"
    lines = ["ply", f"format {fmt} 1.0", f"element vertex {len(rows)}"]
    type_names = {"f4": "float", "f8": "double", "i4": "int", "u1": "uchar"}
    for name, typ in zip(props, types):
        lines.append(f"property {type_names.get(typ, typ)} {name}")
    lines.append("end_header")
    header = ("\n".join(lines) + "\n").encode("ascii")
    # 构造结构化 dtype 用于写入
    dtype_list = [(name, endian + typ) for name, typ in zip(props, types)]
    dt = np.dtype(dtype_list)
    with open(path, "wb") as f:
        f.write(header)
        for r in rows:
            arr = np.array([tuple(r)], dtype=dt)
            f.write(arr.tobytes())


def test_load_ply_binary_little_endian_4col():
    """二进制小端 4 列（x y z intensity）"""
    rows = [[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 0.8], [7.0, 8.0, 9.0, 0.2]]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "le4.ply")
        _write_binary_ply(path, rows)
        points, intensities = load_ply(path)
    np.testing.assert_allclose(points, np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    np.testing.assert_allclose(intensities, np.array([0.5, 0.8, 0.2]))


def test_load_ply_binary_big_endian_4col():
    """二进制大端 4 列"""
    rows = [[1.5, -2.5, 3.5, 0.9], [4.5, 5.5, 6.5, 0.1]]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "be4.ply")
        _write_binary_ply(path, rows, endian=">")
        points, intensities = load_ply(path)
    np.testing.assert_allclose(points, np.array([[1.5, -2.5, 3.5], [4.5, 5.5, 6.5]]))
    np.testing.assert_allclose(intensities, np.array([0.9, 0.1]))


def test_load_ply_ascii_4col():
    """ASCII 4 列（覆盖旧代码 ≥7 列限制）"""
    rows = [[1.0, 2.0, 3.0, 0.4], [4.0, 5.0, 6.0, 0.6]]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "ascii4.ply")
        _write_ascii_ply(path, rows)
        points, intensities = load_ply(path)
    np.testing.assert_allclose(points, np.array([[1, 2, 3], [4, 5, 6]]))
    np.testing.assert_allclose(intensities, np.array([0.4, 0.6]))


def test_load_ply_binary_10col():
    """二进制 10 列（x y z intensity nx ny nz r g b），验证按属性名定位"""
    rows = [[1.0, 2.0, 3.0, 0.7, 0.1, 0.2, 0.3, 255, 0, 0],
            [4.0, 5.0, 6.0, 0.3, 0.4, 0.5, 0.6, 0, 255, 0]]
    props = ("x", "y", "z", "intensity", "nx", "ny", "nz", "red", "green", "blue")
    types = ("f4", "f4", "f4", "f4", "f4", "f4", "f4", "u1", "u1", "u1")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "le10.ply")
        _write_binary_ply(path, rows, props=props, types=types)
        points, intensities = load_ply(path)
    np.testing.assert_allclose(points, np.array([[1, 2, 3], [4, 5, 6]]))
    np.testing.assert_allclose(intensities, np.array([0.7, 0.3]))


def test_load_ply_no_intensity_defaults_to_one():
    """缺少 intensity 属性时默认强度为 1.0"""
    rows = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "noint.ply")
        _write_binary_ply(path, rows, props=("x", "y", "z"), types=("f4", "f4", "f4"))
        points, intensities = load_ply(path)
    np.testing.assert_allclose(points, np.array([[1, 2, 3], [4, 5, 6]]))
    np.testing.assert_allclose(intensities, np.ones(2))
