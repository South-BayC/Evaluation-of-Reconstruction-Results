"""测试点云投影引擎"""
import numpy as np
from recon_eval.core.projection import (
    project_points,
    rotate_projection,
    flip_projection,
)


def test_project_points_side():
    """测试侧视图投影"""
    points = np.array([
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
    ], dtype=np.float64)
    intensities = np.array([1.0, 2.0, 3.0])

    result = project_points(points, intensities, "side", image_size=(100, 100))

    assert result.shape == (100, 100)
    assert result.dtype == np.float64
    assert np.sum(result > 0) > 0


def test_project_points_all_angles():
    """测试所有标准视角"""
    np.random.seed(42)
    points = np.random.randn(100, 3).astype(np.float64)
    intensities = np.ones(100)

    for angle in ["front", "side", "top"]:
        result = project_points(points, intensities, angle, image_size=(64, 64))
        assert result.shape == (64, 64), f"{angle} 视角输出尺寸错误"


def test_project_points_custom_angle():
    """测试自定义视角"""
    np.random.seed(42)
    points = np.random.randn(50, 3).astype(np.float64)
    intensities = np.ones(50)

    result = project_points(points, intensities, "custom", image_size=(64, 64), custom_angle=45.0)
    assert result.shape == (64, 64)


def test_rotate_90():
    """测试 90° 旋转"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    rotated = rotate_projection(image, 90)
    expected = np.array([[2, 4], [1, 3]], dtype=np.float64)
    assert np.allclose(rotated, expected)


def test_rotate_180():
    """测试 180° 旋转"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    rotated = rotate_projection(image, 180)
    expected = np.array([[4, 3], [2, 1]], dtype=np.float64)
    assert np.allclose(rotated, expected)


def test_flip_horizontal():
    """测试水平镜像"""
    image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    flipped = flip_projection(image, "horizontal")
    expected = np.array([[3, 2, 1], [6, 5, 4]], dtype=np.float64)
    assert np.allclose(flipped, expected)


def test_flip_vertical():
    """测试垂直镜像"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    flipped = flip_projection(image, "vertical")
    expected = np.array([[3, 4], [1, 2]], dtype=np.float64)
    assert np.allclose(flipped, expected)


def test_rotate_invalid_angle():
    """测试无效角度"""
    image = np.zeros((10, 10))
    import pytest
    with pytest.raises(ValueError):
        rotate_projection(image, 45)


def test_flip_invalid_direction():
    """测试无效翻转方向"""
    image = np.zeros((10, 10))
    import pytest
    with pytest.raises(ValueError):
        flip_projection(image, "diagonal")
