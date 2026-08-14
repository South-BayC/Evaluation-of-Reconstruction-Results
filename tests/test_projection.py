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
    # 投影内容必须非空（防止退化/全零图像回归）
    assert np.sum(result > 0) > 0


def test_custom_angle_zero_and_full():
    """0 度和 360 度也应生成非空自定义投影（避免自定义区域空白）"""
    np.random.seed(42)
    points = np.random.randn(50, 3).astype(np.float64)
    intensities = np.ones(50)

    for axis in ("x", "y", "z"):
        r0 = project_points(
            points, intensities, "custom", image_size=(64, 64),
            custom_angle=0.0, custom_axis=axis,
        )
        r360 = project_points(
            points, intensities, "custom", image_size=(64, 64),
            custom_angle=360.0, custom_axis=axis,
        )
        assert np.sum(r0 > 0) > 0, f"axis={axis} 0 度投影为空"
        assert np.sum(r360 > 0) > 0, f"axis={axis} 360 度投影为空"
        # 0 度与 360 度物理等价
        assert np.array_equal(r0, r360), f"axis={axis} 0 度与 360 度应等价"


def test_custom_axis_default_is_y():
    """默认旋转轴为 y，与旧版本行为一致（向后兼容）"""
    np.random.seed(42)
    points = np.random.randn(50, 3).astype(np.float64)
    intensities = np.ones(50)

    r_default = project_points(points, intensities, "custom", image_size=(64, 64), custom_angle=30.0)
    r_explicit_y = project_points(
        points, intensities, "custom", image_size=(64, 64),
        custom_angle=30.0, custom_axis="y",
    )
    assert np.array_equal(r_default, r_explicit_y)


def test_custom_axis_produces_distinct_projections():
    """不同旋转轴应产生不同的投影图像"""
    np.random.seed(42)
    points = np.random.randn(100, 3).astype(np.float64)
    intensities = np.ones(100)

    results = {}
    for axis in ("x", "y", "z"):
        results[axis] = project_points(
            points, intensities, "custom", image_size=(64, 64),
            custom_angle=45.0, custom_axis=axis,
        )
        assert results[axis].shape == (64, 64)

    # 绕不同轴旋转后投影不应相同
    assert not np.array_equal(results["x"], results["y"])
    assert not np.array_equal(results["y"], results["z"])
    assert not np.array_equal(results["x"], results["z"])


def test_custom_axis_zero_angle():
    """旋转轴为任意轴时，0 度旋转 = 原始坐标（front 视角的 XY 平面）"""
    np.random.seed(42)
    points = np.random.randn(100, 3).astype(np.float64)
    intensities = np.ones(100)

    for axis in ("x", "y", "z"):
        r0 = project_points(
            points, intensities, "custom", image_size=(64, 64),
            custom_angle=0.0, custom_axis=axis,
        )
        r_front = project_points(points, intensities, "front", image_size=(64, 64))
        assert np.array_equal(r0, r_front), f"axis={axis} 0 度应等于 front 视角"


def test_custom_axis_invalid():
    """无效旋转轴应抛出 ValueError"""
    import pytest
    np.random.seed(42)
    points = np.random.randn(10, 3).astype(np.float64)
    intensities = np.ones(10)

    with pytest.raises(ValueError):
        project_points(
            points, intensities, "custom", image_size=(64, 64),
            custom_angle=45.0, custom_axis="w",
        )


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
