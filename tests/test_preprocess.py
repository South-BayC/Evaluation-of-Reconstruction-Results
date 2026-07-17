"""测试预处理模块"""
import numpy as np
from recon_eval.core.preprocess import (
    minmax_normalize,
    zscore_normalize,
    align_images,
)


def test_minmax_normalize():
    """测试 Min-Max 归一化"""
    img = np.array([[0, 50], [100, 200]], dtype=np.float64)
    normalized = minmax_normalize(img)

    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert np.allclose(normalized, img / 200.0)


def test_minmax_constant_image():
    """测试常值图像的 Min-Max 归一化"""
    img = np.ones((10, 10)) * 42
    normalized = minmax_normalize(img)
    assert np.all(normalized == 0.0)


def test_zscore_normalize():
    """测试 Z-Score 归一化"""
    np.random.seed(42)
    img = np.random.randn(100, 100) * 10 + 50
    normalized = zscore_normalize(img)

    assert abs(normalized.mean()) < 1e-10
    assert abs(normalized.std() - 1.0) < 1e-10


def test_zscore_constant_image():
    """测试常值图像的 Z-Score 归一化"""
    img = np.ones((10, 10)) * 42
    normalized = zscore_normalize(img)
    assert np.all(normalized == 0.0)


def test_phase_correlation_identity():
    """测试 FFT 配准——相同图像应返回 (0, 0)"""
    np.random.seed(42)
    img = np.random.rand(64, 64)

    _, _, (dx, dy) = align_images(img, img)

    assert dx == 0
    assert dy == 0


def test_centroid_alignment_shift():
    """测试质心对齐——已知偏移量（使用有清晰内容区域的图像）"""
    np.random.seed(42)
    h, w = 64, 64
    # 创建一个中间有清晰亮区的图像（模拟内容区域）
    img = np.zeros((h, w))
    img[20:40, 15:45] = np.random.rand(20, 30) * 0.8 + 0.2

    # 将图像内容在 np.roll 坐标系中：positive dy = 下移, positive dx = 右移
    dy_roll, dx_roll = -5, 3  # 内容上移5行，右移3列
    shifted = np.roll(img, shift=(dy_roll, dx_roll), axis=(0, 1))

    _, _, (dx, dy) = align_images(img, shifted, smooth_sigma=None, match_scale=False)

    # (dx, dy) 表示投影相对于照片的偏移（照片→投影的方向）
    # 由于shifted是img上移5行右移3列，所以投影(shifted)相对于照片(img)的偏移是 dy=-5, dx=3
    assert dx == 3, f"dx={dx}, expected=3"
    assert dy == -5, f"dy={dy}, expected=-5"


def test_align_images_minmax():
    """测试完整对齐流程（Min-Max）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64)
    proj = np.roll(photo, shift=(3, -2), axis=(0, 1))

    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "minmax")

    assert norm_photo.shape == photo.shape
    assert aligned_proj.shape == proj.shape
    assert norm_photo.min() >= 0.0
    assert norm_photo.max() <= 1.0


def test_align_images_zscore():
    """测试完整对齐流程（Z-Score）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64) * 255
    proj = np.random.rand(64, 64) * 100

    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "zscore")

    assert abs(norm_photo.mean()) < 1e-10
    assert abs(aligned_proj.mean()) < 1e-10


def test_align_invalid_method():
    """测试无效归一化方法"""
    photo = np.random.rand(16, 16)
    proj = np.random.rand(16, 16)
    import pytest
    with pytest.raises(ValueError):
        align_images(photo, proj, "invalid")
