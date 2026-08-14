"""测试预处理模块"""
import numpy as np
from recon_eval.core.preprocess import (
    minmax_normalize,
    zscore_normalize,
    align_images,
    match_content_size,
    estimate_content_scale,
    ScaleInfo,
    _detect_content_bbox,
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

    _, _, (dx, dy), scale_info = align_images(img, img)

    assert dx == 0
    assert dy == 0
    assert scale_info.strategy == "contour_area", "默认缩放策略应为强度轮廓匹配（面积法加权LS）"
    assert scale_info.photo_size == (64, 64)
    assert scale_info.proj_size == (64, 64)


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

    _, _, (dx, dy), _ = align_images(img, shifted, smooth_sigma=None, match_scale=False)

    # (dx, dy) 表示投影相对于照片的偏移（照片→投影的方向）
    # 由于shifted是img上移5行右移3列，所以投影(shifted)相对于照片(img)的偏移是 dy=-5, dx=3
    assert dx == 3, f"dx={dx}, expected=3"
    assert dy == -5, f"dy={dy}, expected=-5"


def test_align_images_minmax():
    """测试完整对齐流程（Min-Max）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64)
    proj = np.roll(photo, shift=(3, -2), axis=(0, 1))

    norm_photo, aligned_proj, (dx, dy), _ = align_images(photo, proj, "minmax")

    assert norm_photo.shape == photo.shape
    assert aligned_proj.shape == proj.shape
    assert norm_photo.min() >= 0.0
    assert norm_photo.max() <= 1.0


def test_align_images_zscore():
    """测试完整对齐流程（Z-Score）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64) * 255
    proj = np.random.rand(64, 64) * 100

    norm_photo, aligned_proj, (dx, dy), _ = align_images(photo, proj, "zscore")

    assert abs(norm_photo.mean()) < 1e-10
    assert abs(aligned_proj.mean()) < 1e-10


def test_align_invalid_method():
    """测试无效归一化方法"""
    photo = np.random.rand(16, 16)
    proj = np.random.rand(16, 16)
    import pytest
    with pytest.raises(ValueError):
        align_images(photo, proj, "invalid")


# ==================== 分辨率匹配测试 ====================


def test_match_content_size_to_photo():
    """match_content_size 策略 to_photo: 照片不变，投影缩放"""
    np.random.seed(42)
    # 照片 100×100 中间有 60×60 内容
    photo = np.zeros((100, 100))
    photo[20:80, 20:80] = np.random.rand(60, 60)
    # 投影 40×40 全幅有内容（内容尺寸 40×40 < 照片内容 60×60）
    proj = np.random.rand(40, 40)

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="to_photo")

    assert photo_out.shape == (100, 100), "照片应保持原尺寸"
    assert proj_out.shape == (100, 100), "投影应缩放至照片尺寸"
    assert info.strategy == "to_photo"
    assert info.photo_size == (100, 100)
    assert info.proj_size == (40, 40)
    assert info.scaling_applied, "缩放应发生"


def test_match_content_size_to_proj():
    """match_content_size 策略 to_proj: 投影不变，照片缩放"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[25:75, 25:75] = np.random.rand(50, 50)
    proj = np.random.rand(50, 50)

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="to_proj")

    assert proj_out.shape == (50, 50), "投影应保持原尺寸"
    assert photo_out.shape == (50, 50), "照片应缩放至投影尺寸"
    assert info.strategy == "to_proj"


def test_match_content_size_to_unified():
    """match_content_size 策略 to_unified: 两者都缩放至统一画布"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[25:75, 25:75] = np.random.rand(50, 50)
    proj = np.ones((40, 40))

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="to_unified")

    # 输出应在统一画布上（取两者最大），尺寸一致
    assert photo_out.shape == proj_out.shape, "两图输出尺寸应一致"
    assert photo_out.shape == (100, 100), "统一画布应为 max(100, 40)=100"
    assert info.strategy == "to_unified"
    assert info.scaling_applied


def test_match_content_size_invalid_strategy():
    """无效策略应抛出 ValueError"""
    import pytest
    photo = np.zeros((10, 10))
    proj = np.ones((10, 10))
    with pytest.raises(ValueError, match="不支持的缩放策略"):
        match_content_size(photo, proj, strategy="invalid")


def test_match_content_size_identical():
    """同尺寸同内容图像不应产生缩放"""
    import pytest
    np.random.seed(42)
    img = np.random.rand(64, 64)

    photo_out, proj_out, info = match_content_size(img, img, strategy="to_photo")

    assert not info.scaling_applied, "相同图像不应缩放"
    assert abs(info.scale_factors["h"] - 1.0) < 1e-6
    assert abs(info.scale_factors["w"] - 1.0) < 1e-6


# ==================== 强度轮廓匹配策略测试 ====================


def _make_ellipse_plasma(h, w, ry, rx, intensity=1.0):
    """生成一个椭圆高斯等离子体图像（内容区与画布一致）"""
    ys, xs = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    dist = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    img = np.zeros((h, w))
    img[dist <= 1.0] = intensity
    return img


def test_estimate_content_scale_area_identical():
    """面积法：相同图像应返回缩放因子 1.0"""
    img = _make_ellipse_plasma(100, 100, 30, 40)
    s = estimate_content_scale(img, img, method="contour_area")
    assert abs(s - 1.0) < 1e-6


def test_estimate_content_scale_area_half_size():
    """面积法：投影为照片一半大小时，缩放因子应约为 2.0"""
    photo = _make_ellipse_plasma(100, 100, 30, 40)
    proj = _make_ellipse_plasma(50, 50, 15, 20)
    s = estimate_content_scale(photo, proj, method="contour_area")
    assert abs(s - 2.0) < 0.3, f"s={s}"


def test_estimate_content_scale_dist_identical():
    """距离法：相同图像应返回缩放因子 1.0"""
    img = _make_ellipse_plasma(100, 100, 30, 40)
    s = estimate_content_scale(img, img, method="contour_dist")
    assert abs(s - 1.0) < 1e-6


def test_estimate_content_scale_invalid_method():
    """无效方法应抛出 ValueError"""
    import pytest
    img = _make_ellipse_plasma(50, 50, 10, 10)
    with pytest.raises(ValueError):
        estimate_content_scale(img, img, method="invalid")


def test_match_content_size_contour_area():
    """match_content_size 策略 contour_area: 投影等比缩放，照片不变"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[20:80, 20:80] = np.random.rand(60, 60)
    proj = np.random.rand(40, 40)

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="contour_area")

    assert photo_out.shape == (100, 100), "照片应保持原尺寸"
    assert proj_out.shape == (100, 100), "投影应缩放至照片画布尺寸"
    assert info.strategy == "contour_area"
    assert info.photo_size == (100, 100)
    assert info.proj_size == (40, 40)
    # 投影应发生缩放（缩放因子 ≠ 1）
    assert info.scale_factors["h"] != 1.0
    assert abs(info.scale_factors["h"] - info.scale_factors["w"]) < 1e-6, "等比缩放"


def test_match_content_size_none():
    """match_content_size 策略 none: 不缩放，统一到最大画布"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[25:75, 25:75] = np.random.rand(50, 50)
    proj = np.random.rand(40, 40)

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="none")

    assert photo_out.shape == proj_out.shape, "两图输出尺寸应一致"
    assert photo_out.shape == (100, 100), "统一画布应为 max(100, 40)=100"
    assert not info.scaling_applied, "none 策略不应标记为发生缩放"
    assert info.strategy == "none"
    assert abs(info.scale_factors["h"] - 1.0) < 1e-6


def test_match_content_size_aniso_bbox():
    """match_content_size 策略 aniso_bbox: 各向异性缩放 h/w 独立"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[20:80, 20:80] = np.random.rand(60, 60)
    proj = np.random.rand(40, 40)

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="aniso_bbox")

    assert info.strategy == "aniso_bbox"
    assert info.scale_factors["h"] == 60 / 40
    assert info.scale_factors["w"] == 60 / 40


def test_match_content_size_aniso_core():
    """match_content_size 策略 aniso_core: 按核 bbox 独立缩放 h/w"""
    np.random.seed(42)
    # 照片 100×100，核（高强度）40×30 居中，外轮廓区为低强度光晕（< 0.30 阈值）
    photo = np.zeros((100, 100))
    photo[20:80, 30:70] = 0.2  # 外轮廓区（低强度光晕）
    photo[30:70, 35:65] = 1.0  # 核（高强度，40×30）
    # 投影 50×50，核 20×14 居中
    proj = np.zeros((50, 50))
    proj[10:40, 15:35] = 0.2
    proj[15:35, 18:32] = 1.0  # 核（20×14）

    photo_out, proj_out, info = match_content_size(photo, proj, strategy="aniso_core")

    assert info.strategy == "aniso_core"
    # 核 bbox: 照片核 40×30，投影核 20×14
    assert abs(info.scale_factors["h"] - 40 / 20) < 1e-9, f"h={info.scale_factors['h']}"
    assert abs(info.scale_factors["w"] - 30 / 14) < 1e-9, f"w={info.scale_factors['w']}"
    assert photo_out.shape == proj_out.shape


def test_match_content_size_invalid_strategy_new_options():
    """无效策略应抛出 ValueError（含新策略枚举）"""
    import pytest
    photo = np.zeros((10, 10))
    proj = np.ones((10, 10))
    for valid in ("contour_area", "contour_dist", "contour_median", "aniso_bbox", "aniso_core", "none"):
        match_content_size(photo, proj, strategy=valid)  # 不应抛出
    with pytest.raises(ValueError, match="不支持的缩放策略"):
        match_content_size(photo, proj, strategy="invalid")


def test_scale_info_namedtuple():
    """ScaleInfo 数据结构验证"""
    info = ScaleInfo(
        strategy="to_photo",
        photo_size=(100, 200),
        proj_size=(50, 100),
        result_size=(100, 200),
        scale_factors={"h": 2.0, "w": 2.0},
    )

    assert info.strategy == "to_photo"
    assert info.photo_size == (100, 200)
    assert info.proj_size == (50, 100)
    assert info.scaling_applied, "缩放因子 ≠1 时应返回 True"


def test_scale_info_no_scaling():
    """缩放因子为 1.0 时 scaling_applied 应为 False"""
    info = ScaleInfo(
        strategy="to_photo",
        photo_size=(64, 64),
        proj_size=(64, 64),
        result_size=(64, 64),
        scale_factors={"h": 1.0, "w": 1.0},
    )
    assert not info.scaling_applied


def test_align_images_preserves_scale_info():
    """align_images 返回的 scale_info 应完整"""
    np.random.seed(42)
    photo = np.random.rand(64, 64)
    proj = np.random.rand(32, 32)

    _, _, _, info = align_images(photo, proj, "minmax", scale_strategy="to_photo")

    assert info.photo_size == (64, 64)
    assert info.proj_size == (32, 32)
    assert info.strategy == "to_photo"
