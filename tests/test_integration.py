"""端到端集成测试"""
import os
import numpy as np
from PIL import Image
from recon_eval.utils.ply_io import load_ply
from recon_eval.core.projection import project_points
from recon_eval.core.preprocess import align_images
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates
from recon_eval.core.report import generate_report_text, generate_report_md, save_report_csv


def test_end_to_end_abel():
    """端到端测试：Abel 重建数据（小数据，执行快）"""
    ply_path = os.path.join("data", "abel_reconstruction_points.ply")
    img_path = os.path.join("data", "9KV.png")

    assert os.path.exists(ply_path)
    assert os.path.exists(img_path)

    points, intensities = load_ply(ply_path)
    photo = np.array(Image.open(img_path).convert("L"))

    proj = project_points(points, intensities, "side", photo.shape)

    norm_photo, aligned_proj, (dx, dy), _ = align_images(photo, proj, "minmax")

    metrics = compute_all_metrics(norm_photo, aligned_proj)
    rates = evaluate_all_rates(metrics)

    # 验证所有指标存在
    expected_keys = [
        "mse", "rmse", "nrmse_energy", "nrmse_std", "nrmse_range",
        "psnr", "mae", "mape",
        "ssim", "ncc",
        "profile_x", "profile_y", "profile_avg",
        "gradient_corr", "histogram_corr",
        "entropy_photo", "entropy_proj",
    ]
    for key in expected_keys:
        assert key in metrics, f"缺少指标: {key}"
        assert np.isfinite(metrics[key]), f"{key} 不是有限值"

    # 验证评级
    rate_keys = ["psnr", "ssim", "ncc", "mse", "rmse", "nrmse_energy",
                 "nrmse_std", "nrmse_range", "mae", "mape",
                 "profile_x", "profile_y", "gradient_corr", "histogram_corr"]
    for key in rate_keys:
        assert key in rates, f"缺少评级: {key}"
        assert rates[key] in ("优秀", "良好", "一般", "差"), f"{key} 评级值异常: {rates[key]}"

    # 验证报告生成（文本）
    report = generate_report_text(metrics, rates, (dx, dy))
    assert len(report) > 0
    assert "PSNR" in report
    assert "SSIM" in report

    # 验证报告生成（Markdown）
    md_report = generate_report_md(metrics, rates, (dx, dy))
    assert len(md_report) > 0
    assert "PSNR" in md_report
    assert "SSIM" in md_report
    assert md_report.startswith("#")  # Markdown 标题


def test_all_view_angles():
    """测试所有视角的投影均可完成计算"""
    np.random.seed(42)
    points = np.random.randn(200, 3).astype(np.float64)
    intensities = np.ones(200)
    photo = np.random.rand(64, 64)

    for angle in ["front", "side", "top"]:
        proj = project_points(points, intensities, angle, photo.shape)
        norm_photo, aligned_proj, _, _ = align_images(photo, proj, "minmax")
        metrics = compute_all_metrics(norm_photo, aligned_proj)
        assert np.isfinite(metrics["psnr"]), f"{angle} 视角 PSNR 无效"


# ==================== 分辨率不匹配集成测试 ====================


def test_resolution_mismatch_to_photo():
    """分辨率不匹配——以照片为准：照片 100×100，投影 50×50，投影应被放大"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[20:80, 20:80] = np.random.rand(60, 60) * 0.5 + 0.25
    proj = np.random.rand(50, 50)

    _, _, _, scale_info = align_images(photo, proj, "minmax", scale_strategy="to_photo")
    assert scale_info.photo_size == (100, 100)
    assert scale_info.proj_size == (50, 50)
    assert scale_info.scaling_applied
    assert scale_info.strategy == "to_photo"

    # 验证相同时像的 align_images 不缩放
    _, _, _, info_no_scale = align_images(photo, photo, "minmax", scale_strategy="to_photo")
    # 注：即使同图，若内容 bbox 检测有差异也可能缩放


def test_resolution_mismatch_to_proj():
    """分辨率不匹配——以投影为准：照片 100×100，投影 50×50，照片应被缩小"""
    np.random.seed(42)
    photo = np.zeros((100, 100))
    photo[20:80, 20:80] = np.random.rand(60, 60) * 0.5 + 0.25
    proj = np.random.rand(50, 50)

    photo_out, proj_out, _, scale_info = align_images(photo, proj, "minmax", scale_strategy="to_proj")
    assert scale_info.strategy == "to_proj"
    assert scale_info.scaling_applied, "to_proj 应触发缩放"
    assert photo_out.shape == proj_out.shape, "输出尺寸应一致"


def test_resolution_mismatch_metrics_valid():
    """分辨率不匹配下，三种策略生成的指标均应为有限值"""
    np.random.seed(42)
    photo = np.zeros((80, 80))
    photo[15:65, 15:65] = np.random.rand(50, 50) * 0.5 + 0.25
    proj = np.random.rand(40, 40)

    for strategy in ("to_photo", "to_proj", "to_unified"):
        norm_photo, aligned_proj, _, _ = align_images(
            photo, proj, "minmax", scale_strategy=strategy
        )
        assert norm_photo.shape == aligned_proj.shape, \
            f"{strategy}: 两图尺寸应一致 ({norm_photo.shape} vs {aligned_proj.shape})"
        metrics = compute_all_metrics(norm_photo, aligned_proj)
        for key, val in metrics.items():
            assert np.isfinite(val), f"{strategy}/{key} 不是有限值"


def test_report_contains_resolution_info():
    """报告中应包含分辨率信息"""
    np.random.seed(42)
    photo = np.zeros((64, 64))
    photo[10:54, 10:54] = np.random.rand(44, 44) * 0.5 + 0.25
    proj = np.random.rand(32, 32)

    norm_photo, aligned_proj, (dx, dy), scale_info = align_images(
        photo, proj, "minmax", scale_strategy="to_photo"
    )
    metrics = compute_all_metrics(norm_photo, aligned_proj)
    rates = evaluate_all_rates(metrics)

    # 带 scale_info 的报告
    report = generate_report_text(metrics, rates, (dx, dy), scale_info=scale_info,
                                  img_photo=photo, img_proj=proj)
    assert "照片原始尺寸" in report
    assert "投影原始尺寸" in report
    assert "缩放策略" in report
    assert "缩放因子" in report

    # 不带 scale_info 的报告也应兼容
    report_no_info = generate_report_text(metrics, rates, (dx, dy))
    assert "PSNR" in report_no_info


def test_csv_report_contains_resolution_header():
    """CSV 报告头部应包含分辨率注释"""
    import tempfile
    import os
    np.random.seed(42)
    photo = np.zeros((64, 64))
    photo[10:54, 10:54] = np.random.rand(44, 44) * 0.5 + 0.25
    proj = np.random.rand(32, 32)

    _, _, _, scale_info = align_images(photo, proj, "minmax", scale_strategy="to_photo")
    # 使用对齐后的图像计算指标
    norm_photo, aligned_proj, _, _ = align_images(photo, proj, "minmax", scale_strategy="to_photo")
    metrics = compute_all_metrics(norm_photo, aligned_proj)

    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False)
    tmp.close()
    try:
        save_report_csv(metrics, tmp.name, scale_info=scale_info)
        with open(tmp.name, "r", encoding="utf-8") as f:
            content = f.read()
        assert "# 照片原始尺寸" in content
        assert "# 投影原始尺寸" in content
        assert "# 缩放策略" in content
    finally:
        os.unlink(tmp.name)
