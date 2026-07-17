"""端到端集成测试"""
import os
import numpy as np
from PIL import Image
from recon_eval.utils.ply_io import load_ply
from recon_eval.core.projection import project_points
from recon_eval.core.preprocess import align_images
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates
from recon_eval.core.report import generate_report_text, generate_report_md


def test_end_to_end_abel():
    """端到端测试：Abel 重建数据（小数据，执行快）"""
    ply_path = os.path.join("data", "abel_reconstruction_points.ply")
    img_path = os.path.join("data", "9KV.png")

    assert os.path.exists(ply_path)
    assert os.path.exists(img_path)

    points, intensities = load_ply(ply_path)
    photo = np.array(Image.open(img_path).convert("L"))

    proj = project_points(points, intensities, "side", photo.shape)

    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "minmax")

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
        norm_photo, aligned_proj, _ = align_images(photo, proj, "minmax")
        metrics = compute_all_metrics(norm_photo, aligned_proj)
        assert np.isfinite(metrics["psnr"]), f"{angle} 视角 PSNR 无效"
