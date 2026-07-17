"""测试评价指标模块"""
import numpy as np
from recon_eval.core.metrics import (
    compute_mse,
    compute_rmse,
    compute_nrmse_energy,
    compute_nrmse_std,
    compute_nrmse_range,
    compute_psnr,
    compute_mae,
    compute_mape,
    compute_ssim,
    compute_ncc,
    compute_profile_correlation,
    compute_gradient_correlation,
    compute_histogram_correlation,
    compute_image_entropy,
    compute_all_metrics,
    rate_psnr,
    rate_ssim,
    rate_ncc,
)


class TestStatisticalMetrics:
    """统计误差指标测试"""

    def test_mse_identical(self):
        img = np.random.rand(32, 32)
        assert compute_mse(img, img) == 0.0

    def test_mse_known_value(self):
        img1 = np.ones((4, 4))
        img2 = np.zeros((4, 4))
        assert compute_mse(img1, img2) == 1.0

    def test_rmse_identical(self):
        img = np.random.rand(32, 32)
        assert compute_rmse(img, img) == 0.0

    def test_rmse_known(self):
        img1 = np.ones((4, 4))
        img2 = np.zeros((4, 4))
        assert compute_rmse(img1, img2) == 1.0

    def test_mae_identical(self):
        img = np.random.rand(32, 32)
        assert compute_mae(img, img) == 0.0

    def test_mae_known(self):
        img1 = np.ones((4, 4))
        img2 = np.zeros((4, 4))
        assert compute_mae(img1, img2) == 1.0

    def test_psnr_inf_identical(self):
        img = np.ones((4, 4))
        assert compute_psnr(img, img) == float('inf')

    def test_mape_identical(self):
        img = np.ones((4, 4))
        assert compute_mape(img, img) == 0.0

    def test_mape_nonzero(self):
        img1 = np.ones((4, 4))
        img2 = np.zeros((4, 4))
        mape = compute_mape(img1, img2)
        assert mape > 0


class TestNRMSE:
    """NRMSE 三种定义测试"""

    def test_nrmse_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        assert compute_nrmse_energy(img, img) == 0.0
        assert compute_nrmse_std(img, img) == 0.0
        assert compute_nrmse_range(img, img) == 0.0


class TestImageQuality:
    """图像质量指标测试"""

    def test_ssim_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        ssim = compute_ssim(img, img)
        assert abs(ssim - 1.0) < 1e-6

    def test_ncc_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        assert abs(compute_ncc(img, img) - 1.0) < 1e-10

    def test_ncc_negative(self):
        np.random.seed(42)
        img1 = np.random.rand(32, 32)
        img2 = 1 - img1
        ncc = compute_ncc(img1, img2)
        assert -1.0 <= ncc <= 1.0

    def test_gradient_corr_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        gc = compute_gradient_correlation(img, img)
        assert abs(gc - 1.0) < 1e-6

    def test_histogram_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        hc = compute_histogram_correlation(img, img)
        assert abs(hc - 1.0) < 1e-6

    def test_profile_correlation_identical(self):
        np.random.seed(42)
        img = np.random.rand(32, 32)
        rx, ry, ravg = compute_profile_correlation(img, img)
        assert abs(rx - 1.0) < 1e-6
        assert abs(ry - 1.0) < 1e-6
        assert abs(ravg - 1.0) < 1e-6


class TestEntropy:
    """图像熵测试"""

    def test_entropy_constant(self):
        img = np.ones((10, 10)) * 0.5
        ent = compute_image_entropy(img)
        assert ent == 0.0

    def test_entropy_range(self):
        np.random.seed(42)
        img = np.random.rand(64, 64)
        ent = compute_image_entropy(img)
        max_ent = np.log2(256)
        assert 0 <= ent <= max_ent


class TestAllMetrics:
    """一键计算测试"""

    def test_compute_all_returns_all_keys(self):
        np.random.seed(42)
        img1 = np.random.rand(32, 32)
        img2 = np.random.rand(32, 32)
        metrics = compute_all_metrics(img1, img2)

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

    def test_compute_all_values_are_finite(self):
        np.random.seed(42)
        img1 = np.random.rand(32, 32)
        img2 = np.random.rand(32, 32)
        metrics = compute_all_metrics(img1, img2)
        for key, val in metrics.items():
            assert np.isfinite(val), f"{key} 不是有限值: {val}"


class TestRating:
    """评价等级测试"""

    def test_rate_psnr(self):
        assert rate_psnr(45) == "优秀"
        assert rate_psnr(35) == "良好"
        assert rate_psnr(25) == "一般"
        assert rate_psnr(15) == "差"

    def test_rate_ssim(self):
        assert rate_ssim(0.96) == "优秀"
        assert rate_ssim(0.90) == "良好"
        assert rate_ssim(0.75) == "一般"
        assert rate_ssim(0.50) == "差"

    def test_rate_ncc(self):
        assert rate_ncc(0.96) == "优秀"
        assert rate_ncc(0.90) == "良好"
        assert rate_ncc(0.75) == "一般"
        assert rate_ncc(0.50) == "差"
