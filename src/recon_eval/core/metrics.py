"""评价指标计算模块

严格遵循《侧视图评价方案.md》第二章和第三章的全部指标定义。
"""
from typing import Tuple, Dict
import numpy as np
from scipy.ndimage import gaussian_filter


# ==================== 统计误差指标 ====================


def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """均方误差 (MSE)"""
    return float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))


def compute_rmse(img1: np.ndarray, img2: np.ndarray) -> float:
    """均方根误差 (RMSE)"""
    return float(np.sqrt(compute_mse(img1, img2)))


def compute_nrmse_energy(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    NRMSE 定义1——按信号能量归一化（李辉,2007）

    NRMSE = sqrt( sum((I1 - I2)^2) / sum(I1^2) )
    """
    diff = img1.astype(np.float64) - img2.astype(np.float64)
    numerator = np.sum(diff ** 2)
    denominator = np.sum(img1.astype(np.float64) ** 2)
    if denominator == 0:
        return 0.0
    return float(np.sqrt(numerator / denominator))


def compute_nrmse_std(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    NRMSE 定义2——按标准差归一化（陈艺诺,2021; Deng,2020）

    NRMSE = RMSE / sigma_photo
    """
    sigma = np.std(img1.astype(np.float64))
    if sigma == 0:
        return 0.0
    return float(compute_rmse(img1, img2) / sigma)


def compute_nrmse_range(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    NRMSE 定义3——按值域归一化

    NRMSE = RMSE / (max(I1) - min(I1))
    """
    rng = float(img1.max() - img1.min())
    if rng == 0:
        return 0.0
    return float(compute_rmse(img1, img2) / rng)


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    峰值信噪比 (PSNR)

    PSNR = 10 * log10(max(I1)^2 / MSE)
    归一化后 max = 1，故 PSNR = -10 * log10(MSE)
    """
    mse = compute_mse(img1, img2)
    if mse == 0:
        return float('inf')
    max_val = float(img1.max())
    return float(10 * np.log10(max_val ** 2 / mse))


def compute_mae(img1: np.ndarray, img2: np.ndarray) -> float:
    """平均绝对误差 (MAE)"""
    return float(np.mean(np.abs(img1.astype(np.float64) - img2.astype(np.float64))))


def compute_mape(img1: np.ndarray, img2: np.ndarray, eps: float = 1e-8) -> float:
    """
    平均绝对百分比误差 (MAPE)

    MAPE = mean( |I1 - I2| / (|I1| + eps) ) * 100%
    """
    diff = np.abs(img1.astype(np.float64) - img2.astype(np.float64))
    denominator = np.abs(img1.astype(np.float64)) + eps
    return float(np.mean(diff / denominator) * 100)


# ==================== 图像质量指标 ====================


def compute_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    k1: float = 0.01,
    k2: float = 0.03,
    sigma: float = 1.5,
) -> float:
    """
    结构相似性指数 (SSIM)

    SSIM(x,y) = (2*mu_x*mu_y + C1)(2*sigma_xy + C2) /
                (mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2)

    使用高斯滤波器计算局部统计量。
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    L = max(img1.max(), img2.max()) - min(img1.min(), img2.min())
    if L == 0:
        L = 1.0

    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2

    mu1 = gaussian_filter(img1, sigma)
    mu2 = gaussian_filter(img2, sigma)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(img1 ** 2, sigma) - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma) - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma) - mu1_mu2

    sigma1_sq = np.maximum(sigma1_sq, 0)
    sigma2_sq = np.maximum(sigma2_sq, 0)

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return float(np.mean(ssim_map))


def compute_ncc(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    归一化相关系数 (NCC)——Pearson 相关系数

    NCC = E[(I1 - mu1)(I2 - mu2)] / (sigma1 * sigma2)
    """
    img1_f = img1.astype(np.float64).ravel()
    img2_f = img2.astype(np.float64).ravel()

    mu1, mu2 = img1_f.mean(), img2_f.mean()
    std1, std2 = img1_f.std(), img2_f.std()

    if std1 == 0 or std2 == 0:
        return 0.0

    return float(np.mean((img1_f - mu1) * (img2_f - mu2)) / (std1 * std2))


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """计算 Pearson 相关系数"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ma, mb = a.mean(), b.mean()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.mean((a - ma) * (b - mb)) / (sa * sb))


def compute_profile_correlation(
    img1: np.ndarray, img2: np.ndarray
) -> Tuple[float, float, float]:
    """
    剖面相关性：X方向、Y方向及平均。

    X方向：每列均值 Px(j) = (1/M) * sum_i I(i,j)
    Y方向：每行均值 Py(i) = (1/N) * sum_j I(i,j)

    Returns:
        (rX, rY, rAvg)
    """
    px1 = np.mean(img1, axis=0)
    px2 = np.mean(img2, axis=0)
    rx = _pearson_r(px1, px2)

    py1 = np.mean(img1, axis=1)
    py2 = np.mean(img2, axis=1)
    ry = _pearson_r(py1, py2)

    return rx, ry, (rx + ry) / 2


def compute_gradient_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    梯度相关性——评估边缘和纹理一致性。

    使用中心差分格式计算梯度（规范 3.4 节）：
        Gx(i,j) = (I(i+1,j) - I(i-1,j)) / 2
        Gy(i,j) = (I(i,j+1) - I(i,j-1)) / 2

    GC = (r_Gx + r_Gy) / 2
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # X方向梯度（中心差分，只取内点）
    gx1 = (img1[2:, 1:-1] - img1[:-2, 1:-1]) / 2
    gx2 = (img2[2:, 1:-1] - img2[:-2, 1:-1]) / 2

    # Y方向梯度（中心差分，只取内点）
    gy1 = (img1[1:-1, 2:] - img1[1:-1, :-2]) / 2
    gy2 = (img2[1:-1, 2:] - img2[1:-1, :-2]) / 2

    rx = _pearson_r(gx1.ravel(), gx2.ravel())
    ry = _pearson_r(gy1.ravel(), gy2.ravel())

    return (rx + ry) / 2


def compute_histogram_correlation(
    img1: np.ndarray, img2: np.ndarray, bins: int = 256
) -> float:
    """
    直方图相关性——评估整体强度分布相似性。

    先将归一化图像量化回 256 级灰度，计算直方图 Pearson 相关系数。
    """
    q1 = np.clip((img1 * (bins - 1)).astype(np.int32), 0, bins - 1)
    q2 = np.clip((img2 * (bins - 1)).astype(np.int32), 0, bins - 1)

    h1 = np.bincount(q1.ravel(), minlength=bins).astype(np.float64)
    h2 = np.bincount(q2.ravel(), minlength=bins).astype(np.float64)

    h1 /= (h1.sum() + 1e-10)
    h2 /= (h2.sum() + 1e-10)

    return _pearson_r(h1, h2)


def compute_image_entropy(image: np.ndarray, bins: int = 256) -> float:
    """
    图像熵——Shannon 熵，衡量图像信息丰富程度。

    E = -sum(p(k) * log2(p(k)))
    约定：0 * log2(0) = 0
    """
    quantized = np.clip((image * (bins - 1)).astype(np.int32), 0, bins - 1)
    hist = np.bincount(quantized.ravel(), minlength=bins).astype(np.float64)
    hist /= hist.sum()

    nonzero = hist > 0
    entropy = -np.sum(hist[nonzero] * np.log2(hist[nonzero]))

    return float(entropy)


# ==================== 综合接口 ====================


def compute_all_metrics(
    img_photo: np.ndarray, img_proj: np.ndarray
) -> Dict[str, float]:
    """
    一键计算全部评价指标。

    Args:
        img_photo: 已归一化且对齐的实测照片
        img_proj: 已归一化且对齐的重建投影

    Returns:
        {指标名: 数值} 字典
    """
    metrics = {}

    # 统计误差
    metrics["mse"] = compute_mse(img_photo, img_proj)
    metrics["rmse"] = compute_rmse(img_photo, img_proj)
    metrics["nrmse_energy"] = compute_nrmse_energy(img_photo, img_proj)
    metrics["nrmse_std"] = compute_nrmse_std(img_photo, img_proj)
    metrics["nrmse_range"] = compute_nrmse_range(img_photo, img_proj)
    metrics["psnr"] = compute_psnr(img_photo, img_proj)
    metrics["mae"] = compute_mae(img_photo, img_proj)
    metrics["mape"] = compute_mape(img_photo, img_proj)

    # 图像质量
    metrics["ssim"] = compute_ssim(img_photo, img_proj)
    metrics["ncc"] = compute_ncc(img_photo, img_proj)
    rx, ry, ravg = compute_profile_correlation(img_photo, img_proj)
    metrics["profile_x"] = rx
    metrics["profile_y"] = ry
    metrics["profile_avg"] = ravg
    metrics["gradient_corr"] = compute_gradient_correlation(img_photo, img_proj)
    metrics["histogram_corr"] = compute_histogram_correlation(img_photo, img_proj)
    metrics["entropy_photo"] = compute_image_entropy(img_photo)
    metrics["entropy_proj"] = compute_image_entropy(img_proj)

    return metrics


# ==================== 评价等级 ====================


def rate_psnr(psnr: float) -> str:
    """PSNR 评价等级（规范 2.3 节）"""
    if psnr >= 40:
        return "优秀"
    elif psnr >= 30:
        return "良好"
    elif psnr >= 20:
        return "一般"
    else:
        return "差"


def rate_ssim(ssim: float) -> str:
    """SSIM 评价等级（规范 3.1 节）"""
    if ssim >= 0.95:
        return "优秀"
    elif ssim >= 0.85:
        return "良好"
    elif ssim >= 0.70:
        return "一般"
    else:
        return "差"


def rate_ncc(ncc: float) -> str:
    """NCC 评价等级"""
    if ncc >= 0.95:
        return "优秀"
    elif ncc >= 0.85:
        return "良好"
    elif ncc >= 0.70:
        return "一般"
    else:
        return "差"


def rate_mse(mse: float) -> str:
    """MSE 评价等级（越小越好）"""
    if mse < 0.0001:
        return "优秀"
    elif mse < 0.001:
        return "良好"
    elif mse < 0.01:
        return "一般"
    else:
        return "差"


def rate_rmse(rmse: float) -> str:
    """RMSE 评价等级（越小越好）"""
    if rmse < 0.01:
        return "优秀"
    elif rmse < 0.03:
        return "良好"
    elif rmse < 0.1:
        return "一般"
    else:
        return "差"


def rate_nrmse(nrmse: float) -> str:
    """NRMSE 评价等级（越小越好）"""
    if nrmse < 0.05:
        return "优秀"
    elif nrmse < 0.15:
        return "良好"
    elif nrmse < 0.30:
        return "一般"
    else:
        return "差"


def rate_mae(mae: float) -> str:
    """MAE 评价等级（越小越好）"""
    if mae < 0.005:
        return "优秀"
    elif mae < 0.02:
        return "良好"
    elif mae < 0.05:
        return "一般"
    else:
        return "差"


def rate_mape(mape: float) -> str:
    """MAPE 评价等级（百分比，越小越好）"""
    if mape < 1.0:
        return "优秀"
    elif mape < 5.0:
        return "良好"
    elif mape < 15.0:
        return "一般"
    else:
        return "差"


def rate_correlation(r: float) -> str:
    """相关系数评价等级（越大越好，用于剖面/梯度/直方图相关性）"""
    if r >= 0.95:
        return "优秀"
    elif r >= 0.85:
        return "良好"
    elif r >= 0.70:
        return "一般"
    else:
        return "差"


def evaluate_all_rates(metrics: Dict[str, float]) -> Dict[str, str]:
    """返回全部指标的评级"""
    return {
        "psnr": rate_psnr(metrics["psnr"]),
        "ssim": rate_ssim(metrics["ssim"]),
        "ncc": rate_ncc(metrics["ncc"]),
        "mse": rate_mse(metrics["mse"]),
        "rmse": rate_rmse(metrics["rmse"]),
        "nrmse_energy": rate_nrmse(metrics["nrmse_energy"]),
        "nrmse_std": rate_nrmse(metrics["nrmse_std"]),
        "nrmse_range": rate_nrmse(metrics["nrmse_range"]),
        "mae": rate_mae(metrics["mae"]),
        "mape": rate_mape(metrics["mape"]),
        "profile_x": rate_correlation(metrics["profile_x"]),
        "profile_y": rate_correlation(metrics["profile_y"]),
        "gradient_corr": rate_correlation(metrics["gradient_corr"]),
        "histogram_corr": rate_correlation(metrics["histogram_corr"]),
    }
