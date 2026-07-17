"""图像预处理：强度归一化、尺度匹配、平滑去噪和二值质心对齐"""
from typing import Tuple, Optional
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def minmax_normalize(image: np.ndarray) -> np.ndarray:
    """
    Min-Max 归一化至 [0, 1]。

    I_hat = (I - I_min) / (I_max - I_min)

    保留原始强度分布形状，适用于两幅图像结构相似仅幅度不同的场景。
    """
    img = image.astype(np.float64)
    i_min, i_max = img.min(), img.max()
    if i_max == i_min:
        return np.zeros_like(img)
    return (img - i_min) / (i_max - i_min)


def zscore_normalize(image: np.ndarray) -> np.ndarray:
    """
    Z-Score 归一化（零均值单位方差）。

    I_hat = (I - mu) / sigma

    适用于背景区域占比差异较大的场景。
    """
    img = image.astype(np.float64)
    mu, sigma = img.mean(), img.std()
    if sigma == 0:
        return np.zeros_like(img)
    return (img - mu) / sigma


def smooth_image(image: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """
    高斯平滑，用于抑制点云规则网格导致的投影棋盘格伪影。
    sigma=1.5 可在保留整体形状的同时有效消除网格纹理。
    """
    return gaussian_filter(image.astype(np.float64), sigma=sigma)


def _detect_content_bbox(
    image: np.ndarray, threshold: float = 0.02
) -> Tuple[int, int, int, int]:
    """
    检测图像中非背景区域的外接矩形。

    Returns:
        (r_min, r_max, c_min, c_max): 行和列的起止范围
    """
    mask = image > (image.max() * threshold) if image.max() > 0 else (image > 0)
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return 0, image.shape[0] - 1, 0, image.shape[1] - 1
    r_min, r_max = np.argmax(rows), image.shape[0] - np.argmax(rows[::-1]) - 1
    c_min, c_max = np.argmax(cols), image.shape[1] - np.argmax(cols[::-1]) - 1
    return r_min, r_max, c_min, c_max


def match_content_size(
    img_photo: np.ndarray, img_proj: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将两幅图像的内容缩放到一致尺寸，消除尺度差异。

    流程：
    1. 检测照片内容外接矩形
    2. 将投影内容裁剪并缩放到与照片内容相同的像素尺寸
    3. 将缩放后的投影内容放回对应位置

    Returns:
        (img_photo, img_proj_matched): 照片不变，投影内容已尺度匹配
    """
    r_min, r_max, c_min, c_max = _detect_content_bbox(img_photo)
    target_h = r_max - r_min + 1
    target_w = c_max - c_min + 1

    # 裁剪投影内容
    pr_min, pr_max, pc_min, pc_max = _detect_content_bbox(img_proj)
    proj_cropped = img_proj[pr_min : pr_max + 1, pc_min : pc_max + 1]

    # 缩放到照片内容尺寸
    from scipy.ndimage import zoom
    scale_h = target_h / proj_cropped.shape[0]
    scale_w = target_w / proj_cropped.shape[1]
    proj_resized = zoom(proj_cropped, (scale_h, scale_w), order=1)

    # 将缩放后的投影放回全尺寸图像的对应位置
    result = np.zeros_like(img_proj)
    h, w = proj_resized.shape
    # 以照片内容位置为中心放置
    r_start = max(0, (img_proj.shape[0] - h) // 2)
    c_start = max(0, (img_proj.shape[1] - w) // 2)
    r_end = min(img_proj.shape[0], r_start + h)
    c_end = min(img_proj.shape[1], c_start + w)
    result[r_start:r_end, c_start:c_end] = proj_resized[
        : r_end - r_start, : c_end - c_start
    ]

    return img_photo, result


def align_by_centroid(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    threshold: float = 0.02,
) -> Tuple[int, int]:
    """
    基于二值质心的图像对齐。

    通过对内容掩膜的质心进行配准，相比 FFT 相位相关对纹理差异更鲁棒。

    Returns:
        (dy_shift, dx_shift): 将投影对齐到照片所需的平移量（像素）
    """
    def _binary_centroid(img):
        mask = img > (img.max() * threshold) if img.max() > 0 else (img > 0)
        ys, xs = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
        return ys[mask].mean(), xs[mask].mean()

    p_cy, p_cx = _binary_centroid(img_photo)
    j_cy, j_cx = _binary_centroid(img_proj)

    # 投影在照片下方/右方 → 需要向上/左移
    dy_shift = round(j_cy - p_cy)
    dx_shift = round(j_cx - p_cx)

    return dy_shift, dx_shift


def _phase_correlation(
    img1: np.ndarray, img2: np.ndarray
) -> Tuple[int, int]:
    """
    FFT 相位相关法计算两幅图像之间的平移偏移量。

    基于互功率谱的逆傅里叶变换峰值定位，对强度差异具有鲁棒性。

    Returns:
        (dx, dy): img2 相对于 img1 的平移偏移量（像素）
    """
    f1 = np.fft.fft2(img1)
    f2 = np.fft.fft2(img2)

    cross_power = (f1 * np.conj(f2)) / (np.abs(f1 * np.conj(f2)) + 1e-10)
    cc = np.fft.ifft2(cross_power)
    cc = np.abs(cc)

    peak = np.unravel_index(np.argmax(cc), cc.shape)

    h, w = img1.shape
    dy = (peak[0] + h // 2) % h - h // 2
    dx = (peak[1] + w // 2) % w - w // 2

    return dx, dy


def align_images(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    norm_method: str = "minmax",
    smooth_sigma: Optional[float] = None,
    match_scale: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    完整预处理流水线：可选平滑 → 可选尺度匹配 → 归一化 → 二值质心对齐。

    注意：投影已由 project_points 默认做高斯平滑（smooth_sigma=1.5），
    因此本函数默认不再重复平滑。如需额外平滑，传入 smooth_sigma 值。

    Args:
        img_photo: 实测照片
        img_proj: 重建投影图
        norm_method: "minmax" | "zscore"
        smooth_sigma: 高斯平滑 sigma（None 或 0 表示不平滑）
        match_scale: 是否匹配内容尺度

    Returns:
        (norm_photo, aligned_proj, (dx, dy))
        - norm_photo: 归一化后的实测照片
        - aligned_proj: 归一化且对齐后的重建投影
        - (dx, dy): 平移偏移量
    """
    # 1. 可选平滑
    photo = smooth_image(img_photo, sigma=smooth_sigma) if smooth_sigma else img_photo.astype(np.float64)
    proj = smooth_image(img_proj, sigma=smooth_sigma) if smooth_sigma else img_proj.astype(np.float64)

    # 2. 可选尺度匹配
    if match_scale:
        photo, proj = match_content_size(photo, proj)

    # 3. 归一化
    if norm_method == "minmax":
        norm_photo = minmax_normalize(photo)
        norm_proj = minmax_normalize(proj)
    elif norm_method == "zscore":
        norm_photo = zscore_normalize(photo)
        norm_proj = zscore_normalize(proj)
    else:
        raise ValueError(f"不支持的归一化方法: {norm_method}")

    # 4. 二值质心对齐（比 FFT 相位相关更鲁棒）
    dy_shift, dx_shift = align_by_centroid(norm_photo, norm_proj)
    aligned_proj = np.roll(norm_proj, shift=(-dy_shift, -dx_shift), axis=(0, 1))

    return norm_photo, aligned_proj, (dx_shift, dy_shift)
