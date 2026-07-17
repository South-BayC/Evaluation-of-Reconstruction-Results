"""图像预处理：强度归一化、尺度匹配、平滑去噪和二值质心对齐"""
from typing import Tuple, Optional, NamedTuple, Dict
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


class ScaleInfo(NamedTuple):
    """记录图像缩放过程的详细信息，用于报告溯源。

    scale_factors 跟踪投影图像的缩放因子。
    - to_photo: 投影缩放，scale_factors = 投影的实际缩放因子
    - to_proj:  照片缩放（投影不变），scale_factors = (1, 1)
    - to_unified: 两者都缩放，scale_factors = 投影的缩放因子
    """
    strategy: str           # "to_photo" | "to_proj" | "to_unified" | "none"
    photo_size: Tuple[int, int]   # (h, w) 缩放前的照片尺寸
    proj_size: Tuple[int, int]    # (h, w) 缩放前的投影尺寸
    result_size: Tuple[int, int]  # (h, w) 缩放后的统一尺寸
    scale_factors: Dict[str, float] = {}  # {"h": ..., "w": ...} 投影缩放因子

    @property
    def scaling_applied(self) -> bool:
        """两图之间是否发生了任何内容缩放（非 none 且尺寸或因子有变化）"""
        if self.strategy == "none":
            return False
        sf_h = self.scale_factors.get("h", 1.0)
        sf_w = self.scale_factors.get("w", 1.0)
        if abs(sf_h - 1.0) > 1e-6 or abs(sf_w - 1.0) > 1e-6:
            return True
        # to_proj: 投影因子为 1.0，但照片确实被缩放了
        if self.strategy == "to_proj":
            return self.photo_size != self.result_size
        return False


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
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    strategy: str = "to_photo",
) -> Tuple[np.ndarray, np.ndarray, ScaleInfo]:
    """
    将两幅图像的内容缩放到一致尺寸，消除尺度差异。

    三种策略：
    - "to_photo": 保持照片尺寸不变，缩放投影内容匹配照片内容（默认，原行为）
    - "to_proj":  保持投影尺寸不变，缩放照片内容匹配投影内容
    - "to_unified": 以两幅内容尺寸的几何平均为中间尺寸，同时缩放两者

    流程：
    1. 检测两图的内容外接矩形
    2. 根据策略计算目标尺寸
    3. 缩放内容并放回原位置

    Returns:
        (img_photo_out, img_proj_out, scale_info):
        - img_photo_out: 处理后的照片
        - img_proj_out:  处理后的投影
        - scale_info: ScaleInfo 记录（含原始尺寸、策略、缩放因子）
    """
    strategies = ("to_photo", "to_proj", "to_unified")
    if strategy not in strategies:
        raise ValueError(f"不支持的缩放策略: '{strategy}'，可选: {strategies}")

    photo_h, photo_w = img_photo.shape
    proj_h, proj_w = img_proj.shape

    # 检测两图的内容外接矩形
    pr_min, pr_max, pc_min, pc_max = _detect_content_bbox(img_photo)
    jr_min, jr_max, jc_min, jc_max = _detect_content_bbox(img_proj)

    photo_content_h = pr_max - pr_min + 1
    photo_content_w = pc_max - pc_min + 1
    proj_content_h = jr_max - jr_min + 1
    proj_content_w = jc_max - jc_min + 1

    if strategy == "to_photo":
        # 照片不变，缩放投影内容到照片内容尺寸
        target_h, target_w = photo_content_h, photo_content_w
        # 裁剪投影内容并缩放到目标尺寸
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        scale_h = target_h / proj_content_h
        scale_w = target_w / proj_content_w
        proj_resized = zoom(proj_cropped, (scale_h, scale_w), order=1)
        # 放回全尺寸画布
        result_proj = _place_centered(proj_resized, photo_h, photo_w)
        result_photo = img_photo.astype(np.float64, copy=False)
        result_size = (photo_h, photo_w)
        scale_factors = {"h": scale_h, "w": scale_w}

    elif strategy == "to_proj":
        # 投影不变，缩放照片内容到投影内容尺寸
        target_h, target_w = proj_content_h, proj_content_w
        # 裁剪照片内容并缩放到目标尺寸
        photo_cropped = img_photo[pr_min : pr_max + 1, pc_min : pc_max + 1]
        scale_h = target_h / photo_content_h
        scale_w = target_w / photo_content_w
        photo_resized = zoom(photo_cropped, (scale_h, scale_w), order=1)
        # 放回全尺寸画布
        result_photo = _place_centered(photo_resized, proj_h, proj_w)
        result_proj = img_proj.astype(np.float64, copy=False)
        result_size = (proj_h, proj_w)
        scale_factors = {"h": 1.0, "w": 1.0}  # 投影未缩放

    elif strategy == "to_unified":
        # 几何平均尺寸作为中间目标
        target_h = max(1, int(np.sqrt(photo_content_h * proj_content_h)))
        target_w = max(1, int(np.sqrt(photo_content_w * proj_content_w)))
        # 缩放照片内容
        photo_cropped = img_photo[pr_min : pr_max + 1, pc_min : pc_max + 1]
        ph_scale = target_h / photo_content_h
        pw_scale = target_w / photo_content_w
        photo_resized = zoom(photo_cropped, (ph_scale, pw_scale), order=1)
        # 缩放投影内容
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        jh_scale = target_h / proj_content_h
        jw_scale = target_w / proj_content_w
        proj_resized = zoom(proj_cropped, (jh_scale, jw_scale), order=1)
        # 统一画布尺寸（两者取大），确保输出图像尺寸一致
        canvas_h = max(photo_h, proj_h)
        canvas_w = max(photo_w, proj_w)
        result_photo = _place_centered(photo_resized, canvas_h, canvas_w)
        result_proj = _place_centered(proj_resized, canvas_h, canvas_w)
        result_size = (canvas_h, canvas_w)
        scale_factors = {"h": jh_scale, "w": jw_scale}

    scale_info = ScaleInfo(
        strategy=strategy,
        photo_size=(photo_h, photo_w),
        proj_size=(proj_h, proj_w),
        result_size=result_size,
        scale_factors=scale_factors,
    )

    return result_photo, result_proj, scale_info


def _place_centered(
    content: np.ndarray, canvas_h: int, canvas_w: int
) -> np.ndarray:
    """将内容数组居中放置到指定尺寸的画布上。"""
    result = np.zeros((canvas_h, canvas_w), dtype=np.float64)
    ch, cw = content.shape
    r_start = max(0, (canvas_h - ch) // 2)
    c_start = max(0, (canvas_w - cw) // 2)
    r_end = min(canvas_h, r_start + ch)
    c_end = min(canvas_w, c_start + cw)
    result[r_start:r_end, c_start:c_end] = content[
        : r_end - r_start, : c_end - c_start
    ]
    return result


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
    scale_strategy: str = "to_photo",
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int], ScaleInfo]:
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
        scale_strategy: 缩放策略 "to_photo" | "to_proj" | "to_unified"

    Returns:
        (norm_photo, aligned_proj, (dx, dy), scale_info)
        - norm_photo: 归一化后的实测照片
        - aligned_proj: 归一化且对齐后的重建投影
        - (dx, dy): 平移偏移量
        - scale_info: 缩放记录（含原始尺寸、策略、缩放因子）
    """
    # 1. 可选平滑
    photo = smooth_image(img_photo, sigma=smooth_sigma) if smooth_sigma else img_photo.astype(np.float64)
    proj = smooth_image(img_proj, sigma=smooth_sigma) if smooth_sigma else img_proj.astype(np.float64)

    # 2. 可选尺度匹配
    scale_info = ScaleInfo(
        strategy="none",
        photo_size=(img_photo.shape[0], img_photo.shape[1]),
        proj_size=(img_proj.shape[0], img_proj.shape[1]),
        result_size=(img_photo.shape[0], img_photo.shape[1]),
        scale_factors={"h": 1.0, "w": 1.0},
    )
    if match_scale:
        photo, proj, scale_info = match_content_size(photo, proj, strategy=scale_strategy)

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

    return norm_photo, aligned_proj, (dx_shift, dy_shift), scale_info
