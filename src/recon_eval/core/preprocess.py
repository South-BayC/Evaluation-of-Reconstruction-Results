"""图像预处理：强度归一化、尺度匹配、平滑去噪和二值质心对齐"""
from typing import Tuple, Optional, NamedTuple, Dict
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

# ---- 轮廓匹配参数（依据照片-投影对比实验标定）----
# 采样阈值层：0.05 ~ 0.90，步长 0.05
CONTOUR_LEVELS = np.arange(0.05, 0.95, 0.05)
# 权重：中强度区间 [0.30, 0.75] 权重 1（等离子体主体），其余区间权重 0.2
CONTOUR_WEIGHTS = np.where(
    (CONTOUR_LEVELS >= 0.30) & (CONTOUR_LEVELS <= 0.75), 1.0, 0.2
)
# 面积法/距离法加权最小二乘的通用策略名
CONTOUR_STRATEGIES = ("contour_area", "contour_dist", "contour_median")


class ScaleInfo(NamedTuple):
    """记录图像缩放过程的详细信息，用于报告溯源。

    scale_factors 跟踪投影图像的缩放因子。
    - to_photo: 投影缩放，scale_factors = 投影的实际缩放因子
    - to_proj:  照片缩放（投影不变），scale_factors = (1, 1)
    - to_unified: 两者都缩放，scale_factors = 投影的缩放因子
    """
    strategy: str           # "to_photo" | "to_proj" | "to_unified" | "contour_*" | "aniso_bbox" | "none"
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

def _content_center(image: np.ndarray, threshold: float = 0.02) -> Tuple[float, float]:
    """
    计算内容区域的加权质心 (row, col)，作为距离轮廓测量的中心。
    """
    mask = image > (image.max() * threshold) if image.max() > 0 else (image > 0)
    ys, xs = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    if mask.sum() == 0:
        return image.shape[0] / 2.0, image.shape[1] / 2.0
    return ys[mask].mean(), xs[mask].mean()


def _detect_core_bbox(
    image: np.ndarray, threshold: float = 0.30
) -> Tuple[int, int, int, int]:
    """
    检测等离子体核（高强度区域，默认阈值 0.30）的外接矩形。

    用于核各向异性匹配：以核的尺寸为基准，独立缩放投影的 h/w，
    使核尺寸一致（实验显示该策略 IoU 最高，但可能使内容变形）。
    """
    norm = minmax_normalize(image)
    mask = norm > threshold
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        return _detect_content_bbox(image)
    r_min, r_max = np.argmax(rows), image.shape[0] - np.argmax(rows[::-1]) - 1
    c_min, c_max = np.argmax(cols), image.shape[1] - np.argmax(cols[::-1]) - 1
    return r_min, r_max, c_min, c_max


def _area_equiv_radius(
    image: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """
    计算各强度阈值层内容的等效半径（面积开方换算为半径，sqrt(area/pi)）。

    用于面积法匹配：以各强度层的"圆等效半径"作为轮廓尺寸度量，
    对 0~1 归一化图像按阈值分层统计面积。
    """
    radii = np.zeros(len(levels))
    for i, t in enumerate(levels):
        area = float((image > t).sum())
        radii[i] = np.sqrt(area / np.pi) if area > 0 else 0.0
    return radii


def _dist_radius_profile(
    image: np.ndarray, center: Tuple[float, float], levels: np.ndarray
) -> np.ndarray:
    """
    计算各强度阈值层内容到中心的平均距离（径向轮廓）。

    以中心为原点，在 0~360° 范围内按角度采样射线，
    每条射线上记录该强度层最远像素的半径，最后对所有角度取均值。
    """
    h, w = image.shape
    cy, cx = center
    max_radius = int(np.ceil(np.hypot(h, w)))
    # 采样角度（每 5° 一条射线）
    angles = np.deg2rad(np.arange(0, 360, 5))
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    avg_radius = np.zeros(len(levels))
    for i, t in enumerate(levels):
        mask = image > t
        if not mask.any():
            continue
        radii = np.zeros(len(angles))
        for k in range(len(angles)):
            # 沿射线从中心向外扫描，记录最后一个落在内容内的半径
            r = 0
            for step in range(1, max_radius):
                rr = int(round(cy + sin_a[k] * step))
                cc = int(round(cx + cos_a[k] * step))
                if rr < 0 or rr >= h or cc < 0 or cc >= w:
                    break
                if not mask[rr, cc]:
                    break
                r = step
            radii[k] = r
        avg_radius[i] = radii.mean()
    return avg_radius


def estimate_content_scale(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    method: str = "contour_area",
) -> float:
    """
    基于等离子体强度轮廓估计投影应缩放的统一等比因子。

    注意：这是**单一统一缩放因子**，不是逐轮廓独立缩放，
    保证内容不发生变形。每次评估时用户指定与照片匹配的投影，
    因此每次都需要重新计算。

    Args:
        img_photo: 实测照片（0-255 或 0-1 均可）
        img_proj:  重建投影（0-255 或 0-1 均可）
        method:
            - "contour_area": 面积法加权最小二乘（默认，推荐）
                s = sum(w·a_photo·a_proj) / sum(w·a_proj²)
            - "contour_dist": 距离法加权最小二乘
                s = sum(w·d_photo·d_proj) / sum(w·d_proj²)
            - "contour_median": 距离法中位数
                s = 1 / median(d_proj / d_photo)

    Returns:
        投影缩放因子 s（投影内容乘以 s 后与照片匹配）
    """
    photo = minmax_normalize(img_photo)
    proj = minmax_normalize(img_proj)
    levels = CONTOUR_LEVELS
    weights = CONTOUR_WEIGHTS

    if method == "contour_area":
        a_photo = _area_equiv_radius(photo, levels)
        a_proj = _area_equiv_radius(proj, levels)
        valid = (a_photo > 1.0) & (a_proj > 1.0)
        if not valid.any():
            return 1.0
        w = weights[valid]
        s = float((w * a_photo[valid] * a_proj[valid]).sum() / (w * a_proj[valid] ** 2).sum())

    elif method == "contour_dist":
        p_center = _content_center(photo)
        j_center = _content_center(proj)
        d_photo = _dist_radius_profile(photo, p_center, levels)
        d_proj = _dist_radius_profile(proj, j_center, levels)
        valid = (d_photo > 1.0) & (d_proj > 1.0)
        if not valid.any():
            return 1.0
        w = weights[valid]
        s = float((w * d_photo[valid] * d_proj[valid]).sum() / (w * d_proj[valid] ** 2).sum())

    elif method == "contour_median":
        p_center = _content_center(photo)
        j_center = _content_center(proj)
        d_photo = _dist_radius_profile(photo, p_center, levels)
        d_proj = _dist_radius_profile(proj, j_center, levels)
        valid = (d_photo > 1.0) & (d_proj > 1.0)
        if not valid.any():
            return 1.0
        ratio = d_proj[valid] / d_photo[valid]
        s = float(1.0 / np.median(ratio))

    else:
        raise ValueError(f"不支持的轮廓匹配方法: '{method}'")

    # 防止异常缩放（数值保护）
    if not np.isfinite(s) or s <= 0:
        return 1.0
    return s


def match_content_size(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    strategy: str = "to_photo",
) -> Tuple[np.ndarray, np.ndarray, ScaleInfo]:
    """
    将两幅图像的内容缩放到一致尺寸，消除尺度差异。

    策略：
    - "to_photo": 保持照片尺寸不变，缩放投影内容匹配照片内容（默认，原行为）
    - "to_proj":  保持投影尺寸不变，缩放照片内容匹配投影内容
    - "to_unified": 以两幅内容尺寸的几何平均为中间尺寸，同时缩放两者
    - "contour_area": 面积法加权LS轮廓匹配（推荐默认，统一等比因子）
    - "contour_dist": 距离法加权LS轮廓匹配（统一等比因子）
    - "contour_median": 距离法中位数轮廓匹配（统一等比因子）
    - "aniso_bbox": 各向异性缩放（外轮廓 bbox 独立缩放 h/w，可能变形）
    - "aniso_core": 核各向异性缩放（核 bbox 独立缩放 h/w，实验显示 IoU 最高，但可能变形）
    - "none": 不做内容缩放（两图保持原尺寸，统一到最大画布）

    缩放均保持内容宽高比（等比缩放），避免独立缩放 H/W 造成内容变形。

    流程：
    1. 检测两图的内容外接矩形
    2. 根据策略计算目标尺寸（取 min 缩放因子，保证内容完整且不变形）
    3. 等比缩放内容并放回原位置

    Returns:
        (img_photo_out, img_proj_out, scale_info):
        - img_photo_out: 处理后的照片
        - img_proj_out:  处理后的投影
        - scale_info: ScaleInfo 记录（含原始尺寸、策略、缩放因子）
    """
    strategies = (
        "to_photo", "to_proj", "to_unified",
        *CONTOUR_STRATEGIES,
        "aniso_bbox", "aniso_core",
        "none",
    )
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
        # 照片不变，等比缩放投影内容匹配照片内容
        target_h, target_w = photo_content_h, photo_content_w
        scale = min(target_h / proj_content_h, target_w / proj_content_w)
        # 裁剪投影内容并等比缩放到目标尺寸
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        proj_resized = zoom(proj_cropped, (scale, scale), order=1)
        # 放回全尺寸画布
        result_proj = _place_centered(proj_resized, photo_h, photo_w)
        result_photo = img_photo.astype(np.float64, copy=False)
        result_size = (photo_h, photo_w)
        scale_factors = {"h": scale, "w": scale}

    elif strategy == "to_proj":
        # 投影不变，等比缩放照片内容匹配投影内容
        target_h, target_w = proj_content_h, proj_content_w
        scale = min(target_h / photo_content_h, target_w / photo_content_w)
        # 裁剪照片内容并等比缩放到目标尺寸
        photo_cropped = img_photo[pr_min : pr_max + 1, pc_min : pc_max + 1]
        photo_resized = zoom(photo_cropped, (scale, scale), order=1)
        # 放回全尺寸画布
        result_photo = _place_centered(photo_resized, proj_h, proj_w)
        result_proj = img_proj.astype(np.float64, copy=False)
        result_size = (proj_h, proj_w)
        scale_factors = {"h": 1.0, "w": 1.0}  # 投影未缩放

    elif strategy == "to_unified":
        # 几何平均尺寸作为中间目标
        target_h = max(1, int(np.sqrt(photo_content_h * proj_content_h)))
        target_w = max(1, int(np.sqrt(photo_content_w * proj_content_w)))
        # 等比缩放照片内容
        photo_cropped = img_photo[pr_min : pr_max + 1, pc_min : pc_max + 1]
        ph_scale = min(target_h / photo_content_h, target_w / photo_content_w)
        photo_resized = zoom(photo_cropped, (ph_scale, ph_scale), order=1)
        # 等比缩放投影内容
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        jh_scale = min(target_h / proj_content_h, target_w / proj_content_w)
        proj_resized = zoom(proj_cropped, (jh_scale, jh_scale), order=1)
        # 统一画布尺寸（两者取大），确保输出图像尺寸一致
        canvas_h = max(photo_h, proj_h)
        canvas_w = max(photo_w, proj_w)
        result_photo = _place_centered(photo_resized, canvas_h, canvas_w)
        result_proj = _place_centered(proj_resized, canvas_h, canvas_w)
        result_size = (canvas_h, canvas_w)
        scale_factors = {"h": jh_scale, "w": jh_scale}

    elif strategy in CONTOUR_STRATEGIES:
        # 强度轮廓匹配：投影等比缩放（统一因子 s），照片不变
        s = estimate_content_scale(img_photo, img_proj, method=strategy)
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        proj_resized = zoom(proj_cropped, (s, s), order=1)
        result_proj = _place_centered(proj_resized, photo_h, photo_w)
        result_photo = img_photo.astype(np.float64, copy=False)
        result_size = (photo_h, photo_w)
        scale_factors = {"h": s, "w": s}

    elif strategy == "aniso_bbox":
        # 各向异性：按外轮廓 bbox 独立缩放 h/w（仅作实验对比选项）
        scale_h = photo_content_h / proj_content_h
        scale_w = photo_content_w / proj_content_w
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        proj_resized = zoom(proj_cropped, (scale_h, scale_w), order=1)
        result_proj = _place_centered(proj_resized, photo_h, photo_w)
        result_photo = img_photo.astype(np.float64, copy=False)
        result_size = (photo_h, photo_w)
        scale_factors = {"h": scale_h, "w": scale_w}

    elif strategy == "aniso_core":
        # 核各向异性：按等离子体核（0.30 阈值层）bbox 独立缩放 h/w
        # 实验显示该策略 IoU 最高（0.800），但内容可能变形（仅作实验对比选项）
        pr_c, pr_c_max, pc_c, pc_c_max = _detect_core_bbox(img_photo)
        jr_c, jr_c_max, jc_c, jc_c_max = _detect_core_bbox(img_proj)
        photo_core_h = pr_c_max - pr_c + 1
        photo_core_w = pc_c_max - pc_c + 1
        proj_core_h = jr_c_max - jr_c + 1
        proj_core_w = jc_c_max - jc_c + 1
        scale_h = photo_core_h / proj_core_h
        scale_w = photo_core_w / proj_core_w
        proj_cropped = img_proj[jr_min : jr_max + 1, jc_min : jc_max + 1]
        proj_resized = zoom(proj_cropped, (scale_h, scale_w), order=1)
        result_proj = _place_centered(proj_resized, photo_h, photo_w)
        result_photo = img_photo.astype(np.float64, copy=False)
        result_size = (photo_h, photo_w)
        scale_factors = {"h": scale_h, "w": scale_w}

    elif strategy == "none":
        # 不做内容缩放：统一到最大画布，内容原样居中放置
        canvas_h = max(photo_h, proj_h)
        canvas_w = max(photo_w, proj_w)
        result_photo = _place_centered(img_photo.astype(np.float64), canvas_h, canvas_w)
        result_proj = _place_centered(img_proj.astype(np.float64), canvas_h, canvas_w)
        result_size = (canvas_h, canvas_w)
        scale_factors = {"h": 1.0, "w": 1.0}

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
    scale_strategy: str = "contour_area",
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
        scale_strategy: 缩放策略
            "contour_area" | "contour_dist" | "contour_median"（强度轮廓匹配）
            "to_photo" | "to_proj" | "to_unified"（外接矩形等比）
            "aniso_bbox" | "none"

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
    aligned_proj = _shift_image(norm_proj, dy=-dy_shift, dx=-dx_shift)

    return norm_photo, aligned_proj, (dx_shift, dy_shift), scale_info


def _shift_image(
    img: np.ndarray, dy: int, dx: int
) -> np.ndarray:
    """平移图像（非循环）。

    内容平移 (dy, dx) 像素：超出画布的部分被丢弃，空出的区域填 0。
    与 np.roll（循环移位）不同，不会让内容环绕到画布对侧，
    避免对齐后内容宽度被人为撑满画布，造成"拉伸"假象。

    Args:
        img: 输入图像 (h, w)
        dy: 行方向平移量（正数向下）
        dx: 列方向平移量（正数向右）

    Returns:
        平移后的图像，尺寸与输入一致
    """
    h, w = img.shape
    result = np.zeros_like(img)

    # 源区域：实际有内容的部分
    r0 = max(0, -dy)
    r1 = min(h, h - dy)
    c0 = max(0, -dx)
    c1 = min(w, w - dx)
    if r1 > r0 and c1 > c0:
        result[r0 + dy : r1 + dy, c0 + dx : c1 + dx] = img[r0:r1, c0:c1]
    return result
