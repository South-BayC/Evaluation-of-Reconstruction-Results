"""点云→2D 投影引擎"""
from typing import Tuple, Optional
import numpy as np
from scipy.ndimage import gaussian_filter


def _is_even_grid(coords: np.ndarray) -> bool:
    """检测坐标值是否构成等间距规则网格。

    以间距中位数为基准，容忍少量缺失层（异常间距）。
    当异常间距占比 < 5% 且其余间距的 CV < 1% 时，仍视为规则网格。
    对于 < 3 个唯一值的情况，保守地返回 True（不阻止面积渲染）。
    """
    if len(coords) < 3:
        return True
    spacings = np.diff(coords)
    base = np.median(spacings)
    if base == 0:
        return True
    # 异常间距：超过基准 1.5 倍的视为缺失层（如间距 2.0 vs 基准 1.0）
    outliers = (spacings > base * 1.5).sum()
    if outliers / len(spacings) < 0.05:
        # 异常占比很小，用正常间距计算 CV
        normal = spacings[spacings <= base * 1.5]
        cv = np.std(normal) / base if base > 0 else 0
        return bool(cv < 0.01)
    # 兜底：原始逻辑
    mean_s = spacings.mean()
    if mean_s == 0:
        return True
    cv = np.std(spacings) / mean_s
    return cv < 0.01


def _rotation_matrix(axis: str, angle_deg: float) -> np.ndarray:
    """构造绕指定坐标轴旋转 angle_deg 度的 3D 旋转矩阵（右手系，度）。

    Args:
        axis: "x" | "y" | "z"
        angle_deg: 旋转角度（度）

    Returns:
        (3, 3) 旋转矩阵 R，使旋转后坐标 = points @ R.T
    """
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    if axis == "x":
        return np.array([
            [1, 0, 0],
            [0, cos_a, -sin_a],
            [0, sin_a, cos_a],
        ])
    if axis == "y":
        return np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a],
        ])
    if axis == "z":
        return np.array([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1],
        ])
    raise ValueError(f"不支持的旋转轴: '{axis}'，可选: 'x', 'y', 'z'")


def project_points(
    points: np.ndarray,
    intensities: np.ndarray,
    view_angle: str = "side",
    image_size: Tuple[int, int] = (512, 512),
    custom_angle: Optional[float] = None,
    custom_axis: str = "y",
    rotation: int = 0,
    smooth_sigma: Optional[float] = None,
    reference_scale: Optional[float] = None,
) -> np.ndarray:
    """
    将点云投影到指定视角的 2D 图像，支持坐标平面内旋转。

    投影方式：将点云坐标映射到指定平面，然后通过强度累积生成灰度图。
    rotation 参数在栅格化之前旋转 2D 坐标，因此输出图像尺寸始终保持一致，
    避免了 np.rot90 导致的高宽互换问题。

    栅格化策略（自动选择）：
      - 规则栅格点云（如重建输出）：使用体素面积渲染，每个重建体素填充其
        在目标图像中对应的整个面积，避免像素间黑色间隙。
      - 不规则/高密点云（如 LiDAR）：使用单像素累积（原始方式）。

    Args:
        points: (N, 3) 点云坐标
        intensities: (N,) 强度值
        view_angle: "front" | "side" | "top" | "custom"
        image_size: (height, width) 输出图像尺寸
        custom_angle: 自定义视角时的角度（度），仅 view_angle="custom" 时使用
        custom_axis: 自定义视角时的旋转轴 "x" | "y" | "z"，
                     仅 view_angle="custom" 时使用。点云绕该轴旋转
                     custom_angle 度后再投影到 XY 平面。
        rotation: 投影平面内的旋转角度（度，90 的倍数），
                  在栅格化前旋转 2D 坐标，保持输出尺寸不变
        smooth_sigma: 高斯平滑 sigma 值。规则栅格点云经过体素面积渲染后
                      已无间隙，默认 None（不平滑）。对于不规则点云，可
                      传入 1.5 等值来抑制噪声。None 则不平滑。
        reference_scale: 统一像素/单位缩放比。传入后所有视角使用相同比例，
                         确保同一物理尺寸在不同视角中映射到相同像素数。
                         None（默认）则使用当前按视角独立缩放的行为。

    Returns:
        (H, W) 投影灰度图，值域 [0, ∞)
    """
    if view_angle == "custom" and custom_angle is not None:
        rotation_matrix = _rotation_matrix(custom_axis, custom_angle)
        rotated = points @ rotation_matrix.T
        base_x, base_y = rotated[:, 0], rotated[:, 1]
    elif view_angle == "front":
        base_x, base_y = points[:, 0], points[:, 1]  # XY 平面
    elif view_angle == "side":
        base_x, base_y = points[:, 2], points[:, 1]  # ZY 平面
    elif view_angle == "top":
        base_x, base_y = points[:, 0], points[:, 2]  # XZ 平面
    else:
        raise ValueError(f"不支持的视角: {view_angle}")

    # 在栅格化前对 2D 坐标施加平面内旋转，确保输出尺寸不变
    if rotation % 360 != 0:
        rad = np.deg2rad(rotation)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        proj_x = base_x * cos_a - base_y * sin_a
        proj_y = base_x * sin_a + base_y * cos_a
    else:
        proj_x, proj_y = base_x, base_y

    image = _rasterize(proj_x, proj_y, intensities, image_size, reference_scale)
    if smooth_sigma:
        image = gaussian_filter(image, sigma=smooth_sigma)
    return image


def _rasterize(
    proj_x: np.ndarray,
    proj_y: np.ndarray,
    intensities: np.ndarray,
    image_size: Tuple[int, int],
    reference_scale: Optional[float] = None,
) -> np.ndarray:
    """
    将投影坐标栅格化为图像，保持数据原始宽高比。

    自动检测点云是否为规则栅格：
      - 规则栅格 → 体素面积渲染（_cell_rasterize），每个重建体素填充其
        对应的整块像素面积，消除"黑网"伪影。
      - 不规则/高密点云 → 单像素累积（_point_rasterize），保留原始行为。

    Args:
        reference_scale: 统一像素/单位缩放比。传入后所有视角使用相同比例，
                        确保同一物理尺寸在不同视角中映射到相同像素数。
                        None 则按画布尺寸自动计算缩放（保持数据填满画布一边）。
    """
    x_min, x_max = proj_x.min(), proj_x.max()
    y_min, y_max = proj_y.min(), proj_y.max()

    x_range = x_max - x_min
    y_range = y_max - y_min

    if x_range == 0:
        x_range = 1
    if y_range == 0:
        y_range = 1

    h, w = image_size

    # 确定缩放比例
    if reference_scale is not None:
        pixel_w = round(x_range * reference_scale)
        pixel_h = round(y_range * reference_scale)
    else:
        scale_x = (w - 1) / x_range
        scale_y = (h - 1) / y_range
        scale = min(scale_x, scale_y)
        pixel_w = round(x_range * scale)
        pixel_h = round(y_range * scale)

    # 内容居中，不超过画布边界
    x_off = max(0, (w - pixel_w) // 2)
    y_off = max(0, (h - pixel_h) // 2)
    pixel_w = min(pixel_w, w)
    pixel_h = min(pixel_h, h)

    # 归一化到 [0, 1]
    x_norm = (proj_x - x_min) / x_range
    y_norm = (proj_y - y_min) / y_range

    # ======== 栅格检测：规则栅格 → 体素面积渲染 ========
    # 当某轴唯一坐标数明显少于投影像素时，若用单点渲染会产生"黑网"伪影：
    # 网格坐标取整后某些像素行/列没有数据，形成周期性黑色条纹。
    # 改用体素面积渲染后，每个网格体素填满其对应像素区域，彻底消除间隙。
    unique_x = np.sort(np.unique(np.round(proj_x, decimals=6)))
    unique_y = np.sort(np.unique(np.round(proj_y, decimals=6)))
    n_u, n_v = len(unique_x), len(unique_y)

    use_cell = (
        _is_even_grid(unique_x) and
        _is_even_grid(unique_y) and
        (
            (1 < n_u < pixel_w // 2) or      # U 方向网格较粗
            (1 < n_v < pixel_h // 2) or      # V 方向网格较粗
            (abs(n_u - pixel_w) > 2 and abs(n_v - pixel_h) > 2)  # 两者均不恰好匹配
        )
    )

    if use_cell:
        return _cell_rasterize(
            x_norm, y_norm, intensities,
            n_u, n_v,
            pixel_w, pixel_h, x_off, y_off, image_size,
        )
    else:
        return _point_rasterize(
            x_norm, y_norm, intensities,
            pixel_w, pixel_h, x_off, y_off, image_size,
        )


def _point_rasterize(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    intensities: np.ndarray,
    pixel_w: int,
    pixel_h: int,
    x_off: int,
    y_off: int,
    image_size: Tuple[int, int],
) -> np.ndarray:
    """
    单像素累积渲染（原始方式）。

    每个点映射到恰好 1 个像素，适合高密/不规则点云。
    """
    h, w = image_size
    u = np.clip((x_norm * pixel_w).astype(np.int32) + x_off, 0, w - 1)
    v = np.clip((y_norm * pixel_h).astype(np.int32) + y_off, 0, h - 1)

    accumulator = np.zeros(image_size, dtype=np.float64)
    count_map = np.zeros(image_size, dtype=np.int32)

    pts = list(zip(v.tolist(), u.tolist()))
    intensities_list = intensities.tolist()
    for i in range(len(pts)):
        vi, ui = pts[i]
        accumulator[vi, ui] += intensities_list[i]
        count_map[vi, ui] += 1

    mask = count_map > 0
    accumulator[mask] /= count_map[mask]
    return accumulator


def _cell_rasterize(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    intensities: np.ndarray,
    n_u: int,
    n_v: int,
    pixel_w: int,
    pixel_h: int,
    x_off: int,
    y_off: int,
    image_size: Tuple[int, int],
) -> np.ndarray:
    """
    体素面积渲染（规则栅格点云专用）。

    两步法：
    1. 在重建原生分辨率 (n_v × n_u) 上累积平均强度
    2. 最近邻上采样到目标投影像素尺寸 (pixel_h × pixel_w)

    这样每个重建体素填满其对应的整块像素区域：
      - 有数据的体素 → 整块填充 → 消除"黑网"
      - 无数据的体素（~20%）→ 保持黑色 → 真实反映重建质量
    """
    h, w = image_size

    # 映射到原生栅格索引
    u_idx = np.clip(np.round(x_norm * (n_u - 1)).astype(np.int32), 0, n_u - 1)
    v_idx = np.clip(np.round(y_norm * (n_v - 1)).astype(np.int32), 0, n_v - 1)

    # 在原生分辨率上累积
    native = np.zeros((n_v, n_u), dtype=np.float64)
    count_map = np.zeros((n_v, n_u), dtype=np.int32)

    for vi, ui, val in zip(v_idx.tolist(), u_idx.tolist(), intensities.tolist()):
        native[vi, ui] += val
        count_map[vi, ui] += 1

    mask = count_map > 0
    native[mask] /= count_map[mask]

    # 最近邻上采样到目标像素尺寸
    # 每个原生体素变为 pixel_h//n_v × pixel_w//n_u 像素块
    v_out = np.clip(
        (np.arange(pixel_h) * n_v // pixel_h).astype(np.int32), 0, n_v - 1)
    u_out = np.clip(
        (np.arange(pixel_w) * n_u // pixel_w).astype(np.int32), 0, n_u - 1)
    upsampled = native[v_out[:, np.newaxis], u_out[np.newaxis, :]]

    # 放置到输出图像（居中偏置）
    result = np.zeros(image_size, dtype=np.float64)
    result[y_off:y_off + pixel_h, x_off:x_off + pixel_w] = upsampled
    return result


def rotate_projection(image: np.ndarray, angle: int) -> np.ndarray:
    """
    旋转投影图像（90° 步进），真实旋转内容，不拉伸变形。

    Args:
        image: (H, W) 输入图像
        angle: 旋转角度，必须是 90 的倍数（90, 180, 270）

    Returns:
        旋转后的图像，尺寸可能随 90°/270° 互换（H↔W）
    """
    if angle % 90 != 0:
        raise ValueError(f"旋转角度必须是 90 的倍数，收到: {angle}")

    k = (angle // 90) % 4
    if k == 0:
        return image.copy()
    return np.rot90(image, k=k)


def flip_projection(image: np.ndarray, direction: str) -> np.ndarray:
    """
    镜像翻转投影图像。

    Args:
        image: (H, W) 输入图像
        direction: "horizontal" | "vertical"

    Returns:
        翻转后的图像
    """
    if direction == "horizontal":
        return np.fliplr(image)
    elif direction == "vertical":
        return np.flipud(image)
    else:
        raise ValueError(f"不支持的翻转方向: {direction}")
