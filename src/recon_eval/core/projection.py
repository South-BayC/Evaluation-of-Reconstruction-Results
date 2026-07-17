"""点云→2D 投影引擎"""
from typing import Tuple, Optional
import numpy as np
from scipy.ndimage import gaussian_filter


def project_points(
    points: np.ndarray,
    intensities: np.ndarray,
    view_angle: str = "side",
    image_size: Tuple[int, int] = (512, 512),
    custom_angle: Optional[float] = None,
    rotation: int = 0,
    smooth_sigma: Optional[float] = 1.5,
    reference_scale: Optional[float] = None,
) -> np.ndarray:
    """
    将点云投影到指定视角的 2D 图像，支持坐标平面内旋转。

    投影方式：将点云坐标映射到指定平面，然后通过强度累积生成灰度图。
    rotation 参数在栅格化之前旋转 2D 坐标，因此输出图像尺寸始终保持一致，
    避免了 np.rot90 导致的高宽互换问题。

    Args:
        points: (N, 3) 点云坐标
        intensities: (N,) 强度值
        view_angle: "front" | "side" | "top" | "custom"
        image_size: (height, width) 输出图像尺寸
        custom_angle: 自定义视角时的角度（度），仅 view_angle="custom" 时使用
        rotation: 投影平面内的旋转角度（度，90 的倍数），
                  在栅格化前旋转 2D 坐标，保持输出尺寸不变
        smooth_sigma: 高斯平滑 sigma 值，用于消除点云规则网格导致的棋盘格伪影。
                      默认 1.5。None 则不平滑。
        reference_scale: 统一像素/单位缩放比。传入后所有视角使用相同比例，
                         确保同一物理尺寸在不同视角中映射到相同像素数。
                         None（默认）则使用当前按视角独立缩放的行为。

    Returns:
        (H, W) 投影灰度图，值域 [0, ∞)
    """
    if view_angle == "custom" and custom_angle is not None:
        rad = np.deg2rad(custom_angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        rotation_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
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

    1. 计算数据物理范围
    2. 按统一缩放比例映射到像素坐标，内容居中
    3. 累积每个像素内的点的平均强度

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
        # 统一缩放：所有视角使用相同像素/单位比
        pixel_w = round(x_range * reference_scale)
        pixel_h = round(y_range * reference_scale)
    else:
        # 自动缩放：保持宽高比，让内容尽量填满画布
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

    # 归一化到 [0, 1] 再映射到像素坐标
    x_norm = (proj_x - x_min) / x_range
    y_norm = (proj_y - y_min) / y_range

    u = np.clip((x_norm * pixel_w).astype(np.int32) + x_off, 0, w - 1)
    v = np.clip((y_norm * pixel_h).astype(np.int32) + y_off, 0, h - 1)

    # 强度累积（平均强度）
    accumulator = np.zeros(image_size, dtype=np.float64)
    count_map = np.zeros(image_size, dtype=np.int32)

    pts = list(zip(v.tolist(), u.tolist()))
    intensities_list = intensities.tolist()
    for i in range(len(pts)):
        vi, ui = pts[i]
        accumulator[vi, ui] += intensities_list[i]
        count_map[vi, ui] += 1

    # 平均
    mask = count_map > 0
    accumulator[mask] /= count_map[mask]

    return accumulator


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
