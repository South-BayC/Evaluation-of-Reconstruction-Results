"""PLY 点云文件读写"""
from typing import Tuple
import numpy as np


def load_ply(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 PLY 点云文件。

    支持两种格式：
    1. 7列: x y z intensity nx ny nz
    2. 10列: x y z intensity nx ny nz r g b

    Args:
        filepath: PLY 文件路径

    Returns:
        points: (N, 3) 坐标数组
        intensities: (N,) 强度数组

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不正确
    """
    points = []
    intensities = []
    header_end = False
    vertex_count = 0
    parsed_count = 0

    with open(filepath, 'r') as f:
        for line in f:
            stripped = line.strip()

            if stripped.startswith("element vertex"):
                vertex_count = int(stripped.split()[-1])

            if stripped == "end_header":
                header_end = True
                continue

            if header_end and parsed_count < vertex_count:
                parts = stripped.split()
                if len(parts) >= 7:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    intensities.append(float(parts[3]))
                    parsed_count += 1

    if len(points) == 0:
        raise ValueError(f"未能从文件中解析出点云数据: {filepath}")

    return np.array(points, dtype=np.float64), np.array(intensities, dtype=np.float64)
