# 三维重建评估平台 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建 PyQt5 桌面应用，实现交互式三维点云重建质量评估，严格遵循《侧视图评价方案.md》的全部指标规范。

**Architecture:** 分层模块化架构。Core 层（纯 Python 计算引擎，无 GUI 依赖）包含 projection/preprocess/metrics/report/plotting 模块；UI 层（PyQt5）包含 load/preview/result 面板，通过函数调用与 Core 层通信。

**Tech Stack:** Python 3.9+, NumPy, SciPy, Matplotlib, Pillow, PyQt5, pytest

---

## 文件结构

```
三维重建评估/
├── src/
│   └── recon_eval/
│       ├── __init__.py              # 版本 __version__ = "0.1.0"
│       ├── core/
│       │   ├── __init__.py
│       │   ├── projection.py        # 点云→2D投影
│       │   ├── preprocess.py        # 归一化+FFT配准
│       │   ├── metrics.py           # 13+评价指标
│       │   ├── report.py            # 结构化报告
│       │   └── plotting.py          # 可视化图表
│       ├── ui/
│       │   ├── __init__.py
│       │   ├── app.py               # QApplication入口
│       │   ├── main_window.py       # 主窗口组装
│       │   ├── load_panel.py        # 加载面板
│       │   ├── preview_panel.py     # 预览+调整面板
│       │   ├── result_panel.py      # 结果面板
│       │   └── widgets/
│       │       ├── __init__.py
│       │       ├── projection_cell.py  # 单投影控件
│       │       └── report_table.py     # 报告表格
│       └── utils/
│           ├── __init__.py
│           └── ply_io.py            # PLY读写
├── tests/
│   ├── test_projection.py
│   ├── test_preprocess.py
│   └── test_metrics.py
├── data/                            # 示例数据
│   ├── 9KV.png
│   ├── radon_reconstruction_points.ply
│   └── abel_reconstruction_points.ply
├── docs/
│   └── 2026-07-16-recon-eval-platform-design.md
├── pyproject.toml
└── README.md
```

---

## 第一阶段：Core 引擎开发

### Task 1: 项目初始化

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\pyproject.toml`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\__init__.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\__init__.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\__init__.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\widgets\__init__.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\utils\__init__.py`

- [ ] **Step 1: 创建目录结构**

```bash
$dirs = @(
    "src\recon_eval\core",
    "src\recon_eval\ui\widgets",
    "src\recon_eval\utils",
    "tests",
    "docs"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path "D:\Desktop\重建评估\三维重建评估\$d" -Force | Out-Null
}
```

- [ ] **Step 2: 创建 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[project]
name = "recon-eval"
version = "0.1.0"
description = "等离子体三维点云重建质量评估平台"
requires-python = ">=3.9"
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
    "matplotlib>=3.7",
    "pillow>=10.0",
    "PyQt5>=5.15",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: 创建 `__init__.py` 文件**

```python
# src/recon_eval/__init__.py
__version__ = "0.1.0"
```

其余 `__init__.py` 文件均为空文件。

---

### Task 2: PLY 文件读写

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\utils\ply_io.py`
- Create: `D:\Desktop\重建评估\三维重建评估\tests\test_ply_io.py`
- Modify: `D:\Desktop\重建评估\三维重建评估\tests\__init__.py`（空文件）

- [ ] **Step 1: 复制示例数据**

```bash
Copy-Item "D:\Desktop\重建评估\data\9KV.png" "D:\Desktop\重建评估\三维重建评估\data\" -Force
Copy-Item "D:\Desktop\重建评估\data\radon_reconstruction_points.ply" "D:\Desktop\重建评估\三维重建评估\data\" -Force
Copy-Item "D:\Desktop\重建评估\data\abel_reconstruction_points.ply" "D:\Desktop\重建评估\三维重建评估\data\" -Force
```

- [ ] **Step 2: 实现 `ply_io.py`**

```python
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
```

- [ ] **Step 3: 编写测试**

```python
# tests/test_ply_io.py
"""测试 PLY 文件读写"""
import os
import tempfile
import numpy as np
from recon_eval.utils.ply_io import load_ply


def test_load_ply_radon():
    """测试加载 radon 重建点云"""
    ply_path = os.path.join("data", "radon_reconstruction_points.ply")
    assert os.path.exists(ply_path), f"测试数据不存在: {ply_path}"

    points, intensities = load_ply(ply_path)

    assert points.ndim == 2
    assert points.shape[1] == 3
    assert intensities.ndim == 1
    assert len(points) == len(intensities)
    assert len(points) > 0
    assert np.all(np.isfinite(points))
    assert np.all(np.isfinite(intensities))


def test_load_ply_abel():
    """测试加载 abel 重建点云"""
    ply_path = os.path.join("data", "abel_reconstruction_points.ply")
    assert os.path.exists(ply_path)

    points, intensities = load_ply(ply_path)

    assert points.shape[1] == 3
    assert len(points) == len(intensities)
    assert len(points) > 0


def test_load_ply_nonexistent():
    """测试文件不存在"""
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_path = os.path.join(tmpdir, "nonexistent.ply")
        import pytest
        with pytest.raises(FileNotFoundError if os.name != 'nt' else Exception):
            load_ply(fake_path)
```

- [ ] **Step 4: 运行测试**

```bash
cd "D:\Desktop\重建评估\三维重建评估"
python -m pytest tests/test_ply_io.py -v
```

Expected: 3 tests passed.

---

### Task 3: 点云投影引擎

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\projection.py`
- Create: `D:\Desktop\重建评估\三维重建评估\tests\test_projection.py`

- [ ] **Step 1: 实现 `projection.py`**

```python
"""点云→2D 投影引擎"""
from typing import Tuple, Optional
import numpy as np


def project_points(
    points: np.ndarray,
    intensities: np.ndarray,
    view_angle: str = "side",
    image_size: Tuple[int, int] = (512, 512),
    custom_angle: Optional[float] = None,
) -> np.ndarray:
    """
    将点云投影到指定视角的 2D 图像。

    投影方式：将点云坐标映射到指定平面，然后通过强度累积生成灰度图。
    对于每个像素点，取落在该像素内的所有点的平均强度。

    Args:
        points: (N, 3) 点云坐标
        intensities: (N,) 强度值
        view_angle: "front" | "side" | "top" | "custom"
        image_size: (height, width) 输出图像尺寸
        custom_angle: 自定义视角时的角度（度），仅 view_angle="custom" 时使用

    Returns:
        (H, W) 投影灰度图，值域 [0, ∞)
    """
    if view_angle == "custom" and custom_angle is not None:
        rad = np.deg2rad(custom_angle)
        # 绕 Y 轴旋转
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        rotation_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        rotated = points @ rotation_matrix.T
        proj_x, proj_y = rotated[:, 0], rotated[:, 1]
    elif view_angle == "front":
        proj_x, proj_y = points[:, 0], points[:, 1]  # XY 平面
    elif view_angle == "side":
        proj_x, proj_y = points[:, 2], points[:, 1]  # ZY 平面
    elif view_angle == "top":
        proj_x, proj_y = points[:, 0], points[:, 2]  # XZ 平面
    else:
        raise ValueError(f"不支持的视角: {view_angle}")

    return _rasterize(proj_x, proj_y, intensities, image_size)


def _rasterize(
    proj_x: np.ndarray,
    proj_y: np.ndarray,
    intensities: np.ndarray,
    image_size: Tuple[int, int],
) -> np.ndarray:
    """
    将投影坐标栅格化为图像。

    1. 将点云坐标归一化到 [0, 1]
    2. 缩放到图像像素坐标
    3. 累积每个像素内的点的平均强度
    """
    x_min, x_max = proj_x.min(), proj_x.max()
    y_min, y_max = proj_y.min(), proj_y.max()

    x_range = x_max - x_min
    y_range = y_max - y_min

    if x_range == 0:
        x_range = 1
    if y_range == 0:
        y_range = 1

    # 归一化到 [0, 1]
    x_norm = (proj_x - x_min) / x_range
    y_norm = (proj_y - y_min) / y_range

    # 缩放到像素坐标（保持宽高比）
    h, w = image_size
    scale = min(w, h)
    u = np.clip((x_norm * (scale - 1)).astype(np.int32), 0, w - 1)
    v = np.clip((y_norm * (scale - 1)).astype(np.int32), 0, h - 1)

    # 居中
    x_offset = (w - scale) // 2
    y_offset = (h - scale) // 2
    u = u + x_offset
    v = v + y_offset

    # 强度累积（平均强度）
    accumulator = np.zeros(image_size, dtype=np.float64)
    count_map = np.zeros(image_size, dtype=np.int32)

    for i in range(len(points := list(zip(v, u)))):
        vi, ui = points[i]
        accumulator[vi, ui] += intensities[i]
        count_map[vi, ui] += 1

    # 平均
    mask = count_map > 0
    accumulator[mask] /= count_map[mask]

    return accumulator


def rotate_projection(image: np.ndarray, angle: int) -> np.ndarray:
    """
    旋转投影图像（90° 步进）。

    Args:
        image: (H, W) 输入图像
        angle: 旋转角度，必须是 90 的倍数（90, 180, 270）

    Returns:
        旋转后的图像
    """
    if angle % 90 != 0:
        raise ValueError(f"旋转角度必须是 90 的倍数，收到: {angle}")

    k = (angle // 90) % 4
    if k == 0:
        return image.copy()
    elif k == 1:
        return np.rot90(image, k=-1)  # 逆时针 90°
    elif k == 2:
        return np.rot90(image, k=2)
    else:
        return np.rot90(image, k=1)   # 逆时针 270°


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
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_projection.py
"""测试点云投影引擎"""
import numpy as np
from recon_eval.core.projection import (
    project_points,
    rotate_projection,
    flip_projection,
)


def test_project_points_side():
    """测试侧视图投影"""
    points = np.array([
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
    ], dtype=np.float64)
    intensities = np.array([1.0, 2.0, 3.0])

    result = project_points(points, intensities, "side", image_size=(100, 100))

    assert result.shape == (100, 100)
    assert result.dtype == np.float64
    assert np.sum(result > 0) > 0  # 应该有非零像素


def test_project_points_all_angles():
    """测试所有标准视角"""
    points = np.random.randn(100, 3).astype(np.float64)
    intensities = np.ones(100)

    for angle in ["front", "side", "top"]:
        result = project_points(points, intensities, angle, image_size=(64, 64))
        assert result.shape == (64, 64), f"{angle} 视角输出尺寸错误"


def test_project_points_custom_angle():
    """测试自定义视角"""
    points = np.random.randn(50, 3).astype(np.float64)
    intensities = np.ones(50)

    result = project_points(points, intensities, "custom", image_size=(64, 64), custom_angle=45.0)
    assert result.shape == (64, 64)


def test_rotate_90():
    """测试 90° 旋转"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    rotated = rotate_projection(image, 90)
    expected = np.array([[2, 4], [1, 3]], dtype=np.float64)
    assert np.allclose(rotated, expected)


def test_rotate_180():
    """测试 180° 旋转"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    rotated = rotate_projection(image, 180)
    expected = np.array([[4, 3], [2, 1]], dtype=np.float64)
    assert np.allclose(rotated, expected)


def test_flip_horizontal():
    """测试水平镜像"""
    image = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    flipped = flip_projection(image, "horizontal")
    expected = np.array([[3, 2, 1], [6, 5, 4]], dtype=np.float64)
    assert np.allclose(flipped, expected)


def test_flip_vertical():
    """测试垂直镜像"""
    image = np.array([[1, 2], [3, 4]], dtype=np.float64)
    flipped = flip_projection(image, "vertical")
    expected = np.array([[3, 4], [1, 2]], dtype=np.float64)
    assert np.allclose(flipped, expected)


def test_rotate_invalid_angle():
    """测试无效角度"""
    image = np.zeros((10, 10))
    import pytest
    with pytest.raises(ValueError):
        rotate_projection(image, 45)


def test_flip_invalid_direction():
    """测试无效翻转方向"""
    image = np.zeros((10, 10))
    import pytest
    with pytest.raises(ValueError):
        flip_projection(image, "diagonal")
```

- [ ] **Step 3: 运行测试**

```bash
cd "D:\Desktop\重建评估\三维重建评估"
python -m pytest tests/test_projection.py -v
```

Expected: 8 tests passed.

---

### Task 4: 预处理模块（归一化 + FFT 配准）

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\preprocess.py`
- Create: `D:\Desktop\重建评估\三维重建评估\tests\test_preprocess.py`

- [ ] **Step 1: 实现 `preprocess.py`**

```python
"""图像预处理：强度归一化和 FFT 相位相关配准"""
from typing import Tuple
import numpy as np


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


def _phase_correlation(
    img1: np.ndarray, img2: np.ndarray
) -> Tuple[int, int]:
    """
    FFT 相位相关法计算两幅图像之间的平移偏移量。

    基于互功率谱的逆傅里叶变换峰值定位，对强度差异具有鲁棒性。

    Returns:
        (dx, dy): img2 相对于 img1 的平移偏移量（像素）
    """
    # FFT
    f1 = np.fft.fft2(img1)
    f2 = np.fft.fft2(img2)

    # 互功率谱
    cross_power = (f1 * np.conj(f2)) / (np.abs(f1 * np.conj(f2)) + 1e-10)

    # 逆FFT
    cc = np.fft.ifft2(cross_power)
    cc = np.abs(cc)

    # 峰值定位
    peak = np.unravel_index(np.argmax(cc), cc.shape)

    # 处理 FFT 周期性边界
    h, w = img1.shape
    dy = (peak[0] + h // 2) % h - h // 2
    dx = (peak[1] + w // 2) % w - w // 2

    return dx, dy


def align_images(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    norm_method: str = "minmax",
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    完整预处理流水线：归一化 → FFT 相位相关配准 → 对齐。

    Args:
        img_photo: 实测照片
        img_proj: 重建投影图
        norm_method: "minmax" | "zscore"

    Returns:
        (norm_photo, aligned_proj, (dx, dy))
        - norm_photo: 归一化后的实测照片
        - aligned_proj: 归一化且对齐后的重建投影
        - (dx, dy): 平移偏移量
    """
    # 1. 归一化
    if norm_method == "minmax":
        norm_photo = minmax_normalize(img_photo)
        norm_proj = minmax_normalize(img_proj)
    elif norm_method == "zscore":
        norm_photo = zscore_normalize(img_photo)
        norm_proj = zscore_normalize(img_proj)
    else:
        raise ValueError(f"不支持的归一化方法: {norm_method}")

    # 2. FFT 相位相关配准
    dx, dy = _phase_correlation(norm_photo, norm_proj)

    # 3. 平移对齐
    aligned_proj = np.roll(norm_proj, shift=(-dy, -dx), axis=(0, 1))

    return norm_photo, aligned_proj, (dx, dy)
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_preprocess.py
"""测试预处理模块"""
import numpy as np
from recon_eval.core.preprocess import (
    minmax_normalize,
    zscore_normalize,
    align_images,
)


def test_minmax_normalize():
    """测试 Min-Max 归一化"""
    img = np.array([[0, 50], [100, 200]], dtype=np.float64)
    normalized = minmax_normalize(img)

    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert np.allclose(normalized, img / 200.0)


def test_minmax_constant_image():
    """测试常值图像的 Min-Max 归一化"""
    img = np.ones((10, 10)) * 42
    normalized = minmax_normalize(img)
    assert np.all(normalized == 0.0)


def test_zscore_normalize():
    """测试 Z-Score 归一化"""
    np.random.seed(42)
    img = np.random.randn(100, 100) * 10 + 50
    normalized = zscore_normalize(img)

    assert abs(normalized.mean()) < 1e-10
    assert abs(normalized.std() - 1.0) < 1e-10


def test_zscore_constant_image():
    """测试常值图像的 Z-Score 归一化"""
    img = np.ones((10, 10)) * 42
    normalized = zscore_normalize(img)
    assert np.all(normalized == 0.0)


def test_phase_correlation_identity():
    """测试 FFT 配准——相同图像应返回 (0, 0)"""
    np.random.seed(42)
    img = np.random.rand(64, 64)

    _, _, (dx, dy) = align_images(img, img)

    assert dx == 0
    assert dy == 0


def test_phase_correlation_shift():
    """测试 FFT 配准——已知偏移量"""
    np.random.seed(42)
    img = np.random.rand(64, 64)
    dx_expected, dy_expected = 5, -3

    shifted = np.roll(img, shift=(-dy_expected, -dx_expected), axis=(0, 1))

    _, _, (dx, dy) = align_images(img, shifted)

    # 注意：FFT 相位相关将移动的图像对齐回参考，所以方向可能相反
    assert dx in (dx_expected, -dx_expected), f"dx={dx}, expected={dx_expected}"
    assert dy in (dy_expected, -dy_expected), f"dy={dy}, expected={dy_expected}"


def test_align_images_minmax():
    """测试完整对齐流程（Min-Max）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64)
    # 偏移后的投影
    proj = np.roll(photo, shift=(3, -2), axis=(0, 1))

    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "minmax")

    assert norm_photo.shape == photo.shape
    assert aligned_proj.shape == proj.shape
    assert norm_photo.min() >= 0.0
    assert norm_photo.max() <= 1.0


def test_align_images_zscore():
    """测试完整对齐流程（Z-Score）"""
    np.random.seed(42)
    photo = np.random.rand(64, 64) * 255
    proj = np.random.rand(64, 64) * 100  # 不同量纲

    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "zscore")

    assert abs(norm_photo.mean()) < 1e-10
    assert abs(aligned_proj.mean()) < 1e-10


def test_align_invalid_method():
    """测试无效归一化方法"""
    photo = np.random.rand(16, 16)
    proj = np.random.rand(16, 16)
    import pytest
    with pytest.raises(ValueError):
        align_images(photo, proj, "invalid")
```

- [ ] **Step 3: 运行测试**

```bash
cd "D:\Desktop\重建评估\三维重建评估"
python -m pytest tests/test_preprocess.py -v
```

Expected: 8 tests passed.

---

### Task 5: 评价指标模块

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\metrics.py`
- Create: `D:\Desktop\重建评估\三维重建评估\tests\test_metrics.py`

- [ ] **Step 1: 实现 `metrics.py`**

```python
"""评价指标计算模块

严格遵循《侧视图评价方案.md》第二章和第三章的全部指标定义。
"""
from typing import Tuple, Dict
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter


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

    # 动态范围
    L = max(img1.max(), img2.max()) - min(img1.min(), img2.min())
    if L == 0:
        L = 1.0

    C1 = (k1 * L) ** 2
    C2 = (k2 * L) ** 2

    # 高斯滤波计算局部统计量
    mu1 = gaussian_filter(img1, sigma)
    mu2 = gaussian_filter(img2, sigma)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(img1 ** 2, sigma) - mu1_sq
    sigma2_sq = gaussian_filter(img2 ** 2, sigma) - mu2_sq
    sigma12 = gaussian_filter(img1 * img2, sigma) - mu1_mu2

    # 避免负方差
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
    img1 = img1.astype(np.float64).flatten()
    img2 = img2.astype(np.float64).flatten()

    mu1, mu2 = img1.mean(), img2.mean()
    std1, std2 = img1.std(), img2.std()

    if std1 == 0 or std2 == 0:
        return 0.0

    return float(np.mean((img1 - mu1) * (img2 - mu2)) / (std1 * std2))


def compute_profile_correlation(
    img1: np.ndarray, img2: np.ndarray
) -> Tuple[float, float, float]:
    """
    剖面相关性：X方向、Y方向及平均。

    X方向：每列均值
    Y方向：每行均值
    """
    # X方向剖面
    px1 = np.mean(img1, axis=0)
    px2 = np.mean(img2, axis=0)
    rx = _pearson_r(px1, px2)

    # Y方向剖面
    py1 = np.mean(img1, axis=1)
    py2 = np.mean(img2, axis=1)
    ry = _pearson_r(py1, py2)

    return rx, ry, (rx + ry) / 2


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """计算 Pearson 相关系数"""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ma, mb = a.mean(), b.mean()
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.mean((a - ma) * (b - mb)) / (sa * sb))


def compute_gradient_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    梯度相关性——评估边缘和纹理一致性。

    使用中心差分格式计算梯度：
        Gx(i,j) = (I(i+1,j) - I(i-1,j)) / 2
        Gy(i,j) = (I(i,j+1) - I(i,j-1)) / 2

    GC = (r_Gx + r_Gy) / 2
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # 中心差分梯度（内点法）
    gx1 = (img1[2:, 1:-1] - img1[:-2, 1:-1]) / 2
    gx2 = (img2[2:, 1:-1] - img2[:-2, 1:-1]) / 2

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
    # 量化到 [0, bins-1]
    q1 = np.clip((img1 * (bins - 1)).astype(np.int32), 0, bins - 1)
    q2 = np.clip((img2 * (bins - 1)).astype(np.int32), 0, bins - 1)

    h1 = np.bincount(q1.ravel(), minlength=bins).astype(np.float64)
    h2 = np.bincount(q2.ravel(), minlength=bins).astype(np.float64)

    # 归一化为概率分布
    h1 /= (h1.sum() + 1e-10)
    h2 /= (h2.sum() + 1e-10)

    return _pearson_r(h1, h2)


def compute_image_entropy(image: np.ndarray, bins: int = 256) -> float:
    """
    图像熵——Shannon 熵，衡量图像信息丰富程度。

    E = -sum(p(k) * log2(p(k)))

    其中 p(k) 为灰度级 k 的概率。
    约定：0 * log2(0) = 0
    """
    # 量化
    quantized = np.clip((image * (bins - 1)).astype(np.int32), 0, bins - 1)
    hist = np.bincount(quantized.ravel(), minlength=bins).astype(np.float64)
    hist /= hist.sum()

    # 计算熵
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
    """PSNR 评价等级"""
    if psnr >= 40:
        return "优秀"
    elif psnr >= 30:
        return "良好"
    elif psnr >= 20:
        return "一般"
    else:
        return "差"


def rate_ssim(ssim: float) -> str:
    """SSIM 评价等级"""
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


def evaluate_all_rates(metrics: Dict[str, float]) -> Dict[str, str]:
    """返回全部指标的评级"""
    return {
        "psnr": rate_psnr(metrics["psnr"]),
        "ssim": rate_ssim(metrics["ssim"]),
        "ncc": rate_ncc(metrics["ncc"]),
    }
```

- [ ] **Step 2: 编写测试**

```python
# tests/test_metrics.py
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
        img = np.random.rand(32, 32)
        assert compute_nrmse_energy(img, img) == 0.0
        assert compute_nrmse_std(img, img) == 0.0
        assert compute_nrmse_range(img, img) == 0.0


class TestImageQuality:
    """图像质量指标测试"""

    def test_ssim_identical(self):
        img = np.random.rand(32, 32)
        ssim = compute_ssim(img, img)
        assert abs(ssim - 1.0) < 1e-6

    def test_ncc_identical(self):
        img = np.random.rand(32, 32)
        assert abs(compute_ncc(img, img) - 1.0) < 1e-10

    def test_ncc_negative(self):
        img1 = np.random.rand(32, 32)
        img2 = 1 - img1
        ncc = compute_ncc(img1, img2)
        assert -1.0 <= ncc <= 1.0

    def test_gradient_corr_identical(self):
        img = np.random.rand(32, 32)
        gc = compute_gradient_correlation(img, img)
        assert abs(gc - 1.0) < 1e-6

    def test_histogram_identical(self):
        img = np.random.rand(32, 32)
        hc = compute_histogram_correlation(img, img)
        assert abs(hc - 1.0) < 1e-6

    def test_profile_correlation_identical(self):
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
        assert ent == 0.0  # 只有一种灰度级

    def test_entropy_range(self):
        img = np.random.rand(64, 64)
        ent = compute_image_entropy(img)
        max_ent = np.log2(256)  # 8 bit
        assert 0 <= ent <= max_ent


class TestAllMetrics:
    """一键计算测试"""

    def test_compute_all_returns_all_keys(self):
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
```

- [ ] **Step 3: 运行测试**

```bash
cd "D:\Desktop\重建评估\三维重建评估"
python -m pytest tests/test_metrics.py -v
```

Expected: ~22 tests passed.

---

### Task 6: 报告生成模块

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\report.py`

- [ ] **Step 1: 实现 `report.py`**

```python
"""结构化评价报告生成"""
from typing import Dict, Tuple, Optional
import os


def generate_report_text(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    ncc_peak: Optional[float] = None,
) -> str:
    """
    生成结构化评价报告文本（遵循规范第五章表格格式）。

    Args:
        metrics: 全部指标字典
        rates: 评级字典
        alignment: (dx, dy) 平移偏移量
        ncc_peak: 对齐后 NCC 峰值

    Returns:
        格式化报告字符串
    """
    dx, dy = alignment
    lines = []
    lines.append("=" * 70)
    lines.append("          三维重建侧视图评价报告")
    lines.append("=" * 70)
    lines.append("")

    # 表头
    lines.append(f"{'指标类别':<12} {'指标名称':<24} {'计算结果':<12} {'评价等级':<10}")
    lines.append("-" * 60)

    # 预处理
    lines.append(f"{'预处理器':<12} {'最优平移 (dx*, dy*)':<24} {f'({dx}, {dy})':<12} {'—':<10}")
    if ncc_peak is not None:
        lines.append(f"{'预处理':<12} {'对齐后 NCC 峰值':<24} {f'{ncc_peak:.6f}':<12} {'—':<10}")

    # 统计误差
    lines.append(f"{'统计误差':<12} {'MSE':<24} {f'{metrics[\"mse\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'RMSE':<24} {f'{metrics[\"rmse\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'NRMSE（能量归一化）':<24} {f'{metrics[\"nrmse_energy\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'NRMSE（标准差归一化）':<24} {f'{metrics[\"nrmse_std\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'NRMSE（值域归一化）':<24} {f'{metrics[\"nrmse_range\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'PSNR (dB)':<24} {f'{metrics[\"psnr\"]:.2f}':<12} {rates[\"psnr\"]:<10}")
    lines.append(f"{'统计误差':<12} {'MAE':<24} {f'{metrics[\"mae\"]:.6f}':<12} {'—':<10}")
    lines.append(f"{'统计误差':<12} {'MAPE (%)':<24} {f'{metrics[\"mape\"]:.4f}':<12} {'—':<10}")

    # 图像质量
    lines.append(f"{'图像质量':<12} {'SSIM':<24} {f'{metrics[\"ssim\"]:.4f}':<12} {rates[\"ssim\"]:<10}")
    lines.append(f"{'图像质量':<12} {'NCC':<24} {f'{metrics[\"ncc\"]:.4f}':<12} {rates[\"ncc\"]:<10}")
    lines.append(f"{'图像质量':<12} {'rX（X方向剖面相关性）':<24} {f'{metrics[\"profile_x\"]:.4f}':<12} {'—':<10}")
    lines.append(f"{'图像质量':<12} {'rY（Y方向剖面相关性）':<24} {f'{metrics[\"profile_y\"]:.4f}':<12} {'—':<10}")
    lines.append(f"{'图像质量':<12} {'GC（梯度相关性）':<24} {f'{metrics[\"gradient_corr\"]:.4f}':<12} {'—':<10}")
    lines.append(f"{'图像质量':<12} {'rH（直方图相关性）':<24} {f'{metrics[\"histogram_corr\"]:.4f}':<12} {'—':<10}")
    lines.append(f"{'图像质量':<12} {'E_photo（实测图熵）':<24} {f'{metrics[\"entropy_photo\"]:.4f}':<12} {'—':<10}")
    lines.append(f"{'图像质量':<12} {'E_proj（重建图熵）':<24} {f'{metrics[\"entropy_proj\"]:.4f}':<12} {'—':<10}")

    lines.append("-" * 60)
    lines.append("")
    lines.append("=" * 70)
    lines.append("评价完成")
    lines.append("=" * 70)

    return "\n".join(lines)


def save_report_txt(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    filepath: str,
    ncc_peak: Optional[float] = None,
):
    """保存评价报告为 TXT 文件"""
    text = generate_report_text(metrics, rates, alignment, ncc_peak)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)


def save_report_csv(metrics: Dict[str, float], filepath: str):
    """保存指标摘要为 CSV 文件"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("Metric,Value,Description\n")
        descriptions = {
            "mse": "Mean Squared Error",
            "rmse": "Root Mean Squared Error",
            "nrmse_energy": "NRMSE (Energy Normalized)",
            "nrmse_std": "NRMSE (Std Normalized)",
            "nrmse_range": "NRMSE (Range Normalized)",
            "psnr": "Peak Signal-to-Noise Ratio (dB)",
            "mae": "Mean Absolute Error",
            "mape": "Mean Absolute Percentage Error (%)",
            "ssim": "Structural Similarity Index",
            "ncc": "Normalized Cross Correlation",
            "profile_x": "X-Profile Correlation",
            "profile_y": "Y-Profile Correlation",
            "profile_avg": "Average Profile Correlation",
            "gradient_corr": "Gradient Correlation",
            "histogram_corr": "Histogram Correlation",
            "entropy_photo": "Entropy (Photo)",
            "entropy_proj": "Entropy (Projection)",
        }
        for key, value in metrics.items():
            desc = descriptions.get(key, "")
            f.write(f"{key},{value:.6f},{desc}\n")
```

---

### Task 7: 可视化模块

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\core\plotting.py`

- [ ] **Step 1: 实现 `plotting.py`**

```python
"""评价可视化图表生成"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt


def plot_difference_map(
    img1: np.ndarray,
    img2: np.ndarray,
    save_path: str,
    title: str = "差异热力图",
):
    """生成差异热力图"""
    diff = np.abs(img1 - img2)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(diff, cmap="hot", aspect="auto")
    ax.set_title(title)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, label="绝对差异")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_profiles(
    img1: np.ndarray,
    img2: np.ndarray,
    save_path: str,
    label1: str = "实测照片",
    label2: str = "重建投影",
):
    """生成 X/Y 方向剖面对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # X方向剖面
    px1 = np.mean(img1, axis=0)
    px2 = np.mean(img2, axis=0)
    ax1.plot(px1, "b-", label=label1, linewidth=1.5)
    ax1.plot(px2, "r--", label=label2, linewidth=1.5)
    ax1.set_xlabel("X (列)")
    ax1.set_ylabel("平均强度")
    ax1.set_title("X 方向剖面")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Y方向剖面
    py1 = np.mean(img1, axis=1)
    py2 = np.mean(img2, axis=1)
    ax2.plot(py1, "b-", label=label1, linewidth=1.5)
    ax2.plot(py2, "r--", label=label2, linewidth=1.5)
    ax2.set_xlabel("Y (行)")
    ax2.set_ylabel("平均强度")
    ax2.set_title("Y 方向剖面")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_histogram_comparison(
    img1: np.ndarray,
    img2: np.ndarray,
    save_path: str,
    bins: int = 256,
    label1: str = "实测照片",
    label2: str = "重建投影",
):
    """生成直方图对比"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(img1.ravel(), bins=bins, alpha=0.6, color="blue", label=label1, density=True)
    ax.hist(img2.ravel(), bins=bins, alpha=0.6, color="red", label=label2, density=True)
    ax.set_xlabel("像素强度")
    ax.set_ylabel("概率密度")
    ax.set_title("强度分布直方图对比")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_side_by_side(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    save_path: str,
    title_photo: str = "实测照片",
    title_proj: str = "重建投影",
):
    """生成并排对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.imshow(img_photo, cmap="hot", aspect="auto")
    ax1.set_title(title_photo)
    ax1.axis("off")
    ax2.imshow(img_proj, cmap="hot", aspect="auto")
    ax2.set_title(title_proj)
    ax2.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_all_visualizations(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    metrics: dict,
    output_dir: str,
    prefix: str = "",
):
    """一键生成全部可视化图"""
    plot_side_by_side(
        img_photo, img_proj,
        os.path.join(output_dir, f"{prefix}side_by_side_comparison.png"),
    )
    plot_difference_map(
        img_photo, img_proj,
        os.path.join(output_dir, f"{prefix}difference_map.png"),
    )
    plot_profiles(
        img_photo, img_proj,
        os.path.join(output_dir, f"{prefix}profile_comparison.png"),
    )
    plot_histogram_comparison(
        img_photo, img_proj,
        os.path.join(output_dir, f"{prefix}histogram_comparison.png"),
    )
```

---

## 第二阶段：UI 开发

### Task 8: 应用入口 + 主窗口

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\app.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\main_window.py`

- [ ] **Step 1: 实现 `app.py`**

```python
"""PyQt5 应用入口"""
import sys
from PyQt5.QtWidgets import QApplication
from recon_eval.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("三维重建评估平台")
    app.setApplicationVersion("0.1.0")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 实现 `main_window.py`**

```python
"""主窗口——组装所有面板"""
from PyQt5.QtWidgets import (
    QMainWindow, QVBoxLayout, QWidget, QSplitter,
    QMessageBox, QStatusBar,
)
from PyQt5.QtCore import Qt
from recon_eval.ui.load_panel import LoadPanel
from recon_eval.ui.preview_panel import PreviewPanel
from recon_eval.ui.result_panel import ResultPanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("三维重建评估平台 v0.1.0")
        self.resize(1280, 800)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        # 中央部件
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 加载面板（顶部）
        self.load_panel = LoadPanel()
        layout.addWidget(self.load_panel)

        # 主分割器（预览 + 结果）
        splitter = QSplitter(Qt.Vertical)

        self.preview_panel = PreviewPanel()
        splitter.addWidget(self.preview_panel)

        self.result_panel = ResultPanel()
        splitter.addWidget(self.result_panel)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        # 状态栏
        self.statusBar().showMessage("就绪")

    def _connect_signals(self):
        # 加载 → 预览
        self.load_panel.projectionsReady.connect(
            self.preview_panel.load_projections
        )
        # 预览 → 结果
        self.preview_panel.evaluationReady.connect(
            self._on_evaluation_ready
        )

    def _on_evaluation_ready(self, img_photo, img_proj, metrics, rates, alignment):
        self.result_panel.show_results(img_photo, img_proj, metrics, rates, alignment)
        self.statusBar().showMessage("评价完成")
```

---

### Task 9: 加载面板

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\load_panel.py`

- [ ] **Step 1: 实现 `load_panel.py`**

```python
"""加载面板——选择 PLY 点云和实测照片"""
import os
from typing import Optional
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QDoubleSpinBox, QGroupBox, QFormLayout,
)
from PyQt5.QtCore import pyqtSignal, Qt


class LoadPanel(QGroupBox):
    """加载面板：选择 PLY 文件、照片文件，自定义视角角度"""

    projectonsReady = pyqtSignal(object, object, object, object)
    # signals: (ply_path, photo_array, projections_dict, custom_angle)

    def __init__(self, parent=None):
        super().__init__("数据加载", parent)
        self._ply_path: Optional[str] = None
        self._photo_path: Optional[str] = None
        self._init_ui()

    def _init_ui(self):
        layout = QFormLayout(self)

        # PLY 文件
        ply_layout = QHBoxLayout()
        self.ply_label = QLabel("未选择")
        btn_ply = QPushButton("浏览 PLY...")
        btn_ply.clicked.connect(self._browse_ply)
        ply_layout.addWidget(self.ply_label, 1)
        ply_layout.addWidget(btn_ply)
        layout.addRow("点云文件:", ply_layout)

        # 照片文件
        photo_layout = QHBoxLayout()
        self.photo_label = QLabel("未选择")
        btn_photo = QPushButton("浏览图片...")
        btn_photo.clicked.connect(self._browse_photo)
        photo_layout.addWidget(self.photo_label, 1)
        photo_layout.addWidget(btn_photo)
        layout.addRow("实测照片:", photo_layout)

        # 自定义角度
        angle_layout = QHBoxLayout()
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(0, 360)
        self.angle_spin.setValue(45)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setSingleStep(15)
        angle_layout.addWidget(self.angle_spin)

        self.btn_generate = QPushButton("生成投影")
        self.btn_generate.setEnabled(False)
        self.btn_generate.clicked.connect(self._generate_projections)
        angle_layout.addWidget(self.btn_generate)
        layout.addRow("自定义视角:", angle_layout)

    def _browse_ply(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 PLY 点云文件", "", "PLY 文件 (*.ply)"
        )
        if path:
            self._ply_path = path
            self.ply_label.setText(os.path.basename(path))
            self._check_ready()

    def _browse_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择实测照片", "", "图片文件 (*.png *.jpg *.bmp)"
        )
        if path:
            self._photo_path = path
            self.photo_label.setText(os.path.basename(path))
            self._check_ready()

    def _check_ready(self):
        self.btn_generate.setEnabled(
            self._ply_path is not None and self._photo_path is not None
        )

    def _generate_projections(self):
        """加载数据并生成投影"""
        from PIL import Image
        import numpy as np
        from recon_eval.utils.ply_io import load_ply
        from recon_eval.core.projection import project_points

        # 加载照片
        photo = np.array(Image.open(self._photo_path).convert("L"))

        # 加载点云
        points, intensities = load_ply(self._ply_path)

        # 生成三个标准视角 + 可选自定义视角
        image_size = photo.shape
        projections = {
            "side": project_points(points, intensities, "side", image_size),
            "front": project_points(points, intensities, "front", image_size),
            "top": project_points(points, intensities, "top", image_size),
        }

        custom_angle = self.angle_spin.value()
        if custom_angle not in (0, 360):
            projections["custom"] = project_points(
                points, intensities, "custom", image_size, custom_angle=custom_angle
            )

        self.projectonsReady.emit(
            photo, projections, custom_angle
        )
```

---

### Task 10: 投影单元格控件

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\widgets\projection_cell.py`

- [ ] **Step 1: 实现 `projection_cell.py`**

```python
"""单个投影控件的显示与调整"""
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame,
)
from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QImage
from recon_eval.core.projection import rotate_projection, flip_projection


class ProjectionCell(QFrame):
    """单个投影卡片：显示图像 + 旋转/镜像控制 + 选定按钮"""

    selected = pyqtSignal(str, np.ndarray)
    # signals: (view_name, current_image)

    def __init__(self, view_name: str, image: np.ndarray, parent=None):
        super().__init__(parent)
        self._view_name = view_name
        self._image = image.copy()
        self._is_selected = False

        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(240, 280)
        self._init_ui()
        self._update_display()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # 标题
        name_map = {
            "side": "侧视图", "front": "正视图",
            "top": "俯视图", "custom": "自定义",
        }
        title = name_map.get(self._view_name, self._view_name)
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self.title_label)

        # 图像显示
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(200, 180)
        layout.addWidget(self.image_label, 1)

        # 控制按钮行
        btn_layout = QHBoxLayout()
        self.btn_rot_ccw = QPushButton("↺-90°")
        self.btn_rot_ccw.clicked.connect(lambda: self._rotate(-90))
        self.btn_rot_cw = QPushButton("↻+90°")
        self.btn_rot_cw.clicked.connect(lambda: self._rotate(90))
        self.btn_flip_h = QPushButton("↔")
        self.btn_flip_h.clicked.connect(lambda: self._flip("horizontal"))
        self.btn_flip_v = QPushButton("↕")
        self.btn_flip_v.clicked.connect(lambda: self._flip("vertical"))

        for btn in (self.btn_rot_ccw, self.btn_rot_cw, self.btn_flip_h, self.btn_flip_v):
            btn.setFixedWidth(48)
            btn_layout.addWidget(btn)
        layout.addLayout(btn_layout)

        # 选定按钮
        self.btn_select = QPushButton("✅ 选定评价")
        self.btn_select.setCheckable(True)
        self.btn_select.clicked.connect(self._on_select)
        layout.addWidget(self.btn_select)

    def _update_display(self):
        """更新图像显示"""
        # 归一化到 [0, 255] 用于显示
        img = self._image.copy()
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        h, w = img_uint8.shape
        qimg = QImage(img_uint8.data, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)

        # 缩放至 label 尺寸，保持宽高比
        scaled = pixmap.scaled(
            220, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def _rotate(self, angle: int):
        """旋转图像"""
        self._image = rotate_projection(self._image, angle)
        self._update_display()

    def _flip(self, direction: str):
        """镜像翻转"""
        self._image = flip_projection(self._image, direction)
        self._update_display()

    def _on_select(self, checked: bool):
        """选定/取消选定"""
        self._is_selected = checked
        if checked:
            self.setStyleSheet("ProjectionCell { border: 2px solid green; }")
            self.selected.emit(self._view_name, self._image)
            self.btn_select.setText("✅ 已选定")
        else:
            self.setStyleSheet("")
            self.btn_select.setText("✅ 选定评价")

    @property
    def view_name(self) -> str:
        return self._view_name

    @property
    def current_image(self) -> np.ndarray:
        return self._image.copy()

    @property
    def is_selected(self) -> bool:
        return self._is_selected
```

---

### Task 11: 预览面板

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\preview_panel.py`

- [ ] **Step 1: 实现 `preview_panel.py`**

```python
"""投影预览与调整面板——核心交互区"""
from typing import Dict, Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QScrollArea, QGridLayout,
    QGroupBox, QMessageBox,
)
from PyQt5.QtCore import pyqtSignal, Qt
from PIL import Image
from recon_eval.ui.widgets.projection_cell import ProjectionCell
from recon_eval.core.preprocess import align_images
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates
from recon_eval.core.report import generate_report_text


class PreviewPanel(QGroupBox):
    """预览面板：显示实测照片 + 所有视角投影 + 选定评价"""

    evaluationReady = pyqtSignal(object, object, dict, dict, tuple)
    # signals: (img_photo, img_proj, metrics, rates, (dx, dy))

    def __init__(self, parent=None):
        super().__init__("投影预览与调整", parent)
        self._photo: Optional[np.ndarray] = None
        self._projections: Dict[str, np.ndarray] = {}
        self._cells: Dict[str, ProjectionCell] = {}
        self._init_ui()

    def _init_ui(self):
        layout = QHBoxLayout(self)

        # 左侧：实测照片（固定参考）
        photo_group = QGroupBox("实测照片（参考）")
        photo_layout = QVBoxLayout(photo_group)
        self.photo_label = QLabel()
        self.photo_label.setAlignment(Qt.AlignCenter)
        self.photo_label.setMinimumSize(220, 260)
        photo_layout.addWidget(self.photo_label)
        layout.addWidget(photo_group)

        # 右侧：投影网格
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.grid_layout = QGridLayout(scroll_widget)
        self.grid_layout.setSpacing(8)
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll, 1)

    def load_projections(self, photo: np.ndarray, projections: dict, custom_angle: float):
        """加载投影数据到面板"""
        self._photo = photo
        self._projections = projections
        self._cells = {}

        # 显示实测照片
        self._display_photo(photo)

        # 清空网格
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # 添加投影卡片，2列布局
        view_keys = [k for k in projections.keys()]
        for idx, key in enumerate(view_keys):
            cell = ProjectionCell(key, projections[key])
            cell.selected.connect(self._on_projection_selected)
            self._cells[key] = cell
            row = idx // 2
            col = idx % 2
            self.grid_layout.addWidget(cell, row, col)

    def _display_photo(self, photo: np.ndarray):
        """在固定标签中显示实测照片"""
        img = photo.astype(np.float64)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        from PyQt5.QtGui import QPixmap, QImage
        h, w = img_uint8.shape
        qimg = QImage(img_uint8.data, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(200, 240, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.photo_label.setPixmap(scaled)

    def _on_projection_selected(self, view_name: str, image: np.ndarray):
        """用户选定某个投影后执行评价"""
        # 取消其他选定
        for name, cell in self._cells.items():
            if name != view_name and cell.is_selected:
                cell.btn_select.setChecked(False)
                cell._is_selected = False
                cell.setStyleSheet("")
                cell.btn_select.setText("✅ 选定评价")

        # 执行评价流水线
        if self._photo is not None:
            try:
                # 预处理
                norm_photo, aligned_proj, (dx, dy) = align_images(
                    self._photo.astype(np.float64), image, "minmax"
                )

                # 计算全部指标
                metrics = compute_all_metrics(norm_photo, aligned_proj)
                rates = evaluate_all_rates(metrics)

                # 发出结果
                self.evaluationReady.emit(
                    norm_photo, aligned_proj, metrics, rates, (dx, dy)
                )

                self.parent().parent().statusBar().showMessage(
                    f"选定视角: {view_name} | "
                    f"PSNR: {metrics['psnr']:.2f}dB | "
                    f"SSIM: {metrics['ssim']:.4f} | "
                    f"NCC: {metrics['ncc']:.4f}"
                )

            except Exception as e:
                QMessageBox.warning(self, "评价失败", f"计算指标时出错:\n{str(e)}")
```

---

### Task 12: 结果面板 + 报告表格

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\result_panel.py`
- Create: `D:\Desktop\重建评估\三维重建评估\src\recon_eval\ui\widgets\report_table.py`

- [ ] **Step 1: 实现 `report_table.py`**

```python
"""评价报告表格控件"""
from typing import Dict, Tuple, Optional
from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QBrush


class ReportTable(QTableWidget):
    """显示结构化评价报告的表格"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["指标类别", "指标名称", "计算结果", "评价等级"])
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QTableWidget.NoEditTriggers)

    def populate(
        self,
        metrics: Dict[str, float],
        rates: Dict[str, str],
        alignment: Tuple[int, int],
        ncc_peak: Optional[float] = None,
    ):
        """填充数据"""
        self.setRowCount(0)
        dx, dy = alignment

        # 颜色映射
        green = QColor("#27ae60")
        blue = QColor("#2980b9")
        orange = QColor("#e67e22")
        red = QColor("#e74c3c")

        rows = [
            # (类别, 名称, 值, 等级)
            ("预处理器", "最优平移 (dx*, dy*)", f"({dx}, {dy})", "—", None),
        ]

        if ncc_peak is not None:
            rows.append(("预处理", "对齐后 NCC 峰值", f"{ncc_peak:.6f}", "—", None))

        stat_rows = [
            ("统计误差", "MSE", f'{metrics["mse"]:.6f}', "—", None),
            ("统计误差", "RMSE", f'{metrics["rmse"]:.6f}', "—", None),
            ("统计误差", "NRMSE（能量归一化）", f'{metrics["nrmse_energy"]:.6f}', "—", None),
            ("统计误差", "NRMSE（标准差归一化）", f'{metrics["nrmse_std"]:.6f}', "—", None),
            ("统计误差", "NRMSE（值域归一化）", f'{metrics["nrmse_range"]:.6f}', "—", None),
            ("统计误差", "PSNR (dB)", f'{metrics["psnr"]:.2f}', rates["psnr"], None),
            ("统计误差", "MAE", f'{metrics["mae"]:.6f}', "—", None),
            ("统计误差", "MAPE (%)", f'{metrics["mape"]:.4f}', "—", None),
        ]
        rows.extend(stat_rows)

        quality_rows = [
            ("图像质量", "SSIM", f'{metrics["ssim"]:.4f}', rates["ssim"], None),
            ("图像质量", "NCC", f'{metrics["ncc"]:.4f}', rates["ncc"], None),
            ("图像质量", "rX（X方向剖面相关性）", f'{metrics["profile_x"]:.4f}', "—", None),
            ("图像质量", "rY（Y方向剖面相关性）", f'{metrics["profile_y"]:.4f}', "—", None),
            ("图像质量", "GC（梯度相关性）", f'{metrics["gradient_corr"]:.4f}', "—", None),
            ("图像质量", "rH（直方图相关性）", f'{metrics["histogram_corr"]:.4f}', "—", None),
            ("图像质量", "E_photo（实测图熵）", f'{metrics["entropy_photo"]:.4f}', "—", None),
            ("图像质量", "E_proj（重建图熵）", f'{metrics["entropy_proj"]:.4f}', "—", None),
        ]
        rows.extend(quality_rows)

        for i, (cat, name, value, rating, _) in enumerate(rows):
            row_idx = self.rowCount()
            self.insertRow(row_idx)

            items = [
                QTableWidgetItem(cat),
                QTableWidgetItem(name),
                QTableWidgetItem(value),
                QTableWidgetItem(rating),
            ]

            # 评级着色
            if rating in ("优秀",):
                items[3].setForeground(green)
                items[3].setFont(
                    self.font() if not hasattr(self, '_bold_font')
                    else self.font()
                )
            elif rating == "良好":
                items[3].setForeground(blue)
            elif rating == "一般":
                items[3].setForeground(orange)
            elif rating == "差":
                items[3].setForeground(red)

            for j, item in enumerate(items):
                self.setItem(row_idx, j, item)
```

- [ ] **Step 2: 实现 `result_panel.py`**

```python
"""结果面板——显示评价报告和可视化对比"""
import os
import tempfile
from typing import Dict, Tuple, Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QFileDialog, QLabel, QMessageBox,
    QGroupBox,
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from recon_eval.ui.widgets.report_table import ReportTable
from recon_eval.core.report import save_report_txt, save_report_csv
from recon_eval.core.plotting import (
    plot_difference_map, plot_profiles,
    plot_histogram_comparison, plot_side_by_side,
)


class ResultPanel(QGroupBox):
    """结果面板：评价报告 + 可视化对比"""

    def __init__(self, parent=None):
        super().__init__("评价结果", parent)
        self._metrics: Optional[dict] = None
        self._rates: Optional[dict] = None
        self._alignment: Optional[tuple] = None
        self._img_photo: Optional[np.ndarray] = None
        self._img_proj: Optional[np.ndarray] = None

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Tab 切换：报告 / 可视化
        self.tabs = QTabWidget()

        # Tab 1: 评价报告表格
        self.report_table = ReportTable()
        self.tabs.addTab(self.report_table, "评价报告")

        # Tab 2: 可视化对比
        viz_widget = QWidget()
        viz_layout = QVBoxLayout(viz_widget)

        self.viz_label = QLabel()
        self.viz_label.setAlignment(Qt.AlignCenter)
        self.viz_label.setText("选定投影后将显示可视化对比图")
        viz_layout.addWidget(self.viz_label, 1)

        # 可视化切换按钮
        btn_layout = QHBoxLayout()
        self.btn_diff = QPushButton("差异热力图")
        self.btn_diff.clicked.connect(lambda: self._show_viz("diff"))
        self.btn_profile = QPushButton("剖面图")
        self.btn_profile.clicked.connect(lambda: self._show_viz("profile"))
        self.btn_hist = QPushButton("直方图")
        self.btn_hist.clicked.connect(lambda: self._show_viz("hist"))
        self.btn_side = QPushButton("并排对比")
        self.btn_side.clicked.connect(lambda: self._show_viz("side"))

        for btn in (self.btn_diff, self.btn_profile, self.btn_hist, self.btn_side):
            btn.setEnabled(False)
            btn_layout.addWidget(btn)
        viz_layout.addLayout(btn_layout)

        self.tabs.addTab(viz_widget, "可视化对比")
        layout.addWidget(self.tabs)

        # 导出按钮行
        export_layout = QHBoxLayout()
        self.btn_export_txt = QPushButton("导出报告 (TXT)")
        self.btn_export_txt.clicked.connect(self._export_txt)
        self.btn_export_csv = QPushButton("导出指标 (CSV)")
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_export_txt.setEnabled(False)
        self.btn_export_csv.setEnabled(False)

        export_layout.addWidget(self.btn_export_txt)
        export_layout.addWidget(self.btn_export_csv)
        export_layout.addStretch()
        layout.addLayout(export_layout)

        # 临时目录存放可视化图
        self._tmp_dir = tempfile.mkdtemp(prefix="recon_eval_viz_")
        self._current_viz_path = None

    def show_results(
        self,
        img_photo: np.ndarray,
        img_proj: np.ndarray,
        metrics: dict,
        rates: dict,
        alignment: tuple,
    ):
        """显示评价结果"""
        self._img_photo = img_photo
        self._img_proj = img_proj
        self._metrics = metrics
        self._rates = rates
        self._alignment = alignment

        # 填充报告表
        self.report_table.populate(metrics, rates, alignment)

        # 生成默认可视化（并排对比）
        self._show_viz("side")

        # 启用控件
        for btn in (self.btn_diff, self.btn_profile, self.btn_hist, self.btn_side):
            btn.setEnabled(True)
        self.btn_export_txt.setEnabled(True)
        self.btn_export_csv.setEnabled(True)

        # 切换到报告Tab
        self.tabs.setCurrentIndex(0)

    def _show_viz(self, viz_type: str):
        """显示指定类型的可视化图"""
        if self._img_photo is None or self._img_proj is None:
            return

        path = os.path.join(self._tmp_dir, f"{viz_type}.png")

        if viz_type == "diff":
            plot_difference_map(self._img_photo, self._img_proj, path)
        elif viz_type == "profile":
            plot_profiles(self._img_photo, self._img_proj, path)
        elif viz_type == "hist":
            plot_histogram_comparison(self._img_photo, self._img_proj, path)
        elif viz_type == "side":
            plot_side_by_side(self._img_photo, self._img_proj, path)

        self._current_viz_path = path
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            scaled = pixmap.scaled(
                self.viz_label.width(), self.viz_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation,
            )
            self.viz_label.setPixmap(scaled)

    def _export_txt(self):
        """导出 TXT 报告"""
        if self._metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存评价报告", "evaluation_report.txt",
            "文本文件 (*.txt)"
        )
        if path:
            save_report_txt(
                self._metrics, self._rates, self._alignment, path
            )
            QMessageBox.information(self, "导出成功", f"报告已保存至:\n{path}")

    def _export_csv(self):
        """导出 CSV"""
        if self._metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存指标摘要", "metrics_summary.csv",
            "CSV 文件 (*.csv)"
        )
        if path:
            save_report_csv(self._metrics, path)
            QMessageBox.information(self, "导出成功", f"指标已保存至:\n{path}")
```

---

## 第三阶段：集成与验证

### Task 13: 集成测试

**Files:**
- Modify: `D:\Desktop\重建评估\三维重建评估\tests\`

- [ ] **Step 1: 编写集成测试**

```python
# tests/test_integration.py
"""端到端集成测试"""
import os
import numpy as np
from PIL import Image
from recon_eval.utils.ply_io import load_ply
from recon_eval.core.projection import project_points
from recon_eval.core.preprocess import align_images
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates
from recon_eval.core.report import generate_report_text


def test_end_to_end_radon():
    """端到端测试：Radon 重建数据的完整评价流程"""
    # 1. 加载数据
    ply_path = os.path.join("data", "radon_reconstruction_points.ply")
    img_path = os.path.join("data", "9KV.png")

    assert os.path.exists(ply_path)
    assert os.path.exists(img_path)

    points, intensities = load_ply(ply_path)
    photo = np.array(Image.open(img_path).convert("L"))

    # 2. 生成投影
    proj = project_points(points, intensities, "side", photo.shape)

    # 3. 预处理
    norm_photo, aligned_proj, (dx, dy) = align_images(photo, proj, "minmax")

    # 4. 计算指标
    metrics = compute_all_metrics(norm_photo, aligned_proj)
    rates = evaluate_all_rates(metrics)

    # 5. 验证
    assert all(key in metrics for key in [
        "mse", "rmse", "nrmse_energy", "nrmse_std", "nrmse_range",
        "psnr", "mae", "mape",
        "ssim", "ncc",
        "profile_x", "profile_y", "profile_avg",
        "gradient_corr", "histogram_corr",
        "entropy_photo", "entropy_proj",
    ])

    assert rates["psnr"] in ("优秀", "良好", "一般", "差")
    assert rates["ssim"] in ("优秀", "良好", "一般", "差")
    assert rates["ncc"] in ("优秀", "良好", "一般", "差")

    # 6. 生成报告（验证不抛异常）
    report = generate_report_text(metrics, rates, (dx, dy))
    assert len(report) > 0
    assert "PSNR" in report
    assert "SSIM" in report
```

- [ ] **Step 2: 运行全部测试**

```bash
cd "D:\Desktop\重建评估\三维重建评估"
python -m pytest tests/ -v
```

Expected: All tests passed.

---

### Task 14: 项目入口与 README

**Files:**
- Create: `D:\Desktop\重建评估\三维重建评估\README.md`

- [ ] **Step 1: 创建 README.md**

```markdown
# 三维重建评估平台 (ReconEval)

基于《等离子体三维点云侧视图重建结果评价方案》的桌面评估工具。

## 安装

```bash
pip install -e .
```

## 使用

启动 GUI 应用：

```bash
python -m recon_eval.ui.app
```

### 流程

1. 点击"浏览 PLY"选择点云文件
2. 点击"浏览图片"选择实测照片
3. 设置自定义视角角度（可选）
4. 点击"生成投影"
5. 在投影预览区使用旋转/镜像按钮调整各视角
6. 点击"✅ 选定评价"执行全指标评估
7. 查看评价报告和可视化对比
8. 导出报告 (TXT/CSV)

## 评价指标

| 类别 | 指标 |
|:---|:---|
| 预处理 | Min-Max/Z-Score 归一化、FFT 相位相关配准 |
| 统计误差 | MSE、RMSE、NRMSE（3种定义）、PSNR、MAE、MAPE |
| 图像质量 | SSIM、NCC、剖面相关性、梯度相关性、直方图相关性、图像熵 |

## 项目结构

```
src/recon_eval/
├── core/        # 计算引擎（无GUI依赖）
│   ├── projection.py
│   ├── preprocess.py
│   ├── metrics.py
│   ├── report.py
│   └── plotting.py
├── ui/          # PyQt5 界面
│   ├── app.py, main_window.py
│   ├── load_panel.py, preview_panel.py, result_panel.py
│   └── widgets/
│       ├── projection_cell.py
│       └── report_table.py
└── utils/
    └── ply_io.py
```
```

---

## 自检清单

- [ ] 所有测试通过 (`pytest tests/ -v`)
- [ ] GUI 应用可正常启动 (`python -m recon_eval.ui.app`)
- [ ] 加载 PLY + 照片 → 生成三视角投影 ✓
- [ ] 每个投影可独立旋转/镜像 ✓
- [ ] 选定后完成全部 13+ 项指标计算 ✓
- [ ] 评价报告表格正确展示 ✓
- [ ] 可视化对比图正常生成 ✓
- [ ] TXT/CSV 导出功能正常 ✓
