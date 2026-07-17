# 三维重建评估平台设计文档

## 1. 概述

### 1.1 项目目标
构建一个基于 PyQt5 的桌面应用，用于评估等离子体三维点云重建质量。用户加载 PLY 点云和实测照片后，系统自动生成多视角投影，用户可交互式调整投影方向后，运行严格的定量评价指标，输出结构化评价报告。

### 1.2 依据文档
- `侧视图评价方案.md` — 评价指标定义和评价流程的完整规范
- 现有 `D:\Desktop\重建评估\evaluation_script.py` — 参考实现（部分指标可复用，但架构重新设计）

### 1.3 核心工作流

```
加载数据 → 生成多视角投影 → 交互调整 → 选定视角 → 预处理 → 全指标计算 → 综合评级 → 导出报告
```

---

## 2. 系统架构

采用分层模块化架构（方案A），核心计算引擎与 UI 层完全解耦。

```
┌─────────────────────────────────────────────────────────────────┐
│                        UI 层 (PyQt5)                           │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────┐  ┌────────┐ │
│  │ 加载面板     │  │ 投影预览面板  │  │ 结果面板  │  │ 工具栏 │ │
│  │ LoadPanel   │  │ PreviewPanel │  │ ResPanel  │  │ Toolbar│ │
│  └──────┬──────┘  └──────┬───────┘  └─────┬────┘  └────────┘ │
└─────────┼─────────────────┼────────────────┼──────────────────┘
          │                 │                │
          ▼                 ▼                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     计算引擎层 (Core)                           │
│  ┌────────────┐  ┌──────────────┐  ┌───────────────────┐      │
│  │ Projection │  │ Preprocess   │  │ Metrics           │      │
│  │ (点云→2D)  │  │ (归一化+配准) │  │ (全部评价指标)     │      │
│  └────────────┘  └──────────────┘  └───────────────────┘      │
│  ┌────────────────┐  ┌────────────────────────────────┐       │
│  │ Report         │  │ Plotting                       │       │
│  │ (结构化报告)    │  │ (差异图/剖面图/直方图)          │       │
│  └────────────────┘  └────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 层间接口

| 层 | 职责 | 对外暴露 |
|:---|:---|:---|
| UI 层 | 用户交互、数据显示 | 调用 Core 层函数，不依赖 Core 内部实现 |
| Core 层 | 纯计算逻辑 | 函数式 API：`project_points()`, `compute_metrics()`, `generate_report()` |

Core 层不得引用任何 UI 代码，不依赖于 PyQt。UI 层也不得直接操作 numpy 数组（通过 Core 函数处理）。

---

## 3. 目录结构

```
三维重建评估/
├── src/
│   └── recon_eval/
│       ├── __init__.py              # 版本信息
│       │
│       ├── core/                    # 核心计算引擎（纯Python，无GUI依赖）
│       │   ├── __init__.py
│       │   ├── projection.py        # 点云投影：PLY→2D图像
│       │   ├── preprocess.py        # 预处理：归一化、FFT配准
│       │   ├── metrics.py           # 评价指标：13+项
│       │   ├── report.py            # 报告生成：TXT/CSV/表格
│       │   └── plotting.py          # 可视化：差异图、剖面图、直方图
│       │
│       ├── ui/                      # PyQt界面层
│       │   ├── __init__.py
│       │   ├── app.py               # QApplication 入口
│       │   ├── main_window.py       # 主窗口：组装各面板
│       │   ├── load_panel.py        # 加载面板：选择PLY+照片
│       │   ├── preview_panel.py     # 投影预览面板：显示+调整+选定
│       │   ├── result_panel.py      # 结果面板：报告表+可视化
│       │   └── widgets/
│       │       ├── projection_cell.py   # 单个投影控件（图像+调整按钮）
│       │       └── report_table.py      # 评价报告表格控件
│       │
│       └── utils/                   # 通用工具
│           ├── __init__.py
│           └── ply_io.py            # PLY 文件读写
│
├── tests/                           # 单元测试
│   ├── test_projection.py
│   ├── test_preprocess.py
│   └── test_metrics.py
│
├── data/                            # 示例数据（复制自外层 data/）
│   ├── 9KV.png
│   ├── radon_reconstruction_points.ply
│   └── abel_reconstruction_points.ply
│
├── docs/
│   └── 2026-07-16-recon-eval-platform-design.md
│
├── pyproject.toml
└── README.md
```

---

## 4. Core 层详细设计

### 4.1 `projection.py` — 点云投影引擎

**功能：** 将 PLY 点云沿指定方向投影到 2D 图像平面。

**API：**
```python
def load_ply(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载 PLY 文件。
    返回: (points: N×3, intensities: N)
    """

def project_points(
    points: np.ndarray,
    intensities: np.ndarray,
    view_angle: str = "side",
    image_size: Tuple[int, int] = (512, 512),
    custom_angle: Optional[float] = None
) -> np.ndarray:
    """
    将点云投影到指定视角的2D图像。
    view_angle: "front" | "side" | "top" | "custom"
    custom_angle: 当 view_angle="custom" 时使用，单位为度
    返回: (H×W) 投影图像
    """

def rotate_projection(
    image: np.ndarray,
    angle: int  # 90, 180, 270
) -> np.ndarray:
    """旋转投影图像（90°步进）"""

def flip_projection(
    image: np.ndarray,
    direction: str  # "horizontal" | "vertical"
) -> np.ndarray:
    """镜像翻转投影图像"""
```

**支持视角与坐标映射：**

| 视角 | 映射关系 | 说明 |
|:---|:---|:---|
| `front` | X→水平, Y→垂直 | 正视图，对应 XY 平面 |
| `side` | Z→水平, Y→垂直 | 侧视图，对应 ZY 平面 |
| `top` | X→水平, Z→垂直 | 俯视图，对应 XZ 平面 |
| `custom` | 绕指定轴旋转 | 用户指定角度 |

---

### 4.2 `preprocess.py` — 预处理流水线

严格按照规范 1.1-1.2 节实现。

**API：**
```python
def minmax_normalize(image: np.ndarray) -> np.ndarray:
    """Min-Max 归一化至 [0, 1]"""

def zscore_normalize(image: np.ndarray) -> np.ndarray:
    """Z-Score 归一化（零均值单位方差）"""

def fft_phase_correlation(
    img_ref: np.ndarray,
    img_moving: np.ndarray
) -> Tuple[int, int, np.ndarray]:
    """
    FFT 相位相关法计算最优平移。
    返回: (dx, dy, aligned_image)
    实现规范 1.2 节的互功率谱方法。
    """

def align_images(
    img_photo: np.ndarray,
    img_proj: np.ndarray,
    norm_method: str = "minmax"
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    完整预处理流水线：
    1. 归一化（可配置 Min-Max 或 Z-Score）
    2. FFT 相位相关配准
    返回: (归一化实测图, 归一化对齐重建图, (dx, dy))
    """
```

FFT 相位相关法实现细节：
```python
def _phase_correlation(img1, img2):
    # 计算FFT
    f1 = np.fft.fft2(img1)
    f2 = np.fft.fft2(img2)
    # 互功率谱
    cross_power = (f1 * np.conj(f2)) / (np.abs(f1 * np.conj(f2)) + 1e-10)
    # 逆FFT
    cc = np.fft.ifft2(cross_power)
    # 找峰值
    peak = np.unravel_index(np.argmax(np.abs(cc)), cc.shape)
    # 计算偏移（处理FFT的周期性）
    h, w = img1.shape
    dy = (peak[0] + h//2) % h - h//2
    dx = (peak[1] + w//2) % w - w//2
    return dx, dy
```

---

### 4.3 `metrics.py` — 评价指标

严格按照规范第二章和第三章实现全部指标。

**API：**
```python
def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_rmse(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_nrmse_energy(img1: np.ndarray, img2: np.ndarray) -> float:    # 定义1
def compute_nrmse_std(img1: np.ndarray, img2: np.ndarray) -> float:       # 定义2
def compute_nrmse_range(img1: np.ndarray, img2: np.ndarray) -> float:     # 定义3
def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_mae(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_mape(img1: np.ndarray, img2: np.ndarray, eps: float = 1e-8) -> float:
def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_ncc(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_profile_correlation(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float, float]:
    """返回: (rX, rY, rAvg)"""
def compute_gradient_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_histogram_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
def compute_image_entropy(img: np.ndarray) -> float:

def compute_all_metrics(img_photo: np.ndarray, img_proj: np.ndarray) -> dict:
    """
    一键计算全部指标。
    返回字典，key 为指标名。
    """
```

**评价等级函数：**
```python
def rate_psnr(psnr: float) -> str:
    """PSNR ≥ 40: 优秀, 30-40: 良好, 20-30: 一般, <20: 差"""
def rate_ssim(ssim: float) -> str:
    """SSIM ≥ 0.95: 优秀, 0.85-0.95: 良好, 0.70-0.85: 一般, <0.70: 差"""
def rate_ncc(ncc: float) -> str:
    """NCC ≥ 0.95: 优秀, 0.85-0.95: 良好, 0.70-0.85: 一般, <0.70: 差"""

def evaluate_all_rates(metrics: dict) -> dict:
    """返回各指标的评级字符串"""
```

**梯度计算 — 严格遵照规范的中心差分格式：**
```python
# X方向梯度（中心差分）
G_X(i,j) = (I(i+1,j) - I(i-1,j)) / 2
# Y方向梯度（中心差分）
G_Y(i,j) = (I(i,j+1) - I(i,j-1)) / 2
```

**NRMSE 三种定义（严格按规范 2.2 节）：**

| 编号 | 定义 | 分母 |
|:---|:---|:---|
| 定义1（李辉,2007） | √[Σ(Î_photo - Ĩ_proj)² / Σ(Î_photo)²] | 信号能量 |
| 定义2（陈艺诺,2021） | RMSE / σ_photo | 标准差 |
| 定义3（值域归一化） | RMSE / (max - min) | 值域 |

---

### 4.4 `report.py` — 报告生成

**功能：** 将评价结果输出为结构化报告。

**API：**
```python
def generate_report_text(metrics: dict, rates: dict, alignment: Tuple[int, int]) -> str:
    """
    生成规范第五章表格格式的报告文本。
    包含：预处理信息、统计误差、图像质量、综合评价等级。
    """

def save_report_csv(metrics: dict, filepath: str):
    """保存 CSV 格式指标摘要"""

def save_report_txt(metrics: dict, rates: dict, alignment: Tuple[int, int], filepath: str):
    """保存带评价等级的全量报告"""
```

**报告格式（严格遵循规范第五章）：**

```
| 指标类别 | 指标名称          | 计算结果     | 评价等级 |
|:---|:---|:---:|:---:|
| 预处理器 | 最优平移 (dx*, dy*) | (2, -3)    | —       |
| 预处理   | 对齐后 NCC 峰值     | 0.9821      | —       |
| 统计误差 | RMSE                | 0.1234      | —       |
| 统计误差 | NRMSE (标准差)      | 0.2345      | —       |
| 统计误差 | PSNR (dB)          | 25.67       | 一般    |
| ...     | ...                 | ...         | ...     |
```

---

### 4.5 `plotting.py` — 可视化

**功能：** 生成评价用可视化图表（保存为 PNG）。

**API：**
```python
def plot_difference_map(img1, img2, save_path: str):
    """差异热力图"""

def plot_profiles(img1, img2, save_path: str):
    """X/Y 方向剖面对比"""

def plot_histogram_comparison(img1, img2, save_path: str):
    """直方图对比"""

def plot_side_by_side(img_photo, img_proj, save_path: str):
    """并排对比"""

def plot_all_visualizations(img_photo, img_proj, metrics, output_dir: str):
    """生成全部可视化图"""
```

---

## 5. UI 层详细设计

### 5.1 主窗口布局

```
┌──────────────────────────────────────────────────────────────┐
│ [文件菜单] [视图菜单] [帮助]                   版本 v0.1.0   │
├──────────────────────────────────────────────────────────────┤
│  ┌─ 加载面板 ──────────────────────────────────────────────┐ │
│  │  PLY: [浏览...] 已加载: radon_reconstruction_points.ply │ │
│  │  照片: [浏览...] 已加载: 9KV.png                        │ │
│  │  自定义角度: [____]°  [生成投影]                        │ │
│  └──────────────────────────────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────┤
│  ┌────────────────────────────────────────────────────────┐ │
│  │ 实测照片（参考）    │  投影 1 (侧视图)  投影 2 (正视图) │ │
│  │                    │   [↻][↔][↕]       [↻][↔][↕]       │ │
│  │   固定显示          │   [✅ 选定评价]   [✅ 选定评价]   │ │
│  │   不可调整          ├───────────────────────────────────┤ │
│  │                    │  投影 3 (俯视图)  投影 4 (自定义)  │ │
│  │                    │   [↻][↔][↕]       [↻][↔][↕]       │ │
│  │                    │   [✅ 选定评价]   [✅ 选定评价]    │ │
│  └────────────────────────────────────────────────────────┘ │
├──────────────────────────────────────────────────────────────┤
│  ┌─ 结果面板 ─────────────────────────────────────────────┐ │
│  │  [评价报告表格]   [可视化图]   [导出报告]  [保存截图]  │ │
│  └──────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

### 5.2 组件说明

#### `PreviewPanel` — 预览面板（核心交互区）
- 使用 QGridLayout 排列投影卡片
- 每张投影卡片 = `ProjectionCell` 实例
- 第一列始终显示实测照片（只读）
- 右侧按 2×2 或 2×1 排列投影卡片
- 状态管理：跟踪哪个投影被选定

#### `ProjectionCell` — 单个投影控件
- QLabel 显示投影图像（缩放到合适尺寸）
- 控制按钮行：↻旋转90°、↺旋转-90°、↔水平镜像、↕垂直镜像
- "✅ 选定评价" QPushButton
- 选定后高亮边框（绿色）
- 支持滚轮放大缩小的图像查看

#### `ResultPanel` — 结果面板
- QTabWidget 分页：评价报告 / 可视化对比
- "评价报告"页：QTableWidget 展示规范第五章的表格
- "可视化对比"页：QLabel 展示对比图（差异图、剖面图等）
- 导出按钮：导出报告TXT/CSV

#### `LoadPanel` — 加载面板
- QFileDialog 选择 PLY 和照片文件
- QDoubleSpinBox 输入自定义角度（0-360°）
- "生成投影" QPushButton

### 5.3 信号/槽机制

```python
# LoadPanel → PreviewPanel
loadPanel.projectionGenerated.connect(previewPanel.loadProjections)

# PreviewPanel → 内部
projectionCell.rotationChanged.connect(previewPanel.updateProjectionImage)
projectionCell.selected.connect(previewPanel.setActiveProjection)

# PreviewPanel → ResultPanel
previewPanel.evaluationRequested.connect(resultPanel.runEvaluation)
previewPanel.projectionsReady.connect(resultPanel.setProjectionData)
```

---

## 6. 数据处理流程

### 6.1 投影生成流程

```python
# 1. 加载点云
points, intensities = load_ply(filepath)

# 2. 生成各视角投影
projections = {
    "side": project_points(points, intensities, "side"),
    "front": project_points(points, intensities, "front"),
    "top": project_points(points, intensities, "top"),
}
if custom_angle is not None:
    projections["custom"] = project_points(points, intensities, "custom", custom_angle=custom_angle)

# 3. 传入 UI 显示
```

### 6.2 评价流程

严格按照规范第四章的五步流程：

```
步骤一：图像预处理
  ├── 强度归一化（Min-Max 或 Z-Score）
  └── FFT 相位相关法自动位置对齐

步骤二：逐像素误差计算
  ├── MSE / RMSE
  ├── NRMSE（三种定义）
  ├── PSNR
  ├── MAE
  └── MAPE

步骤三：结构相似性评估
  ├── SSIM
  ├── NCC
  ├── 剖面相关性（X方向、Y方向）
  └── 梯度相关性（中心差分）

步骤四：分布特性分析
  ├── 直方图相关性
  └── 图像熵（实测图与重建图分别计算）

步骤五：综合评级
  └── 参照各指标评价标准表，给出优秀/良好/一般/差
```

---

## 7. 测试策略

### 单元测试 (pytest)

| 测试文件 | 测试内容 |
|:---|:---|
| `test_projection.py` | 加载PLY、各视角投影、旋转/镜像操作 |
| `test_preprocess.py` | 归一化（两种方法）、FFT配准、对齐流水线 |
| `test_metrics.py` | 每项指标的正确性、边界条件（全零图、全黑图） |

### 测试数据
- 使用简化测试数据（小尺寸合成图像）
- 各指标与手工计算结果对比验证

---

## 8. 依赖管理

### 核心依赖 (`pyproject.toml`)

```toml
[project]
name = "recon-eval"
version = "0.1.0"
requires-python = ">=3.9"
dependencies = [
    "numpy>=1.24",
    "scipy>=1.10",
    "matplotlib>=3.7",
    "pillow>=10.0",
    "PyQt5>=5.15",
]
```

| 包名 | 用途 |
|:---|:---|
| numpy | 数值计算、矩阵操作 |
| scipy | 图像滤波（SSIM用）、FFT |
| matplotlib | 可视化图表（嵌入PyQt） |
| pillow | 图片加载 |
| PyQt5 | 桌面GUI框架 |

无 OpenCV 依赖（保持轻量，用 numpy+scipy 实现全部图像处理），但若发现 FFT 配准精度不够，可考虑添加 OpenCV 的 `phaseCorrelate` 作为备选。

---

## 9. 实施计划

### 第一阶段：Core 引擎开发
1. 初始化项目结构（pyproject.toml, src 布局）
2. 实现 `ply_io.py` — PLY 加载
3. 实现 `projection.py` — 点云投影
4. 实现 `preprocess.py` — 归一化 + FFT配准
5. 实现 `metrics.py` — 全部13+指标 + 评级
6. 实现 `report.py` — 报告生成
7. 实现 `plotting.py` — 可视化
8. 编写单元测试

### 第二阶段：UI 开发
9. 实现 `app.py` + `main_window.py` — 主窗口框架
10. 实现 `load_panel.py` — 加载面板
11. 实现 `projection_cell.py` — 单个投影控件
12. 实现 `preview_panel.py` — 预览面板（核心交互）
13. 实现 `result_panel.py` + `report_table.py` — 结果展示
14. UI 集成测试

### 第三阶段：交付
15. 端到端测试
16. 文档完善
17. 演示数据验证

---

## 10. 边界情况处理

| 场景 | 处理策略 |
|:---|:---|
| PLY 无颜色/强度信息 | 使用默认值，仅评估投影形状 |
| 照片与投影尺寸不同 | 自动缩放至统一尺寸后预处理 |
| FFT 配准找不到明显峰值 | 弹出警告，提供手动微调模式 |
| 投影全黑/全零 | 跳过指标计算，提示用户检查数据 |
| MAPE 分母为零 | 加 ε = 1e-8 防止除零（规范明确） |
| 投影需要翻转镜像 | 通过 UI 的镜像按钮手动调整 |
