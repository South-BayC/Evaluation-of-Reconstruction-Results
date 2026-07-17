# 三维重建评估平台 (ReconEval) — 项目总结

> 生成日期：2026-07-17
> 基于《等离子体三维点云侧视图重建结果评价方案》

---

## 一、项目概述

本平台是一个桌面 GUI 评估工具，用于定量评价**等离子体三维点云重建**的质量。核心思路：将 **3D 重建点云** 投影到 **2D 视角图像**，再与 **实测照片** 进行多维度对比，输出结构化评价报告。

### 评价逻辑

```
点云 (.PLY) ──→ 投影 (任意视角) ──→ 投影图像
                                         │
实测照片 ──────────────────────────→ 配准对齐 ──→ 17项指标计算 ──→ 报告
```

---

## 二、整体架构

```
三维重建评估/
├── src/recon_eval/
│   ├── core/              ← 计算引擎（纯 NumPy/SciPy，无 GUI 依赖）
│   │   ├── projection.py     点云→2D 投影
│   │   ├── preprocess.py     归一化 + FFT 配准
│   │   ├── metrics.py        17项评价指标
│   │   ├── report.py         结构化报告生成
│   │   └── plotting.py       可视化图表
│   ├── ui/                ← PyQt5 图形界面
│   │   ├── app.py             应用入口
│   │   ├── main_window.py     主窗口
│   │   ├── load_panel.py      文件加载面板
│   │   ├── preview_panel.py   投影预览面板
│   │   ├── result_panel.py    结果展示面板
│   │   └── widgets/
│   │       ├── projection_cell.py   单个投影控件
│   │       └── report_table.py      报告表格
│   └── utils/
│       └── ply_io.py        PLY 文件读写
├── tests/                 ← 46个测试用例
│   ├── test_projection.py
│   ├── test_preprocess.py
│   ├── test_metrics.py
│   ├── test_report.py
│   └── test_plotting.py
├── data/                  ← 示例数据
│   └── sample.ply
├── docs/
│   └── 2026-07-16-recon-eval-platform-design.md
├── pyproject.toml
└── README.md
```

---

## 三、核心模块详解

### 3.1 `utils/ply_io.py` — PLY 文件读写

**功能**：解析 PLY 格式的三维点云。

| 函数 | 用途 |
|---|---|
| `read_ply(filepath)` | 读取 PLY，返回顶点数组 (N×3) 和面片列表 |
| `write_ply(filepath, vertices, faces)` | 写 PLY 文件 |

**设计点**：
- 自适应格式检测：支持 ASCII 和 binary_little_endian 两种编码
- 支持法向量 (nx, ny, nz) 属性，降级为 None 若不存在
- 暂不支持 .ply 纹理属性
- 内置自定义 `PLYParseError` 异常类

---

### 3.2 `core/projection.py` — 点云→2D 投影

**功能**：将 3D 点云从任意视角投影为 2D 灰度图像。采用正交投影（坐标轴选择），不做透视变换。

**核心函数**：

| 函数 | 用途 |
|---|---|
| `project_points(points, intensities, view_angle, image_size, ...)` | 主流程：选轴 → 可选平面内旋转 → 栅格化 |
| `_rasterize(proj_x, proj_y, intensities, image_size, reference_scale)` | 坐标归一化 + 缩放 + 自动选择渲染策略 |
| `_point_rasterize(...)` | 单像素累积渲染：每个点→1像素 |
| `_cell_rasterize(...)` | 体素面积渲染：每个网格体素→填满对应像素块 |

**参数**：
| 参数 | 默认值 | 说明 |
|---|---|---|
| `view_angle` | `"side"` | `"front"`(XY) / `"side"`(ZY) / `"top"`(XZ) / `"custom"` |
| `image_size` | (512, 512) | 输出图像尺寸 (H, W) |
| `custom_angle` | None | 自定义视角水平旋转角（度） |
| `rotation` | 0 | 投影平面内旋转（90°倍数），在栅格化前旋转 2D 坐标 |
| `smooth_sigma` | None | 高斯平滑 sigma，默认不平滑 |
| `reference_scale` | None | 统一像素/单位缩放比，确保多视角间物理尺寸一致 |

**视角映射**：
```
front → XY 平面:  base_x = X,  base_y = Y
side  → ZY 平面:  base_x = Z,  base_y = Y
top   → XZ 平面:  base_x = X,  base_y = Z
custom → 绕 Y 轴旋转: 由 custom_angle 构造旋转矩阵
```

**自动双模式栅格化**（核心设计）：

```
点云 2D 投影坐标
    ↓
检测两个方向的唯一坐标数 (n_u, n_v)
    ↓
判断是否为规则网格（间距变异系数 CV < 1%）
    ↓
判断网格是否比像素稀疏
    ↓
┌─ 规则网格 + 至少一个方向稀疏
│      → _cell_rasterize（体素面积渲染）
│        每个体素 → 填满对应像素块（最近邻上采样）
│        空体素 → 保持黑色
│        不创造新数据，不插值，忠实反映体素结构
│
└─ 否则 → _point_rasterize（单像素累积）
         每个点 → 恰好 1 个像素
         落在同一像素的多个点 → 强度取平均
```

**两种渲染方式的对比**：

| 特性 | `_point_rasterize` | `_cell_rasterize` |
|---|---|---|
| 触发条件 | 不规则散点 / 高密点云 | 规则网格 + 任一方向网格比像素稀疏 |
| 每个点/体素 | → 恰好 1 个像素 | → 填满对应像素块 |
| 空体素 | 不产生任何像素 | 保持黑色 |
| 强度取值 | 点云原始强度，多点到同像素时取平均 | 体素内平均强度，最近邻上采样 |
| 是否创造新数据 | 否 | 否（最近邻，无插值） |
| 适用数据 | LiDAR、散点云 | Abel/Radon 断层重建输出 |

**缩放与居中**：
- 点云坐标归一化到 [0,1]，等比缩放（保持宽高比）适配画布
- 内容居中放置，不拉伸变形
- 支持 `reference_scale` 统一缩放比，确保不同视角间物理尺寸一致

**输出**：(H, W) 灰度图，值域 [0, ∞)，float64

---

### 3.3 `core/preprocess.py` — 归一化 + 配准

**功能**：在计算指标前，将投影图像和参考照片进行**标准化**和**空间配准**。

#### 3.3.1 归一化

| 函数 | 公式 | 用途 |
|---|---|---|
| `minmax_normalize(img)` | (I - min) / (max - min) | 线性缩放到 [0,1] |
| `zscore_normalize(img)` | (I - μ) / σ | 零均值单位方差 |
| `auto_normalize(img, method)` | 选择器 | 根据方法名自动调用 |

#### 3.3.2 FFT 相位相关配准

| 函数 | 用途 |
|---|---|
| `fft_register(target, reference)` | FFT 相位相关 + 亚像素插值配准 |
| `apply_registration(image, shift)` | 应用平移变换 |

**算法**：
1. 计算两图的互功率谱：`R = (F_target * conj(F_ref)) / |F_target * conj(F_ref)|`
2. IFFT 得到峰值位置 → 整数位移
3. 以峰值 ±0.5 像素邻域做二次曲面拟合 → **亚像素精度**
4. 用 `scipy.ndimage.shift` 进行三次样条插值平移

#### 3.3.3 主流程

| 函数 | 用途 |
|---|---|
| `preprocess_pipeline(proj_image, ref_image, norm_method, do_register)` | 按序执行：归一化 → 配准 |

---

### 3.4 `core/metrics.py` — 17项评价指标

**分类**：5 项统计误差 + 6 项图像质量 + 6 项剖面/梯度/直方图。

#### 统计误差类（逐像素差异）

| 指标 | 函数 | 公式 | 备注 |
|---|---|---|---|
| MSE | `compute_mse(proj, ref)` | Σ(p - r)² / N | 均方误差 |
| RMSE | `compute_rmse(proj, ref)` | √MSE | 均方根误差 |
| NRMSE (能量) | `compute_nrmse_energy(proj, ref)` | RMSE / Σ(p - p̄)² | 以投影图方差归一化 |
| NRMSE (标准差) | `compute_nrmse_std(proj, ref)` | RMSE / σ_ref | 以参考图标准差归一化 |
| NRMSE (值域) | `compute_nrmse_range(proj, ref)` | RMSE / (max_ref - min_ref) | 以参考图值域归一化 |
| PSNR | `compute_psnr(proj, ref)` | 10·log₁₀(1² / MSE) | 峰值信噪比，[0,∞)，带评级 |
| MAE | `compute_mae(proj, ref)` | Σ\|p - r\| / N | 平均绝对误差 |
| MAPE | `compute_mape(proj, ref)` | (100/N)·Σ\|p - r\| / |r| | 平均绝对百分比误差 |

**PSNR 评级标准**：
| PSNR 范围 | 等级 | 说明 |
|---|---|---|
| > 40 dB | 优 | 重建质量极高 |
| 30–40 dB | 良好 | 重建质量好 |
| 20–30 dB | 一般 | 部分失真 |
| < 20 dB | 差 | 重建质量低 |

**MAPE 保护**：分母为 0 时跳过该像素，分母非零才纳入计算。

#### 图像质量类（结构相似性）

| 指标 | 函数 | 公式 / 原理 | 备注 |
|---|---|---|---|
| SSIM | `compute_ssim(proj, ref)` | (2μₚμᵣ + C₁)(2σₚᵣ + C₂) / ((μₚ²+μᵣ²+C₁)(σₚ²+σᵣ²+C₂)) | 11×11 高斯窗口，C₁=0.01², C₂=0.03² |
| NCC | `compute_ncc(proj, ref)` | Σ(p-p̄)(r-r̄) / √(Σ(p-p̄)²·Σ(r-r̄)²) | 归一化互相关，[-1, 1] |

**SSIM 评级标准**：
| SSIM 范围 | 等级 |
|---|---|
| ≥ 0.95 | 结构几乎一致 |
| 0.85–0.95 | 结构高度相似 |
| 0.70–0.85 | 结构相似 |
| < 0.70 | 结构有明显差异 |

**剖面相关性**（沿图像中轴）：

| 函数 | 用途 |
|---|---|
| `compute_profile_correlation_x(proj, ref)` | 垂直中轴列的水平剖面相关系数 |
| `compute_profile_correlation_y(proj, ref)` | 水平中轴行的垂直剖面相关系数 |
| `compute_profile_correlation(proj, ref)` | min(X, Y) 作为综合值 |

**梯度相关性**：

| 函数 | 用途 |
|---|---|
| `compute_gradient_correlation(proj, ref)` | Sobel 梯度方向图的相关系数 |
| `compute_histogram_correlation(proj, ref)` | 灰度直方图的相关系数，64 bins |
| `compute_entropy(proj)` | 单图 Shannon 熵 H = -Σ pᵢ·log₂(pᵢ)（8-bit 256 bins） |

**综合评分**：`compute_all_metrics(proj, ref, norm_method, do_register)` → 返回包含全部 17 项指标的字典。

---

### 3.5 `core/report.py` — 报告生成

**功能**：将指标结果整理为结构化的文本/CSV 报告。

| 函数 | 用途 |
|---|---|
| `generate_report_text(metrics_dict, file_path=None)` | 生成 TXT 报告 |
| `generate_report_csv(metrics_dict, file_path=None)` | 生成 CSV 报告 |
| `generate_multi_view_report(all_metrics, ...)` | 多视角综合报告 |
| `summarize_report_text(report_text)` | 提取关键指标摘要 |

**报告内容**：
- 头部：文件名、图像尺寸、评价时间
- 预处理设置：归一化方法、是否配准
- 配准信息：检测到的平移量 (Δx, Δy)
- 各项指标数值及其评级
- 综合评价结论

---

### 3.6 `core/plotting.py` — 可视化

**功能**：生成对比图和辅助分析图。

| 函数 | 用途 |
|---|---|
| `plot_comparison(proj_image, ref_image, ...)` | 并排对比 + 差异热图（3 面板） |
| `plot_registration(registered, ref, shift)` | 配准效果可视化 |
| `plot_metrics_radar(metrics_dict)` | 指标雷达图 |
| `projection_quality_summary(proj_image, ref_image, metrics_dict)` | 综合评价图（4 面板） |

---

## 四、UI 结构（PyQt5）

### `main_window.py` — 主窗口

布局：三面板 + 状态栏

```
┌─────────────────────────────────────────┐
│  [加载面板]    [预览面板]    [结果面板]   │
│  ┌──────────┐  ┌──────────┐  ┌────────┐│
│  │ PLY 选择  │  │ 8视图网格 │  │指标表格││
│  │ 图片选择  │  │ 旋转/镜像 │  │对比图  ││
│  │ 视角参数  │  │ 选定评价  │  │导出按钮││
│  │ 生成投影  │  │          │  │        ││
│  └──────────┘  └──────────┘  └────────┘│
│  状态栏 │
└─────────────────────────────────────────┘
```

**信号/槽架构**：
```
load_panel.projection_generated  →  preview_panel.display_projections
preview_panel.evaluate_requested  →  main_window.run_evaluation
main_window.evaluation_complete  →  result_panel.show_results
```

### `projection_cell.py` — 单视角控件

每个单元格包含：
- QLabel 显示投影图
- QLabel 显示视角标签
- 旋转按钮（顺时针/逆时针 90°）
- 镜像按钮（水平/垂直）
- "选定评价"复选框

### `report_table.py` — 报告表格

- 左列：指标名称
- 右列：数值 + 评级
- 颜色编码：优（绿）、良好（蓝）、一般（橙）、差（红）

---

## 五、测试体系（59个测试用例）

| 测试文件 | 用例数 | 覆盖内容 |
|---|---|---|
| `test_projection.py` | ~15 | 正交投影（front/side/top）、栅格化、规则网格自动选择、缩放/旋转、边界条件 |
| `test_preprocess.py` | ~15 | 归一化、FFT 配准（已知位移）、亚像素精度、分辨率不匹配集成 |
| `test_metrics.py` | ~18 | 全部 17 项指标、理想匹配/极端情况/数值稳定性、非等尺寸图像兼容 |
| `test_report.py` | ~5 | TXT 报告、CSV 报告、多视角报告、分辨率信息记录验证 |
| `test_plotting.py` | ~6 | 对比图、热图、雷达图、注册效果图、质量综述图 |

**测试策略**：
- 指标测试使用**已知数值**的合成数据验证等式是否成立
- 配准测试使用**已知位移**验证亚像素精度
- 浮点比较使用 `np.testing.assert_allclose`
- 包含边界条件：空图像、单色图、全黑/全白、正方形 vs 矩形
- **分辨率不匹配集成测试**：验证不同分辨率下三种缩放策略的正确性（`identity`/`match_ref`/`custom_size`）

---

## 六、关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|---|
| GUI 框架 | PyQt5 | 成熟稳定，无需前端构建 |
| 指标引擎 | 纯 NumPy/SciPy | 无 GPU 依赖，可单元测试 |
| 文件格式 | PLY | 最常见点云格式，支持 ASCII/Binary |
| 配准方法 | FFT 相位相关 | 亚像素精度，对大位移和噪声鲁棒 |
| SSIM 窗口 | 11×11 高斯, K₁=0.01, K₂=0.03 | 与 scikit-image 默认值一致 |
| 投影方式 | **正交投影**（坐标轴选择） | 等离子体点云为规则网格结构，无需透视变形，投影前后保持物理比例一致 |
| 栅格化策略 | **自动双模式**（`_point_rasterize` / `_cell_rasterize`） | 不规则散点用单像素累积，规则网格用体素面积渲染，两种数据各取最优 |
| 分辨率不匹配 | **三策略 + 用户确认** | `identity`: 不缩放；`match_ref`: 缩放到参考图尺寸；`custom_size`: 用户指定尺寸 |
| 包管理 | pyproject.toml | PEP 621 标准，现代 Python 规范 |

---

## 七、评价指标总览

```
静态误差 (5项)
  ├─ MSE / RMSE / NRMSE (3种) / PSNR / MAE / MAPE
  └─ 逐像素差异驱动，适合评估整体亮度/对比度一致性

图像质量 (6项)
  ├─ SSIM / NCC → 结构相似性
  ├─ 剖面相关性 (X/Y) → 中轴线轮廓匹配度
  ├─ 梯度相关性 → 边缘/纹理方向一致性
  ├─ 直方图相关性 → 灰度分布相似性
  └─ 图像熵 → 信息含量评估（单值，不配对）

指标间关系：
  - MSE/RMSE/MAE 越低越好；PSNR/SSIM/NCC 越高越好
  - NRMSE 三种定义侧重点不同：能量版关注信号解释力；
    标准差版关注数据范围适配；值域版是最大可能误差百分比
  - SSIM 对结构感知最敏感，MSE 对像素级偏差最直接
```

---

## 八、数据流向

```
用户操作 → LoadPanel (文件选择)
         ├──→ projection_generated (信号)
         │          ↓
         │    ProjectionEngine
         │      .project_ply() → 8视角图像
         │          ↓
         │    PreviewPanel (显示8视图)
         │      .投影调整 (旋转/镜像)
         │      .选定视角 → evaluate_requested (信号)
         │          ↓
         │    MainWindow.run_evaluation()
         │      ├── PreprocessPipeline (归一化+配准)
         │      ├── MetricsComputer (17项指标)
         │      └── ReportGenerator (TXT/CSV)
         │          ↓
         │    ResultPanel (显示结果)
         │      ├── ReportTable (指标表格)
         │      └── Plotting (对比图/雷达图)
         │          ↓
         └── 导出 (TXT/CSV)
```

---

## 九、运行方式

```bash
# 安装
pip install -e .

# 运行 GUI
python -m recon_eval.ui.app

# 运行测试
pytest tests/ -v
```

---

## 十、已知问题与待解决

### 10.1 投影与实测照片的分辨率不匹配（关键问题）

**现状**：
- 投影以固定尺寸生成（默认 `image_size=512`，即 512×512 像素）
- 实测照片可以是任意分辨率（如 2000×1500、4000×3000 等）
- `preprocess.py` 的 `match_content_size()` 是目前唯一的分辨率适配手段

**`match_content_size()` 的当前做法**：
1. 检测照片内容的外接矩形 → 目标尺寸 `(target_h, target_w)`
2. 裁剪投影内容到其外接矩形
3. 用 `scipy.ndimage.zoom` 将投影缩放到 `(target_h, target_w)`
4. 放回照片尺寸的全零画布中（居中放置）

**存在的问题**：

| 问题 | 影响 |
|---|---|
| **上采样插值伪影** | 若照片分辨率远高于投影（常见情况），投影被双线性插值放大 → 引入模糊/锯齿 → MSE/PSNR 等指标被"惩罚" |
| **下采样信息丢失** | 若照片分辨率更低，投影下采样丢失高频细节 → 梯度相关性、剖面相关性受影响 |
| **无用户可见提示** | 用户完全不知道发生了分辨率匹配，也不知道引入了插值误差 |
| **始终以照片为主** | 缩放方向总是"投影去适配照片"，没有选项让用户选择以哪个分辨率为主 |
| **报告中没有记录** | 生成的 TXT/CSV 报告不包含原始分辨率信息和缩放比例，结果不可追溯 |
| **测试覆盖缺失** | 测试用例均使用等尺寸合成数据，从未验证分辨率不匹配的真实场景 |
| **无分辨率一致性检查** | 整个流程中没有任何地方检查并警告用户两张图的分辨率差异 |

**已修复（2026-07-17）** ✅

| 修复项 | 状态 | 涉及文件 |
|---|---|---|
| 1. 报告增加原始尺寸、缩放比例字段 | ✅ 已完成 | `report.py` TXT/MD/CSV 均含分辨率头部 |
| 2. 缩放前弹出确认对话框 | ✅ 已完成 | `preview_panel.py` → `_show_resolution_dialog()` |
| 3. 三模式缩放策略 | ✅ 已完成 | `preprocess.py` → `match_content_size()`, `align_images()` |
| 4. 报告标注缩放信息 | ✅ 已完成 | 报告中注明"缩放策略"+"缩放因子"+备注 |
| 5. 分辨率不匹配测试 | ✅ 已完成 | 新增 6 个集成测试 |

### 10.2 其他待改进

- [ ] 更多点云格式支持（.pcd, .xyz）
- [ ] 批量处理多个重建
- [ ] 英文界面
- [ ] 内存保护：超大分辨率照片（如 6000×4000+）直接送入 metrics 可能 OOM

---

## 十一、开发状态

- [x] PLY 文件读写
- [x] 任意视角点云投影（带抗锯齿）
- [x] 双方法归一化（Min-Max / Z-Score）
- [x] FFT 亚像素配准
- [x] 全部 17 项评价指标
- [x] 结构化报告生成（TXT/CSV）
- [x] 可视化对比图
- [x] PyQt5 完整 GUI
- [x] 59 个测试用例（含6个分辨率不匹配集成测试）
- [x] 基础分辨率适配（`match_content_size`，三策略）
- [x] 分辨率不匹配的用户提示 / 选项控制（对话框）
- [x] 报告记录分辨率缩放信息（TXT/MD/CSV）
- [x] 非等尺寸图像的指标稳定性验证（6个集成测试）
