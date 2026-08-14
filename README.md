# 三维重建评估平台 (ReconEval)

基于《等离子体三维点云侧视图重建结果评价方案》的桌面评估工具。

## 快速开始

### 方式一：使用可执行文件（推荐）

```bash
# 直接运行打包好的 exe（无需安装 Python）
dist/ReconEval.exe
```

> exe 为单文件自包含，不依赖任何外部文件夹。首次启动会自解压，稍慢几秒。
> 示例数据位于 `dist/data/`，可选，与 exe 同级放置即可方便加载。

### 方式二：源码运行

```bash
# 安装依赖
pip install -e .

# 启动 GUI 应用
python -m recon_eval.ui.app
```

### 使用流程

1. 点击 **浏览 PLY** 选择点云文件
2. 点击 **浏览图片** 选择实测照片
3. 设置自定义视角角度（可选）
4. 点击 **生成投影**
5. 在投影预览区使用旋转/镜像按钮调整各视角
6. 点击 **✅ 选定评价** 执行全指标评估
7. 查看评价报告和可视化对比
8. 导出报告 (TXT/CSV)

## 评价指标

| 类别 | 指标 | 参考来源 |
|:---|:---|---:|
| 预处理 | Min-Max / Z-Score 归一化 | 侧视图评价方案 §1.1 |
| 预处理 | FFT 相位相关自动配准 | 侧视图评价方案 §1.2 |
| 统计误差 | MSE / RMSE | §2.1 |
| 统计误差 | NRMSE（能量/标准差/值域） | §2.2（三种定义） |
| 统计误差 | PSNR（含评级表） | §2.3 |
| 统计误差 | MAE / MAPE | §2.4-2.5 |
| 图像质量 | SSIM（含评级表） | §3.1 |
| 图像质量 | NCC | §3.2 |
| 图像质量 | 剖面相关性（X/Y方向） | §3.3 |
| 图像质量 | 梯度相关性（中心差分） | §3.4 |
| 图像质量 | 直方图相关性 | §3.5 |
| 图像质量 | 图像熵（Shannon熵） | §3.6 |

## 项目结构

```
三维重建评估/
├── src/recon_eval/
│   ├── core/              # 计算引擎（无GUI依赖）
│   │   ├── projection.py       # 点云→2D投影（任意视角）
│   │   ├── preprocess.py       # 归一化 + FFT配准
│   │   ├── metrics.py          # 17项评价指标
│   │   ├── report.py           # 结构化报告生成
│   │   └── plotting.py         # 可视化图表
│   ├── ui/                # PyQt5 界面
│   │   ├── app.py, main_window.py
│   │   ├── load_panel.py, preview_panel.py, result_panel.py
│   │   └── widgets/
│   │       ├── projection_cell.py  # 单个投影控件
│   │       └── report_table.py     # 报告表格
│   └── utils/
│       └── ply_io.py         # PLY 文件读写
├── tests/                 # 单元测试/集成测试
├── data/                  # 示例数据
├── docs/
│   └── 2026-07-16-recon-eval-platform-design.md
├── dist/
│   ├── ReconEval.exe      # 单文件可执行程序（100 MB）
│   └── data/              # 示例数据（可选，供 exe 加载）
├── build_exe.py           # PyInstaller 打包脚本
└── README.md
```

## 运行测试

```bash
pytest tests/ -v
```

## 构建可执行文件

```bash
python build_exe.py
```

输出位于 `dist/ReconEval.exe`，单文件自包含（含 numpy/scipy/PyQt5 等全部依赖），可在任意 Windows 电脑上直接运行，无需安装 Python。

## 技术栈

Python 3.9+, NumPy, SciPy, Matplotlib, Pillow, PyQt5, PyInstaller
