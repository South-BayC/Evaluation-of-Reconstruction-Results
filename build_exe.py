"""PyInstaller 打包脚本 — 三维重建评估平台 ReconEval"""
import os
import sys
import shutil
import subprocess

# ============================================================
# 配置
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "dist")
APP_NAME = "ReconEval"

# 需要额外包含的数据文件（示例数据）
EXTRA_DATA = [
    (DATA_DIR, "data"),
]

# 需要显式 hidden import 的模块
HIDDEN_IMPORTS = [
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_pdf",
    "PIL._tkinter_finder",
    "scipy.ndimage",
    "scipy.spatial",
    "scipy.fft",
]

# ============================================================
# 清理旧的构建产物
# ============================================================
for d in ["build", "dist"]:
    path = os.path.join(PROJECT_ROOT, d)
    if os.path.exists(path):
        print(f"清理 {path} ...")
        shutil.rmtree(path, ignore_errors=True)

# 清理 spec 文件
spec_path = os.path.join(PROJECT_ROOT, f"{APP_NAME}.spec")
if os.path.exists(spec_path):
    os.remove(spec_path)

# ============================================================
# 构建 PyInstaller 命令
# ============================================================
cmd = [
    sys.executable, "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--name", APP_NAME,
    "--onefile",                 # 单 exe 模式，所有依赖打包进 exe
    "--windowed",                # Windows 无控制台窗口
    "--add-data", f"{SRC_DIR}{os.pathsep}src",
    "--paths", SRC_DIR,
    # "--icon", os.path.join(PROJECT_ROOT, "data", "9KV.png"),  # 如需自定义图标，先用 PNG 转 .ico
    "--hidden-import", "recon_eval",
]

# 添加 hidden imports
for mod in HIDDEN_IMPORTS:
    cmd.extend(["--hidden-import", mod])

# 排除不必要的模块以减小体积
# 注意：不要排除 unittest，scipy/numpy 间接依赖它
EXCLUDES = [
    "tkinter", "test",
    "PIL.ImageShow", "PIL.ImageQt",
    "matplotlib.tests", "matplotlib.testing",
]
for mod in EXCLUDES:
    cmd.extend(["--exclude-module", mod])

# 入口脚本
entry_point = os.path.join(SRC_DIR, "recon_eval", "ui", "app.py")
cmd.append(entry_point)

# ============================================================
# 执行打包
# ============================================================
print("=" * 60)
print("PyInstaller 打包命令:")
print(" ".join(cmd))
print("=" * 60)

result = subprocess.run(cmd, cwd=PROJECT_ROOT)
if result.returncode != 0:
    print(f"打包失败，返回码: {result.returncode}")
    sys.exit(1)

# ============================================================
# 复制示例数据到输出目录（与 exe 同级）
# ============================================================
dist_data_dir = os.path.join(OUTPUT_DIR, "data")
os.makedirs(dist_data_dir, exist_ok=True)
for item in os.listdir(DATA_DIR):
    src_item = os.path.join(DATA_DIR, item)
    dst_item = os.path.join(dist_data_dir, item)
    if os.path.isfile(src_item):
        shutil.copy2(src_item, dst_item)
        print(f"  复制数据: {item}")

# ============================================================
# 输出摘要
# ============================================================
exe_path = os.path.join(OUTPUT_DIR, f"{APP_NAME}.exe")
if os.path.exists(exe_path):
    size_mb = os.path.getsize(exe_path) / (1024 * 1024)
    print(f"\n✅ 打包成功!")
    print(f"   入口: {exe_path}")
    print(f"   EXE 大小: {size_mb:.1f} MB")
    print(f"   数据目录: {dist_data_dir} (可选，用于快速加载示例)")
    print(f"\n提示: 单文件 exe 首次启动会自解压，稍慢几秒。")
    print(f"      exe 运行时不依赖任何外部文件夹，可独立运行。")
else:
    print(f"\n❌ 打包失败: {exe_path} 不存在")
