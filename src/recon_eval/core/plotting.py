"""评价可视化图表生成"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def _setup_chinese_font():
    """配置中文字体，解决标题乱码问题"""
    candidates = [
        "Microsoft YaHei", "SimHei", "DengXian",
        "STHeiti", "KaiTi", "FangSong",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    # 回退：尝试自动查找任意带 CJK 的字体
    import re
    for f in fm.fontManager.ttflist:
        if re.search(r"[\u4e00-\u9fff]", f.name):
            plt.rcParams["font.sans-serif"] = [f.name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return f.name
    return None


_setup_chinese_font()


def plot_difference_map(
    img1: np.ndarray,
    img2: np.ndarray,
    save_path: str,
    title: str = "差异热力图",
):
    """生成差异热力图"""
    diff = np.abs(img1 - img2)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(diff, cmap="hot", aspect="equal")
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

    px1 = np.mean(img1, axis=0)
    px2 = np.mean(img2, axis=0)
    ax1.plot(px1, "b-", label=label1, linewidth=1.5)
    ax1.plot(px2, "r--", label=label2, linewidth=1.5)
    ax1.set_xlabel("X (列)")
    ax1.set_ylabel("平均强度")
    ax1.set_title("X 方向剖面")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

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
    """生成并排对比图

    使用 aspect="equal" 保持图像原始像素宽高比，避免内容被拉伸变形。
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.imshow(img_photo, cmap="hot", aspect="equal")
    ax1.set_title(title_photo)
    ax1.axis("off")
    ax2.imshow(img_proj, cmap="hot", aspect="equal")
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
