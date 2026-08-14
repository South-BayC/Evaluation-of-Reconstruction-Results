"""结构化评价报告生成"""
from typing import Dict, Tuple, Optional
import os
import numpy as np

from recon_eval.core.preprocess import ScaleInfo


def generate_report_text(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    ncc_peak: Optional[float] = None,
    scale_info: Optional[ScaleInfo] = None,
    img_photo: Optional[np.ndarray] = None,
    img_proj: Optional[np.ndarray] = None,
) -> str:
    """
    生成结构化评价报告文本（遵循规范第五章表格格式）。

    Args:
        metrics: 指标字典
        rates: 评级字典
        alignment: (dx, dy) 平移偏移量
        ncc_peak: 对齐后 NCC 峰值
        scale_info: 缩放记录（可选）
        img_photo: 原始照片数组（用于获取尺寸，可选）
        img_proj: 原始投影数组（用于获取尺寸，可选）
    """
    dx, dy = alignment
    lines = []
    lines.append("=" * 70)
    lines.append("          三维重建侧视图评价报告")
    lines.append("=" * 70)
    lines.append("")

    # ---- 图像信息 ----
    lines.append("【图像信息】")
    lines.append("-" * 60)
    if scale_info is not None:
        ph, pw = scale_info.photo_size
        jh, jw = scale_info.proj_size
        lines.append(f"  照片原始尺寸: {pw} × {ph}")
        lines.append(f"  投影原始尺寸: {jw} × {jh}")
        if scale_info.scaling_applied:
            strategy_map = {
                "to_photo": "以照片分辨率为基准（投影缩放适配照片，外接矩形等比）",
                "to_proj": "以投影分辨率为基准（照片缩放适配投影，外接矩形等比）",
                "to_unified": "统一中间尺寸（两者同时缩放，外接矩形等比）",
                "contour_area": "强度轮廓匹配（面积法加权LS，统一等比缩放）",
                "contour_dist": "强度轮廓匹配（距离法加权LS，统一等比缩放）",
                "contour_median": "强度轮廓匹配（距离法中位数，统一等比缩放）",
                "aniso_bbox": "各向异性缩放（外轮廓 bbox 独立缩放 h/w）",
                "aniso_core": "核各向异性缩放（核 bbox 独立缩放 h/w）",
                "none": "不缩放（仅统一画布）",
            }
            desc = strategy_map.get(scale_info.strategy, scale_info.strategy)
            sf = scale_info.scale_factors
            lines.append(f"  缩放策略: {desc}")
            lines.append(f"  缩放因子 (h×w): {sf.get('h', 1.0):.4f} × {sf.get('w', 1.0):.4f}")
            lines.append(f"  → 投影经缩放后计算指标")
        else:
            lines.append("  缩放: 未缩放（两图内容尺寸一致）")
    else:
        if img_photo is not None:
            h, w = img_photo.shape
            lines.append(f"  照片尺寸: {w} × {h}")
        if img_proj is not None:
            h, w = img_proj.shape
            lines.append(f"  投影尺寸: {w} × {h}")
    rh, rw = (img_photo.shape if img_photo is not None else (0, 0))
    lines.append(f"  评价时统一尺寸: {rw} × {rh}")
    lines.append("")

    # ---- 预处理 ----
    lines.append("【预处理】")
    lines.append("-" * 60)
    lines.append(_fmt("指标", "最优平移 (dx*, dy*)", f"({dx}, {dy})", "—"))
    if ncc_peak is not None:
        lines.append(_fmt("", "对齐后 NCC 峰值", f"{ncc_peak:.6f}", "—"))
    lines.append("")

    # ---- 统计误差 ----
    lines.append("【统计误差】")
    lines.append("-" * 60)
    lines.append(_fmt("指标类别", "指标名称", "计算结果", "评价等级"))
    lines.append("-" * 60)
    lines.append(_fmt("统计误差", "MSE", f'{metrics["mse"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "RMSE", f'{metrics["rmse"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（能量归一化）", f'{metrics["nrmse_energy"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（标准差归一化）", f'{metrics["nrmse_std"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（值域归一化）", f'{metrics["nrmse_range"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "PSNR (dB)", f'{metrics["psnr"]:.2f}', rates["psnr"]))
    lines.append(_fmt("统计误差", "MAE", f'{metrics["mae"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "MAPE (%)", f'{metrics["mape"]:.4f}', "—"))
    lines.append("")

    # ---- 图像质量 ----
    lines.append("【图像质量】")
    lines.append("-" * 60)
    lines.append(_fmt("指标类别", "指标名称", "计算结果", "评价等级"))
    lines.append("-" * 60)
    lines.append(_fmt("图像质量", "SSIM", f'{metrics["ssim"]:.4f}', rates["ssim"]))
    lines.append(_fmt("图像质量", "NCC", f'{metrics["ncc"]:.4f}', rates["ncc"]))
    lines.append(_fmt("图像质量", "rX（X方向剖面相关性）", f'{metrics["profile_x"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "rY（Y方向剖面相关性）", f'{metrics["profile_y"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "GC（梯度相关性）", f'{metrics["gradient_corr"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "rH（直方图相关性）", f'{metrics["histogram_corr"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "E_photo（实测图熵）", f'{metrics["entropy_photo"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "E_proj（重建图熵）", f'{metrics["entropy_proj"]:.4f}', "—"))
    lines.append("")

    lines.append("=" * 70)
    lines.append("评价完成")
    lines.append("=" * 70)

    return "\n".join(lines)


def _fmt(category: str, name: str, value: str, rating: str) -> str:
    """格式化一行报告"""
    return f"{category:<12} {name:<30} {value:<12} {rating:<10}"


def generate_report_md(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    ncc_peak: Optional[float] = None,
    scale_info: Optional[ScaleInfo] = None,
    img_photo: Optional[np.ndarray] = None,
    img_proj: Optional[np.ndarray] = None,
) -> str:
    """
    生成 Markdown 格式的评价报告（含表格）。
    """
    dx, dy = alignment
    lines = []
    lines.append("# 三维重建侧视图评价报告")
    lines.append("")

    # ---- 图像信息 ----
    lines.append("## 图像信息")
    lines.append("")
    if scale_info is not None:
        ph, pw = scale_info.photo_size
        jh, jw = scale_info.proj_size
        lines.append(f"| 项目 | 数值 |")
        lines.append(f"|------|------|")
        lines.append(f"| 照片原始尺寸 | {pw} × {ph} |")
        lines.append(f"| 投影原始尺寸 | {jw} × {jh} |")
        if scale_info.scaling_applied:
            strategy_map = {
                "to_photo": "以照片分辨率为基准（外接矩形等比）",
                "to_proj": "以投影分辨率为基准（外接矩形等比）",
                "to_unified": "统一中间尺寸（外接矩形等比）",
                "contour_area": "强度轮廓匹配（面积法加权LS）",
                "contour_dist": "强度轮廓匹配（距离法加权LS）",
                "contour_median": "强度轮廓匹配（距离法中位数）",
                "aniso_bbox": "各向异性缩放（外轮廓 bbox）",
                "aniso_core": "核各向异性缩放（核 bbox）",
                "none": "不缩放",
            }
            sf = scale_info.scale_factors
            lines.append(f"| 缩放策略 | {strategy_map.get(scale_info.strategy, scale_info.strategy)} |")
            lines.append(f"| 缩放因子 (h×w) | {sf.get('h', 1.0):.4f} × {sf.get('w', 1.0):.4f} |")
            lines.append(f"| 说明 | 投影经缩放后计算指标 |")
        else:
            lines.append(f"| 缩放 | 未缩放 |")
    else:
        if img_photo is not None:
            h, w = img_photo.shape
            lines.append(f"| 照片尺寸 | {w} × {h} |")
        if img_proj is not None:
            h, w = img_proj.shape
            lines.append(f"| 投影尺寸 | {w} × {h} |")
    rh, rw = (img_photo.shape if img_photo is not None else (0, 0))
    lines.append(f"| 评价时统一尺寸 | {rw} × {rh} |")
    lines.append("")

    # ---- 预处理 ----
    lines.append("## 预处理")
    lines.append("")
    lines.append("| 指标名称 | 计算结果 | 评价等级 |")
    lines.append("|---------|---------|---------|")
    lines.append(f"| 最优平移 (dx*, dy*) | ({dx}, {dy}) | — |")
    if ncc_peak is not None:
        lines.append(f"| 对齐后 NCC 峰值 | {ncc_peak:.6f} | — |")
    lines.append("")

    # ---- 统计误差 ----
    lines.append("## 统计误差")
    lines.append("")
    lines.append("| 指标名称 | 计算结果 | 评价等级 |")
    lines.append("|---------|---------|---------|")
    lines.append(f"| MSE | {metrics['mse']:.6f} | {rates.get('mse', '—')} |")
    lines.append(f"| RMSE | {metrics['rmse']:.6f} | {rates.get('rmse', '—')} |")
    lines.append(f"| NRMSE（能量归一化） | {metrics['nrmse_energy']:.6f} | {rates.get('nrmse_energy', '—')} |")
    lines.append(f"| NRMSE（标准差归一化） | {metrics['nrmse_std']:.6f} | {rates.get('nrmse_std', '—')} |")
    lines.append(f"| NRMSE（值域归一化） | {metrics['nrmse_range']:.6f} | {rates.get('nrmse_range', '—')} |")
    lines.append(f"| PSNR (dB) | {metrics['psnr']:.2f} | {rates.get('psnr', '—')} |")
    lines.append(f"| MAE | {metrics['mae']:.6f} | {rates.get('mae', '—')} |")
    lines.append(f"| MAPE (%) | {metrics['mape']:.4f} | {rates.get('mape', '—')} |")
    lines.append("")

    # ---- 图像质量 ----
    lines.append("## 图像质量")
    lines.append("")
    lines.append("| 指标名称 | 计算结果 | 评价等级 |")
    lines.append("|---------|---------|---------|")
    lines.append(f"| SSIM | {metrics['ssim']:.4f} | {rates.get('ssim', '—')} |")
    lines.append(f"| NCC | {metrics['ncc']:.4f} | {rates.get('ncc', '—')} |")
    lines.append(f"| rX（X方向剖面相关性） | {metrics['profile_x']:.4f} | {rates.get('profile_x', '—')} |")
    lines.append(f"| rY（Y方向剖面相关性） | {metrics['profile_y']:.4f} | {rates.get('profile_y', '—')} |")
    lines.append(f"| GC（梯度相关性） | {metrics['gradient_corr']:.4f} | {rates.get('gradient_corr', '—')} |")
    lines.append(f"| rH（直方图相关性） | {metrics['histogram_corr']:.4f} | {rates.get('histogram_corr', '—')} |")
    lines.append(f"| E_photo（实测图熵） | {metrics['entropy_photo']:.4f} | — |")
    lines.append(f"| E_proj（重建图熵） | {metrics['entropy_proj']:.4f} | — |")
    lines.append("")
    lines.append("---")
    lines.append("*评价完成*")

    return "\n".join(lines)


def save_report_md(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    filepath: str,
    ncc_peak: Optional[float] = None,
    scale_info: Optional[ScaleInfo] = None,
    img_photo: Optional[np.ndarray] = None,
    img_proj: Optional[np.ndarray] = None,
):
    """保存评价报告为 Markdown 文件"""
    text = generate_report_md(metrics, rates, alignment, ncc_peak, scale_info, img_photo, img_proj)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)


def save_report_csv(
    metrics: Dict[str, float],
    filepath: str,
    scale_info: Optional[ScaleInfo] = None,
):
    """保存指标摘要为 CSV 文件（含分辨率信息头部）"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        # 分辨率信息头部（以 # 注释行）
        if scale_info is not None:
            ph, pw = scale_info.photo_size
            jh, jw = scale_info.proj_size
            f.write(f"# 照片原始尺寸: {pw} × {ph}\n")
            f.write(f"# 投影原始尺寸: {jw} × {jh}\n")
            if scale_info.scaling_applied:
                sf = scale_info.scale_factors
                f.write(f"# 缩放策略: {scale_info.strategy}\n")
                f.write(f"# 缩放因子 (h×w): {sf.get('h', 1.0):.4f} × {sf.get('w', 1.0):.4f}\n")
                f.write(f"# 说明: 投影经缩放后计算指标\n")
            else:
                f.write(f"# 缩放: 未缩放\n")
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
