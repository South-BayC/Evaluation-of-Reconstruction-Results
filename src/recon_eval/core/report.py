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
    """
    dx, dy = alignment
    lines = []
    lines.append("=" * 70)
    lines.append("          三维重建侧视图评价报告")
    lines.append("=" * 70)
    lines.append("")

    lines.append(f"{'指标类别':<12} {'指标名称':<24} {'计算结果':<12} {'评价等级':<10}")
    lines.append("-" * 60)

    # 预处理
    lines.append(_fmt("预处理器", "最优平移 (dx*, dy*)", f"({dx}, {dy})", "—"))
    if ncc_peak is not None:
        lines.append(_fmt("预处理", "对齐后 NCC 峰值", f"{ncc_peak:.6f}", "—"))

    # 统计误差
    lines.append(_fmt("统计误差", "MSE", f'{metrics["mse"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "RMSE", f'{metrics["rmse"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（能量归一化）", f'{metrics["nrmse_energy"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（标准差归一化）", f'{metrics["nrmse_std"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "NRMSE（值域归一化）", f'{metrics["nrmse_range"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "PSNR (dB)", f'{metrics["psnr"]:.2f}', rates["psnr"]))
    lines.append(_fmt("统计误差", "MAE", f'{metrics["mae"]:.6f}', "—"))
    lines.append(_fmt("统计误差", "MAPE (%)", f'{metrics["mape"]:.4f}', "—"))

    # 图像质量
    lines.append(_fmt("图像质量", "SSIM", f'{metrics["ssim"]:.4f}', rates["ssim"]))
    lines.append(_fmt("图像质量", "NCC", f'{metrics["ncc"]:.4f}', rates["ncc"]))
    lines.append(_fmt("图像质量", "rX（X方向剖面相关性）", f'{metrics["profile_x"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "rY（Y方向剖面相关性）", f'{metrics["profile_y"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "GC（梯度相关性）", f'{metrics["gradient_corr"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "rH（直方图相关性）", f'{metrics["histogram_corr"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "E_photo（实测图熵）", f'{metrics["entropy_photo"]:.4f}', "—"))
    lines.append(_fmt("图像质量", "E_proj（重建图熵）", f'{metrics["entropy_proj"]:.4f}', "—"))

    lines.append("-" * 60)
    lines.append("")
    lines.append("=" * 70)
    lines.append("评价完成")
    lines.append("=" * 70)

    return "\n".join(lines)


def _fmt(category: str, name: str, value: str, rating: str) -> str:
    """格式化一行报告"""
    return f"{category:<12} {name:<24} {value:<12} {rating:<10}"


def generate_report_md(
    metrics: Dict[str, float],
    rates: Dict[str, str],
    alignment: Tuple[int, int],
    ncc_peak: Optional[float] = None,
) -> str:
    """
    生成 Markdown 格式的评价报告（含表格）。
    """
    dx, dy = alignment
    lines = []
    lines.append("# 三维重建侧视图评价报告")
    lines.append("")
    lines.append("## 预处理器")
    lines.append("")
    lines.append(f"| 指标名称 | 计算结果 | 评价等级 |")
    lines.append(f"|---------|---------|---------|")
    lines.append(f"| 最优平移 (dx*, dy*) | ({dx}, {dy}) | — |")
    if ncc_peak is not None:
        lines.append(f"| 对齐后 NCC 峰值 | {ncc_peak:.6f} | — |")
    lines.append("")
    lines.append("## 统计误差")
    lines.append("")
    lines.append(f"| 指标名称 | 计算结果 | 评价等级 |")
    lines.append(f"|---------|---------|---------|")
    lines.append(f"| MSE | {metrics['mse']:.6f} | {rates.get('mse', '—')} |")
    lines.append(f"| RMSE | {metrics['rmse']:.6f} | {rates.get('rmse', '—')} |")
    lines.append(f"| NRMSE（能量归一化） | {metrics['nrmse_energy']:.6f} | {rates.get('nrmse_energy', '—')} |")
    lines.append(f"| NRMSE（标准差归一化） | {metrics['nrmse_std']:.6f} | {rates.get('nrmse_std', '—')} |")
    lines.append(f"| NRMSE（值域归一化） | {metrics['nrmse_range']:.6f} | {rates.get('nrmse_range', '—')} |")
    lines.append(f"| PSNR (dB) | {metrics['psnr']:.2f} | {rates.get('psnr', '—')} |")
    lines.append(f"| MAE | {metrics['mae']:.6f} | {rates.get('mae', '—')} |")
    lines.append(f"| MAPE (%) | {metrics['mape']:.4f} | {rates.get('mape', '—')} |")
    lines.append("")
    lines.append("## 图像质量")
    lines.append("")
    lines.append(f"| 指标名称 | 计算结果 | 评价等级 |")
    lines.append(f"|---------|---------|---------|")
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
):
    """保存评价报告为 Markdown 文件"""
    text = generate_report_md(metrics, rates, alignment, ncc_peak)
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
