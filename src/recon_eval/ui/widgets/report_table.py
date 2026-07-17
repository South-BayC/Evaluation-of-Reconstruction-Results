"""评价报告表格控件"""
from typing import Dict, Tuple, Optional
from PyQt5.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor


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

        green = QColor("#27ae60")
        blue = QColor("#2980b9")
        orange = QColor("#e67e22")
        red = QColor("#e74c3c")

        rows = []

        rows.append(("预处理器", "最优平移 (dx*, dy*)", f"({dx}, {dy})", "—"))

        if ncc_peak is not None:
            rows.append(("预处理", "对齐后 NCC 峰值", f"{ncc_peak:.6f}", "—"))

        rows.extend([
            ("统计误差", "MSE", f'{metrics["mse"]:.6f}', rates.get("mse", "—")),
            ("统计误差", "RMSE", f'{metrics["rmse"]:.6f}', rates.get("rmse", "—")),
            ("统计误差", "NRMSE（能量归一化）", f'{metrics["nrmse_energy"]:.6f}', rates.get("nrmse_energy", "—")),
            ("统计误差", "NRMSE（标准差归一化）", f'{metrics["nrmse_std"]:.6f}', rates.get("nrmse_std", "—")),
            ("统计误差", "NRMSE（值域归一化）", f'{metrics["nrmse_range"]:.6f}', rates.get("nrmse_range", "—")),
            ("统计误差", "PSNR (dB)", f'{metrics["psnr"]:.2f}', rates.get("psnr", "—")),
            ("统计误差", "MAE", f'{metrics["mae"]:.6f}', rates.get("mae", "—")),
            ("统计误差", "MAPE (%)", f'{metrics["mape"]:.4f}', rates.get("mape", "—")),
        ])

        rows.extend([
            ("图像质量", "SSIM", f'{metrics["ssim"]:.4f}', rates.get("ssim", "—")),
            ("图像质量", "NCC", f'{metrics["ncc"]:.4f}', rates.get("ncc", "—")),
            ("图像质量", "rX（X方向剖面相关性）", f'{metrics["profile_x"]:.4f}', rates.get("profile_x", "—")),
            ("图像质量", "rY（Y方向剖面相关性）", f'{metrics["profile_y"]:.4f}', rates.get("profile_y", "—")),
            ("图像质量", "GC（梯度相关性）", f'{metrics["gradient_corr"]:.4f}', rates.get("gradient_corr", "—")),
            ("图像质量", "rH（直方图相关性）", f'{metrics["histogram_corr"]:.4f}', rates.get("histogram_corr", "—")),
            ("图像质量", "E_photo（实测图熵）", f'{metrics["entropy_photo"]:.4f}', "—"),
            ("图像质量", "E_proj（重建图熵）", f'{metrics["entropy_proj"]:.4f}', "—"),
        ])

        for cat, name, value, rating in rows:
            row_idx = self.rowCount()
            self.insertRow(row_idx)

            items = [
                QTableWidgetItem(cat),
                QTableWidgetItem(name),
                QTableWidgetItem(value),
                QTableWidgetItem(rating),
            ]

            color_map = {"优秀": green, "良好": blue, "一般": orange, "差": red}
            if rating in color_map:
                items[3].setForeground(color_map[rating])

            for j, item in enumerate(items):
                self.setItem(row_idx, j, item)
