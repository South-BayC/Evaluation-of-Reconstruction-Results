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
from recon_eval.core.report import save_report_md, save_report_csv
from recon_eval.core.preprocess import ScaleInfo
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
        self._scale_info: Optional[ScaleInfo] = None
        self._img_photo: Optional[np.ndarray] = None
        self._img_proj: Optional[np.ndarray] = None

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()

        self.report_table = ReportTable()
        self.tabs.addTab(self.report_table, "评价报告")

        viz_widget = QWidget()
        viz_layout = QVBoxLayout(viz_widget)

        self.viz_label = QLabel()
        self.viz_label.setAlignment(Qt.AlignCenter)
        self.viz_label.setText("选定投影后将显示可视化对比图")
        viz_layout.addWidget(self.viz_label, 1)

        btn_layout = QHBoxLayout()
        self.btn_diff = QPushButton("差异热力图")
        self.btn_diff.clicked.connect(lambda: self._show_viz("diff"))
        self.btn_profile = QPushButton("剖面图")
        self.btn_profile.clicked.connect(lambda: self._show_viz("profile"))
        self.btn_hist = QPushButton("直方图")
        self.btn_hist.clicked.connect(lambda: self._show_viz("hist"))
        self.btn_side = QPushButton("并排对比")
        self.btn_side.clicked.connect(lambda: self._show_viz("side"))
        self.btn_save_viz = QPushButton("保存图片")
        self.btn_save_viz.clicked.connect(self._save_current_viz)
        self.btn_save_viz.setEnabled(False)

        for btn in (self.btn_diff, self.btn_profile, self.btn_hist, self.btn_side, self.btn_save_viz):
            btn.setEnabled(False)
            btn_layout.addWidget(btn)
        viz_layout.addLayout(btn_layout)

        self.tabs.addTab(viz_widget, "可视化对比")
        layout.addWidget(self.tabs)

        export_layout = QHBoxLayout()
        self.btn_export_md = QPushButton("导出报告 (MD)")
        self.btn_export_md.clicked.connect(self._export_md)
        self.btn_export_csv = QPushButton("导出指标 (CSV)")
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_export_md.setEnabled(False)
        self.btn_export_csv.setEnabled(False)

        export_layout.addWidget(self.btn_export_md)
        export_layout.addWidget(self.btn_export_csv)
        export_layout.addStretch()
        layout.addLayout(export_layout)

        self._tmp_dir = tempfile.mkdtemp(prefix="recon_eval_viz_")
        self._current_viz_path = None

    def clean(self):
        """清空所有结果显示"""
        self._img_photo = None
        self._img_proj = None
        self._metrics = None
        self._rates = None
        self._alignment = None
        self._current_viz_path = None
        # 禁用按钮
        for btn in (self.btn_diff, self.btn_profile, self.btn_hist, self.btn_side, self.btn_save_viz):
            btn.setEnabled(False)
        self.btn_export_md.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        # 清空显示
        self.viz_label.clear()
        self.viz_label.setText("选定投影后将显示可视化对比图")
        self.report_table.setRowCount(0)

    def show_results(
        self,
        img_photo: np.ndarray,
        img_proj: np.ndarray,
        metrics: dict,
        rates: dict,
        alignment: tuple,
        scale_info: Optional[ScaleInfo] = None,
    ):
        """显示评价结果"""
        self._img_photo = img_photo
        self._img_proj = img_proj
        self._metrics = metrics
        self._rates = rates
        self._alignment = alignment
        self._scale_info = scale_info

        self.report_table.populate(metrics, rates, alignment, scale_info=self._scale_info)

        self._show_viz("side")

        for btn in (self.btn_diff, self.btn_profile, self.btn_hist, self.btn_side, self.btn_save_viz):
            btn.setEnabled(True)
        self.btn_export_md.setEnabled(True)
        self.btn_export_csv.setEnabled(True)

        self.tabs.setCurrentIndex(0)

    def _show_viz(self, viz_type: str):
        if self._img_photo is None or self._img_proj is None:
            return

        path = os.path.join(self._tmp_dir, f"{viz_type}.png")

        try:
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
        except Exception as e:
            print(f"可视化生成失败: {e}")

    def _export_md(self):
        if self._metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存评价报告", "evaluation_report.md",
            "Markdown 文件 (*.md)"
        )
        if path:
            save_report_md(
                self._metrics, self._rates, self._alignment, path,
                scale_info=self._scale_info,
                img_photo=self._img_photo,
                img_proj=self._img_proj,
            )
            QMessageBox.information(self, "导出成功", f"报告已保存至:\n{path}")

    def _export_csv(self):
        if self._metrics is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存指标摘要", "metrics_summary.csv",
            "CSV 文件 (*.csv)"
        )
        if path:
            save_report_csv(self._metrics, path, scale_info=self._scale_info)
            QMessageBox.information(self, "导出成功", f"指标已保存至:\n{path}")

    def _save_current_viz(self):
        """保存当前显示的可视化图片"""
        if self._current_viz_path is None or not os.path.exists(self._current_viz_path):
            QMessageBox.warning(self, "提示", "当前无可保存的对比图")
            return
        default_name = os.path.basename(self._current_viz_path)
        path, _ = QFileDialog.getSaveFileName(
            self, "保存对比图", default_name,
            "PNG 图片 (*.png);;JPEG 图片 (*.jpg *.jpeg);;所有文件 (*.*)"
        )
        if path:
            try:
                import shutil
                shutil.copy2(self._current_viz_path, path)
                QMessageBox.information(self, "保存成功", f"对比图已保存至:\n{path}")
            except Exception as e:
                QMessageBox.critical(self, "保存失败", f"无法保存图片:\n{e}")
