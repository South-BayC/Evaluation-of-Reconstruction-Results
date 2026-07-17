"""投影预览与调整面板——核心交互区"""
from typing import Dict, Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QScrollArea, QGridLayout,
    QGroupBox, QMessageBox,
)
from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QImage
from recon_eval.ui.widgets.projection_cell import ProjectionCell
from recon_eval.core.preprocess import align_images
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates


class PreviewPanel(QGroupBox):
    """预览面板：显示实测照片 + 所有视角投影 + 选定评价"""

    evaluationReady = pyqtSignal(object, object, dict, dict, tuple)
    # signals: (img_photo, img_proj, metrics, rates, (dx, dy))

    def __init__(self, parent=None):
        super().__init__("投影预览与调整", parent)
        self._photo: Optional[np.ndarray] = None
        self._projections: Dict[str, np.ndarray] = {}
        self._cells: Dict[str, ProjectionCell] = {}
        self._points: Optional[np.ndarray] = None
        self._intensities: Optional[np.ndarray] = None
        self._photo_display_cache = None  # 保持 QImage 引用的 numpy 数组存活
        self._init_ui()

    def _init_ui(self):
        layout = QHBoxLayout(self)

        photo_group = QGroupBox("实测照片（参考）")
        photo_layout = QVBoxLayout(photo_group)
        self.photo_label = QLabel()
        self.photo_label.setAlignment(Qt.AlignCenter)
        self.photo_label.setMinimumSize(220, 260)
        photo_layout.addWidget(self.photo_label)
        self._photo_size_label = QLabel()
        self._photo_size_label.setAlignment(Qt.AlignCenter)
        self._photo_size_label.setStyleSheet("color: #666; font-size: 11px;")
        photo_layout.addWidget(self._photo_size_label)
        layout.addWidget(photo_group)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.grid_layout = QGridLayout(scroll_widget)
        self.grid_layout.setSpacing(8)
        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll, 1)

    def clean(self):
        """清空所有数据与显示"""
        self._photo = None
        self._projections = {}
        self._points = None
        self._intensities = None
        self._cells = {}
        self._photo_display_cache = None
        # 清空照片显示
        self.photo_label.clear()
        self.photo_label.setText("未加载")
        self._photo_size_label.setText("")
        # 清空投影网格
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                try:
                    item.widget().selected.disconnect()
                except TypeError:
                    pass
                try:
                    item.widget().reproject_requested.disconnect()
                except TypeError:
                    pass
                item.widget().deleteLater()

    def load_projections(
        self,
        photo: np.ndarray,
        projections: dict,
        points: Optional[np.ndarray] = None,
        intensities: Optional[np.ndarray] = None,
    ):
        """加载投影数据到面板，同时缓存点云用于后续重投影"""
        try:
            self._photo = photo
            self._projections = projections
            self._points = points
            self._intensities = intensities
            self._cells = {}

            self._display_photo(photo)

            # 清除旧单元格（先断开连接再删除）
            while self.grid_layout.count():
                item = self.grid_layout.takeAt(0)
                if item.widget():
                    # 断开所有信号连接
                    try:
                        item.widget().selected.disconnect()
                    except TypeError:
                        pass
                    try:
                        item.widget().reproject_requested.disconnect()
                    except TypeError:
                        pass
                    item.widget().deleteLater()

            view_keys = list(projections.keys())
            for idx, key in enumerate(view_keys):
                cell = ProjectionCell(key, projections[key])
                cell.selected.connect(self._on_projection_selected)
                cell.reproject_requested.connect(self._on_reproject_requested)
                self._cells[key] = cell
                row = idx // 2
                col = idx % 2
                self.grid_layout.addWidget(cell, row, col)
        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"加载投影时出错:\n{str(e)}")

    def _display_photo(self, photo: np.ndarray):
        img = photo.astype(np.float64)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        self._photo_display_cache = img_uint8  # 保持内存活跃，防止 QImage 野指针

        h, w = img_uint8.shape
        self._photo_size_label.setText(f"尺寸: {w} × {h}")
        qimg = QImage(img_uint8.data, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(200, 240, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.photo_label.setPixmap(scaled)

    def _on_reproject_requested(self, view_name: str, width: int, height: int):
        """从点云重新投影到指定尺寸，更新对应单元格"""
        if self._points is None or self._intensities is None:
            QMessageBox.warning(self, "无法重投影", "点云数据未缓存")
            return
        if view_name not in self._cells:
            return
        try:
            from recon_eval.core.projection import project_points
            cell = self._cells[view_name]
            image_size = (height, width)

            # 计算统一缩放比例（与初始投影一致）
            xr = self._points[:, 0].max() - self._points[:, 0].min()
            yr = self._points[:, 1].max() - self._points[:, 1].min()
            zr = self._points[:, 2].max() - self._points[:, 2].min()
            max_extent = max(xr, yr, zr)
            canvas_max = max(width, height)
            reference_scale = (canvas_max - 1) / max_extent if max_extent > 0 else 1.0

            # 获取自定义视角角度
            custom_angle = None
            if view_name == "custom":
                from PyQt5.QtWidgets import QApplication
                for w in QApplication.topLevelWidgets():
                    if hasattr(w, 'load_panel'):
                        custom_angle = w.load_panel.angle_spin.value()
                        break

            new_proj = project_points(
                self._points, self._intensities,
                view_angle=view_name,
                image_size=image_size,
                custom_angle=custom_angle,
                reference_scale=reference_scale,
            )
            cell.update_image(new_proj)
        except Exception as e:
            QMessageBox.warning(self, "重投影失败", f"{e}")

    def _on_projection_selected(self, view_name: str, image: np.ndarray):
        for name, cell in self._cells.items():
            if name != view_name and cell.is_selected:
                cell.btn_select.setChecked(False)
                cell._is_selected = False
                cell.setStyleSheet("")
                cell.btn_select.setText("✅ 选定评价")

        if self._photo is not None:
            try:
                photo = self._photo.astype(np.float64)
                proj = image.astype(np.float64)

                # 尺寸不匹配时，旋转照片到投影的相同方向，避免内容变形
                if proj.shape != photo.shape:
                    if proj.shape[0] == photo.shape[1] and proj.shape[1] == photo.shape[0]:
                        photo = np.rot90(photo)
                    else:
                        raise ValueError(
                            f"投影尺寸 {proj.shape} 与照片尺寸 {photo.shape} 不兼容"
                        )

                norm_photo, aligned_proj, (dx, dy) = align_images(
                    photo, proj, "minmax"
                )

                metrics = compute_all_metrics(norm_photo, aligned_proj)
                rates = evaluate_all_rates(metrics)

                self.evaluationReady.emit(
                    norm_photo, aligned_proj, metrics, rates, (dx, dy)
                )

                main_win = self.window()
                if hasattr(main_win, 'statusBar'):
                    main_win.statusBar().showMessage(
                        f"选定视角: {view_name} | "
                        f"PSNR: {metrics['psnr']:.2f}dB | "
                        f"SSIM: {metrics['ssim']:.4f} | "
                        f"NCC: {metrics['ncc']:.4f}"
                    )

            except Exception as e:
                QMessageBox.warning(self, "评价失败", f"计算指标时出错:\n{str(e)}")
