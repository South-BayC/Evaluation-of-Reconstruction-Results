"""投影预览与调整面板——核心交互区"""
from typing import Dict, Optional, Tuple
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QScrollArea, QGridLayout,
    QGroupBox, QMessageBox, QDialog, QRadioButton, QPushButton,
    QButtonGroup, QVBoxLayout as QVBoxLayoutDlg,
)
from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QImage
from recon_eval.ui.widgets.projection_cell import ProjectionCell
from recon_eval.core.preprocess import align_images, ScaleInfo, _detect_content_bbox
from recon_eval.core.metrics import compute_all_metrics, evaluate_all_rates


def _show_resolution_dialog(
    parent,
    photo_size: Tuple[int, int],
    proj_size: Tuple[int, int],
    photo_content_size: Tuple[int, int],
    proj_content_size: Tuple[int, int],
) -> Optional[str]:
    """显示分辨率确认对话框，让用户选择缩放策略。

    Returns:
        选择的策略名称，或 None（用户取消）
    """
    pw, ph = photo_size
    jw, jh = proj_size
    pch, pcw = photo_content_size
    jch, jcw = proj_content_size

    dialog = QDialog(parent)
    dialog.setWindowTitle("分辨率确认")
    dialog.setMinimumWidth(480)

    layout = QVBoxLayoutDlg(dialog)

    info = QLabel(
        f"<b>照片</b><br>"
        f"&emsp;全图: {pw} × {ph} &nbsp;|&nbsp; 内容区域: {pcw} × {pch}<br><br>"
        f"<b>投影</b><br>"
        f"&emsp;全图: {jw} × {jh} &nbsp;|&nbsp; 内容区域: {jcw} × {jch}<br><br>"
        f"两图内容尺寸不一致，请选择缩放策略："
    )
    info.setWordWrap(True)
    layout.addWidget(info)

    group = QButtonGroup(dialog)

    # 推荐：强度轮廓匹配（面积法加权LS，统一等比缩放）
    rb_contour_area = QRadioButton(
        "强度轮廓匹配（面积法加权LS）——推荐，依据等离子体各强度轮廓尺寸统一缩放"
    )
    rb_contour_area.setChecked(True)
    group.addButton(rb_contour_area, 1)
    layout.addWidget(rb_contour_area)

    rb_contour_dist = QRadioButton("强度轮廓匹配（距离法加权LS）")
    group.addButton(rb_contour_dist, 2)
    layout.addWidget(rb_contour_dist)

    rb_contour_median = QRadioButton("强度轮廓匹配（距离法中位数）")
    group.addButton(rb_contour_median, 3)
    layout.addWidget(rb_contour_median)

    rb_photo = QRadioButton("以照片分辨率为基准（缩放投影匹配照片，外接矩形）")
    group.addButton(rb_photo, 4)
    layout.addWidget(rb_photo)

    rb_proj = QRadioButton("以投影分辨率为基准（缩放照片匹配投影）")
    group.addButton(rb_proj, 5)
    layout.addWidget(rb_proj)

    rb_mid = QRadioButton("统一中间尺寸（两者同时缩放）")
    group.addButton(rb_mid, 6)
    layout.addWidget(rb_mid)

    rb_aniso = QRadioButton("各向异性缩放（外轮廓 bbox 独立缩放 h/w，可能变形）")
    group.addButton(rb_aniso, 7)
    layout.addWidget(rb_aniso)

    rb_aniso_core = QRadioButton("核各向异性缩放（核 bbox 独立缩放 h/w，IoU 最高，可能变形）")
    group.addButton(rb_aniso_core, 8)
    layout.addWidget(rb_aniso_core)

    rb_none = QRadioButton("不缩放（仅统一画布，保持原尺寸）")
    group.addButton(rb_none, 9)
    layout.addWidget(rb_none)

    layout.addSpacing(12)

    btn_layout = QHBoxLayout()
    btn_cancel = QPushButton("取消")
    btn_ok = QPushButton("确认")
    btn_layout.addStretch()
    btn_layout.addWidget(btn_cancel)
    btn_layout.addWidget(btn_ok)
    layout.addLayout(btn_layout)

    btn_cancel.clicked.connect(dialog.reject)
    btn_ok.clicked.connect(dialog.accept)

    if dialog.exec() != QDialog.Accepted:
        return None

    mapping = {
        1: "contour_area",
        2: "contour_dist",
        3: "contour_median",
        4: "to_photo",
        5: "to_proj",
        6: "to_unified",
        7: "aniso_bbox",
        8: "aniso_core",
        9: "none",
    }
    return mapping.get(group.checkedId(), "contour_area")


class PreviewPanel(QGroupBox):
    """预览面板：显示实测照片 + 所有视角投影 + 选定评价"""

    evaluationReady = pyqtSignal(object, object, dict, dict, tuple, object)
    # signals: (img_photo, img_proj, metrics, rates, (dx, dy), scale_info)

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
            # 基准 = 照片中等离子体的内容尺寸，而非画布，保证投影与实测尺寸匹配
            xr = self._points[:, 0].max() - self._points[:, 0].min()
            yr = self._points[:, 1].max() - self._points[:, 1].min()
            zr = self._points[:, 2].max() - self._points[:, 2].min()
            max_extent = max(xr, yr, zr)
            if self._photo is not None:
                pr_min, pr_max, pc_min, pc_max = _detect_content_bbox(self._photo)
                content_w = pc_max - pc_min + 1
                content_h = pr_max - pr_min + 1
                canvas_max = max(content_w, content_h)
            else:
                canvas_max = max(width, height)
            reference_scale = (canvas_max - 1) / max_extent if max_extent > 0 else 1.0

            # 获取自定义视角角度与旋转轴
            custom_angle = None
            custom_axis = "y"
            if view_name == "custom":
                from PyQt5.QtWidgets import QApplication
                for w in QApplication.topLevelWidgets():
                    if hasattr(w, 'load_panel'):
                        custom_angle = w.load_panel.angle_spin.value()
                        custom_axis = w.load_panel.axis_combo.currentData()
                        break

            new_proj = project_points(
                self._points, self._intensities,
                view_angle=view_name,
                image_size=image_size,
                custom_angle=custom_angle,
                custom_axis=custom_axis,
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

                # --- 分辨率检查 + 用户确认对话框 ---
                # 默认采用强度轮廓匹配（面积法加权LS，依据等离子体轮廓尺寸统一缩放）
                scale_strategy = "contour_area"
                # 检测两图内容区域尺寸差异是否显著
                pr_min, pr_max, pc_min, pc_max = _detect_content_bbox(photo)
                jr_min, jr_max, jc_min, jc_max = _detect_content_bbox(proj)
                photo_content_h = pr_max - pr_min + 1
                photo_content_w = pc_max - pc_min + 1
                proj_content_h = jr_max - jr_min + 1
                proj_content_w = jc_max - jc_min + 1
                content_ratio_h = max(photo_content_h, proj_content_h) / max(1, min(photo_content_h, proj_content_h))
                content_ratio_w = max(photo_content_w, proj_content_w) / max(1, min(photo_content_w, proj_content_w))
                needs_scaling = content_ratio_h > 1.05 or content_ratio_w > 1.05

                if needs_scaling:
                    chosen = _show_resolution_dialog(
                        self,
                        photo_size=(photo.shape[1], photo.shape[0]),
                        proj_size=(proj.shape[1], proj.shape[0]),
                        photo_content_size=(photo_content_w, photo_content_h),
                        proj_content_size=(proj_content_w, proj_content_h),
                    )
                    if chosen is None:
                        return  # 用户取消评价
                    scale_strategy = chosen

                norm_photo, aligned_proj, (dx, dy), scale_info = align_images(
                    photo, proj, "minmax", scale_strategy=scale_strategy
                )

                metrics = compute_all_metrics(norm_photo, aligned_proj)
                rates = evaluate_all_rates(metrics)

                self.evaluationReady.emit(
                    norm_photo, aligned_proj, metrics, rates, (dx, dy), scale_info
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
