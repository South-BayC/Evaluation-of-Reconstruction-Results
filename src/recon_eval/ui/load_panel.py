"""加载面板——选择 PLY 点云和实测照片"""
import os
from typing import Optional
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QDoubleSpinBox, QGroupBox, QFormLayout,
    QProgressBar, QVBoxLayout, QComboBox,
)
from PyQt5.QtCore import pyqtSignal, pyqtSlot, Qt, QThread, QObject, QTimer


class ProjectionWorker(QObject):
    """后台工作线程：加载点云 + 生成多视角投影，不阻塞 UI"""

    progress = pyqtSignal(int, str)       # (百分比, 状态文字)
    finished = pyqtSignal(object, object, object, object)  # (photo, projections, points, intensities)
    error = pyqtSignal(str)               # 错误信息

    def __init__(self, ply_path: str, photo_path: str, custom_angle: float, custom_axis: str = "y"):
        super().__init__()
        self._ply_path = ply_path
        self._photo_path = photo_path
        self._custom_angle = custom_angle
        self._custom_axis = custom_axis

    @pyqtSlot()
    def run(self):
        try:
            from PIL import Image
            from recon_eval.utils.ply_io import load_ply
            from recon_eval.core.projection import project_points

            # 1. 加载照片
            self.progress.emit(5, "加载照片...")
            photo = np.array(Image.open(self._photo_path).convert("L"))

            # 2. 加载点云
            self.progress.emit(15, "加载点云文件...")
            points, intensities = load_ply(self._ply_path)

            # 3. 计算统一缩放比例：确保不同视角中同一物理尺寸映射到相同像素数
            #    基准 = 照片中等离子体的实际内容尺寸（而非整个画布），
            #    否则投影等离子体会被等比放大到充满画布，与实测尺寸不符。
            from recon_eval.core.preprocess import _detect_content_bbox
            image_size = photo.shape
            x_range = points[:, 0].max() - points[:, 0].min()
            y_range = points[:, 1].max() - points[:, 1].min()
            z_range = points[:, 2].max() - points[:, 2].min()
            max_extent = max(x_range, y_range, z_range)

            # 检测照片中等离子体的内容外接矩形，以其尺寸为投影缩放基准
            pr_min, pr_max, pc_min, pc_max = _detect_content_bbox(photo)
            photo_content_w = pc_max - pc_min + 1
            photo_content_h = pr_max - pr_min + 1
            canvas_max = max(photo_content_w, photo_content_h)
            reference_scale = (canvas_max - 1) / max_extent if max_extent > 0 else 1.0

            projections = {}
            total_tasks = 4

            for idx, (key, angle) in enumerate([
                ("side", "side"),
                ("front", "front"),
                ("top", "top"),
            ]):
                pct = 20 + int((idx + 1) / total_tasks * 70)
                self.progress.emit(pct, f"生成 {key} 视图投影...")
                projections[key] = project_points(
                    points, intensities, angle, image_size,
                    reference_scale=reference_scale,
                )

            # 4. 自定义视角（始终生成，0/360 度时内容与 front 相同但保留卡片）
            self.progress.emit(85, f"生成自定义视角投影 (绕{self._custom_axis}轴)...")
            projections["custom"] = project_points(
                points, intensities, "custom", image_size,
                custom_angle=self._custom_angle,
                custom_axis=self._custom_axis,
                reference_scale=reference_scale,
            )

            self.progress.emit(100, "投影完成")
            self.finished.emit(photo, projections, points, intensities)

        except Exception as e:
            self.error.emit(str(e))


class LoadPanel(QGroupBox):
    """加载面板：选择 PLY 文件、照片文件，自定义视角角度"""

    projectionsReady = pyqtSignal(object, object, object, object)
    cleanRequested = pyqtSignal()
    # signals: (photo_array, projections_dict, points, intensities)

    def __init__(self, parent=None):
        super().__init__("数据加载", parent)
        self._ply_path: Optional[str] = None
        self._photo_path: Optional[str] = None
        self._worker: Optional[ProjectionWorker] = None
        self._thread: Optional[QThread] = None
        self._restore_timer: Optional[QTimer] = None
        self._init_ui()

    def _init_ui(self):
        main_layout = QVBoxLayout(self)

        form_layout = QFormLayout()

        ply_layout = QHBoxLayout()
        self.ply_label = QLabel("未选择")
        btn_ply = QPushButton("浏览 PLY...")
        btn_ply.clicked.connect(self._browse_ply)
        ply_layout.addWidget(self.ply_label, 1)
        ply_layout.addWidget(btn_ply)
        form_layout.addRow("点云文件:", ply_layout)

        photo_layout = QHBoxLayout()
        self.photo_label = QLabel("未选择")
        btn_photo = QPushButton("浏览图片...")
        btn_photo.clicked.connect(self._browse_photo)
        photo_layout.addWidget(self.photo_label, 1)
        photo_layout.addWidget(btn_photo)
        form_layout.addRow("实测照片:", photo_layout)

        angle_layout = QHBoxLayout()
        self.axis_combo = QComboBox()
        self.axis_combo.addItem("绕 Y 轴", "y")
        self.axis_combo.addItem("绕 X 轴", "x")
        self.axis_combo.addItem("绕 Z 轴", "z")
        self.axis_combo.setToolTip("自定义视角的旋转轴：点云绕该轴旋转指定角度后再投影")
        angle_layout.addWidget(self.axis_combo)

        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(0, 360)
        self.angle_spin.setValue(45)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setSingleStep(15)
        angle_layout.addWidget(self.angle_spin)

        self.btn_generate = QPushButton("生成投影")
        self.btn_generate.setEnabled(False)
        self.btn_generate.clicked.connect(self._generate_projections)
        angle_layout.addWidget(self.btn_generate)
        form_layout.addRow("自定义视角:", angle_layout)

        main_layout.addLayout(form_layout)

        # 清理按钮
        clean_layout = QHBoxLayout()
        self.btn_clean = QPushButton("🗑 清理")
        self.btn_clean.clicked.connect(self._do_clean)
        self.btn_clean.setToolTip("清理投影与评估结果，保留已上传的点云和照片（更换文件请重新浏览选择）")
        clean_layout.addStretch()
        clean_layout.addWidget(self.btn_clean)
        main_layout.addLayout(clean_layout)

        # 进度条 + 状态文字
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setVisible(False)
        main_layout.addWidget(self.status_label)

    def _browse_ply(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 PLY 点云文件", "", "PLY 文件 (*.ply)"
        )
        if path:
            self._ply_path = path
            self.ply_label.setText(os.path.basename(path))
            self._check_ready()

    def _browse_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择实测照片", "", "图片文件 (*.png *.jpg *.bmp)"
        )
        if path:
            self._photo_path = path
            self.photo_label.setText(os.path.basename(path))
            self._check_ready()

    def _check_ready(self):
        self.btn_generate.setEnabled(
            self._ply_path is not None and self._photo_path is not None
        )

    def _generate_projections(self):
        # 先清理上一轮状态（线程、定时器、UI）
        self._clean_panel()

        self.btn_generate.setEnabled(False)
        self.btn_generate.setText("计算中...")
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_label.setText("准备中...")
        self.status_label.setVisible(True)

        self._thread = QThread(self)
        self._worker = ProjectionWorker(
            self._ply_path, self._photo_path,
            self.angle_spin.value(), self.axis_combo.currentData()
        )
        self._worker.moveToThread(self._thread)

        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._thread.started.connect(self._worker.run)
        self._thread.finished.connect(self._cleanup_thread)

        self._thread.start()

    @pyqtSlot(int, str)
    def _on_progress(self, pct: int, text: str):
        self.progress_bar.setValue(pct)
        self.status_label.setText(text)

    @pyqtSlot(object, object, object, object)
    def _on_finished(self, photo, projections, points, intensities):
        self.progress_bar.setValue(100)
        self.status_label.setText("投影完成")
        self.projectionsReady.emit(photo, projections, points, intensities)
        # 延时恢复按钮，让用户看到"投影完成"
        self._restore_timer = QTimer(self)
        self._restore_timer.setSingleShot(True)
        self._restore_timer.timeout.connect(self._restore_button)
        self._restore_timer.start(800)

    @pyqtSlot(str)
    def _on_error(self, msg: str):
        self.status_label.setText(f"出错: {msg}")
        self.progress_bar.setVisible(False)
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.critical(self, "投影失败", f"生成投影时出错:\n{msg}")
        self._restore_button()

    def _restore_button(self):
        self.progress_bar.setVisible(False)
        self.status_label.setVisible(False)
        self.btn_generate.setEnabled(True)
        self.btn_generate.setText("生成投影")

    def _cleanup_thread(self):
        if self._thread is not None:
            if self._thread.isRunning():
                self._thread.quit()
                self._thread.wait(2000)
            self._thread.deleteLater()
            self._thread = None
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def _clean_panel(self):
        """内部清理：停定时器、关线程、重置进度（保留文件路径）"""
        if self._restore_timer is not None:
            self._restore_timer.stop()
            self._restore_timer = None
        self._cleanup_thread()
        self.progress_bar.setVisible(False)
        self.status_label.setVisible(False)

    def _do_clean(self):
        """清理投影/评估结果：停止线程、重置进度，保留已上传的点云与照片。

        如需更换文件，通过"浏览 PLY..."/"浏览图片..."重新选择即可。
        """
        self._clean_panel()
        self._restore_button()
        # 保留 _ply_path / _photo_path 及标签显示，避免重复上传
        self.btn_generate.setEnabled(
            self._ply_path is not None and self._photo_path is not None
        )
        main_win = self.window()
        if hasattr(main_win, 'statusBar'):
            main_win.statusBar().showMessage("已清理 — 文件保留，可重新生成投影")
        self.cleanRequested.emit()
