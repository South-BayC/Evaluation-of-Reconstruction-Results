"""单个投影控件的显示与调整"""
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSpinBox, QFileDialog, QMessageBox, QFrame,
)
from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QPixmap, QImage
from recon_eval.core.projection import rotate_projection, flip_projection


class ProjectionCell(QFrame):
    """单个投影卡片：显示图像 + 旋转/镜像控制 + 选定按钮 + 可调尺寸重投影"""

    selected = pyqtSignal(str, np.ndarray)
    reproject_requested = pyqtSignal(str, int, int)
    # signals: (view_name, width, height)

    def __init__(self, view_name: str, image: np.ndarray, parent=None):
        super().__init__(parent)
        self._view_name = view_name
        self._image = image.copy()
        self._is_selected = False
        self._display_cache = None  # 保持 QImage 引用的 numpy 数组存活

        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(240, 320)
        self._init_ui()
        self._update_display()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        name_map = {
            "side": "侧视图", "front": "正视图",
            "top": "俯视图", "custom": "自定义",
        }
        title = name_map.get(self._view_name, self._view_name)
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self.title_label)

        # 尺寸输入 + 重投影按钮
        size_layout = QHBoxLayout()
        size_layout.setSpacing(4)
        self._width_spin = QSpinBox()
        self._width_spin.setRange(100, 2000)
        self._width_spin.setValue(self._image.shape[1])
        self._width_spin.setFixedWidth(60)
        size_layout.addWidget(QLabel("W:"))
        size_layout.addWidget(self._width_spin)
        size_layout.addWidget(QLabel("×"))
        self._height_spin = QSpinBox()
        self._height_spin.setRange(100, 2000)
        self._height_spin.setValue(self._image.shape[0])
        self._height_spin.setFixedWidth(60)
        size_layout.addWidget(QLabel("H:"))
        size_layout.addWidget(self._height_spin)
        self.btn_reproject = QPushButton("🔄 重投影")
        self.btn_reproject.setFixedWidth(68)
        self.btn_reproject.clicked.connect(self._on_reproject)
        size_layout.addWidget(self.btn_reproject)
        layout.addLayout(size_layout)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(200, 180)
        layout.addWidget(self.image_label, 1)

        btn_layout = QHBoxLayout()
        self.btn_rot_ccw = QPushButton("↺ -90°")
        self.btn_rot_ccw.clicked.connect(lambda: self._rotate(90))
        self.btn_rot_cw = QPushButton("↻ +90°")
        self.btn_rot_cw.clicked.connect(lambda: self._rotate(270))
        self.btn_flip_h = QPushButton("↔")
        self.btn_flip_h.clicked.connect(lambda: self._flip("horizontal"))
        self.btn_flip_v = QPushButton("↕")
        self.btn_flip_v.clicked.connect(lambda: self._flip("vertical"))

        for btn in (self.btn_rot_ccw, self.btn_rot_cw, self.btn_flip_h, self.btn_flip_v):
            btn.setFixedWidth(48)
            btn_layout.addWidget(btn)
        layout.addLayout(btn_layout)

        self.btn_save = QPushButton("💾 保存图片")
        self.btn_save.clicked.connect(self._save_image)
        layout.addWidget(self.btn_save)

        self.btn_select = QPushButton("✅ 选定评价")
        self.btn_select.setCheckable(True)
        self.btn_select.clicked.connect(self._on_select)
        layout.addWidget(self.btn_select)

    def _update_display(self):
        img = self._image.copy()
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        self._display_cache = img_uint8  # 保持内存活跃，防止 QImage 野指针

        h, w = img_uint8.shape
        qimg = QImage(img_uint8.data, w, h, w, QImage.Format_Grayscale8)
        pixmap = QPixmap.fromImage(qimg)

        scaled = pixmap.scaled(
            220, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)

    def _rotate(self, delta: int):
        """将当前图像旋转 90° 步进（直接操作已有像素，不重新投影）"""
        self._image = rotate_projection(self._image, delta)
        self._update_display()

    def _on_reproject(self):
        """发射重投影信号，由父面板从点云重新投影"""
        w = self._width_spin.value()
        h = self._height_spin.value()
        self.reproject_requested.emit(self._view_name, w, h)

    def update_image(self, new_image: np.ndarray):
        """用重投影结果替换当前图像"""
        self._image = new_image.copy()
        self._update_display()

    def _flip(self, direction: str):
        self._image = flip_projection(self._image, direction)
        self._update_display()

    def _save_image(self):
        """保存当前投影图片到文件"""
        default_name = f"{self._view_name}_projection.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "保存投影图片", default_name,
            "PNG 图片 (*.png);;JPEG 图片 (*.jpg *.jpeg);;所有文件 (*.*)"
        )
        if not path:
            return
        try:
            img = self._image.copy()
            if img.max() > img.min():
                img = (img - img.min()) / (img.max() - img.min())
            img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(img_uint8).save(path)
            QMessageBox.information(self, "保存成功", f"投影图片已保存至:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"无法保存图片:\n{e}")

    def _on_select(self, checked: bool):
        self._is_selected = checked
        if checked:
            self.setStyleSheet("ProjectionCell { border: 2px solid green; }")
            self.selected.emit(self._view_name, self._image)
            self.btn_select.setText("✅ 已选定")
        else:
            self.setStyleSheet("")
            self.btn_select.setText("✅ 选定评价")

    @property
    def view_name(self) -> str:
        return self._view_name

    @property
    def current_image(self) -> np.ndarray:
        return self._image.copy()

    @property
    def is_selected(self) -> bool:
        return self._is_selected
