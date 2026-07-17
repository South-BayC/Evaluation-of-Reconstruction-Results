"""主窗口——组装所有面板"""
from PyQt5.QtWidgets import (
    QMainWindow, QVBoxLayout, QWidget, QSplitter, QStatusBar,
)
from PyQt5.QtCore import Qt
from recon_eval.ui.load_panel import LoadPanel
from recon_eval.ui.preview_panel import PreviewPanel
from recon_eval.ui.result_panel import ResultPanel


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("三维重建评估平台 v0.1.0")
        self.resize(1280, 800)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.load_panel = LoadPanel()
        layout.addWidget(self.load_panel)

        splitter = QSplitter(Qt.Vertical)

        self.preview_panel = PreviewPanel()
        splitter.addWidget(self.preview_panel)

        self.result_panel = ResultPanel()
        splitter.addWidget(self.result_panel)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter)

        self.statusBar().showMessage("就绪")

    def _connect_signals(self):
        self.load_panel.projectionsReady.connect(
            self.preview_panel.load_projections
        )
        self.preview_panel.evaluationReady.connect(
            self._on_evaluation_ready
        )
        self.load_panel.cleanRequested.connect(
            self.preview_panel.clean
        )
        self.load_panel.cleanRequested.connect(
            self.result_panel.clean
        )

    def _on_evaluation_ready(self, img_photo, img_proj, metrics, rates, alignment, scale_info=None):
        self.result_panel.show_results(img_photo, img_proj, metrics, rates, alignment, scale_info)
        self.statusBar().showMessage("评价完成")
