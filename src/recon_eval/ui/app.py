"""PyQt5 应用入口"""
import sys
from PyQt5.QtWidgets import QApplication
from recon_eval.ui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("三维重建评估平台")
    app.setApplicationVersion("0.1.0")

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
