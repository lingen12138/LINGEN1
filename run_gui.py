"""
GUI启动入口
python run_gui.py
"""

import sys
import os

# 确保项目根目录在Python路径中
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from gui.main_window import MainWindow


def _find_default_weights() -> str:
    """自动查找权重：优先 best_final.pt（流水线输出），其次 best.pt"""
    root = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(root, "weights", "best_final.pt"),
        os.path.join(root, "weights", "best.pt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return ""


def main():
    # 高DPI支持
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)

    # 全局字体
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)

    window = MainWindow()
    window.show()

    # 自动预填充权重路径
    default_weights = _find_default_weights()
    if default_weights and hasattr(window, "control_panel"):
        try:
            window.control_panel.weights_edit.setText(default_weights)
        except Exception:
            pass

    # 启动欢迎提示
    window.stats_panel.add_log("系统启动成功")
    if default_weights:
        wname = os.path.basename(default_weights)
        window.stats_panel.add_log(f"已找到权重文件: {wname}")
        window.stats_panel.add_log("点击「加载模型」即可使用")
    else:
        window.stats_panel.add_log("1. 点击「加载模型」选择 .pt 权重文件")
    window.stats_panel.add_log("2. 点击「打开图片/视频」选择输入")
    window.stats_panel.add_log("3. 点击「开始检测」运行3D目标检测")

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
